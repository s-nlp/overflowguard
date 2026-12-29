#!/usr/bin/env python3
"""Paired context length benchmark. Run from the OverflowGuard repository root."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import random
import re
import statistics as st
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
METHODS = ("full", "pisco", "overflowguard")
STAGES = ("chunk", "compression", "features", "classifier", "generation")
VERSION = 2

def patch_gqa_flop_counter():
    import torch.utils.flop_counter as fc

    original = fc.sdpa_flop_count

    def gqa_sdpa_flop_count(query_shape, key_shape, value_shape):
        b, hq, sq, dq = query_shape
        bk, hk, sk, dk = key_shape
        bv, hv, sv, dv = value_shape

        if hq == hk == hv:
            return original(query_shape, key_shape, value_shape)

        # Grouped Query Attention
        if (
            b == bk == bv
            and hk == hv
            and hq % hk == 0
            and dq == dk
            and sk == sv
        ):
            # Q @ K^T
            qk_flops = 2 * b * hq * sq * sk * dq

            # Attention weights @ V
            av_flops = 2 * b * hq * sq * sk * dv

            return qk_flops + av_flops

        raise ValueError(
            f"Unexpected attention shapes: "
            f"Q={query_shape}, K={key_shape}, V={value_shape}"
        )

    fc.sdpa_flop_count = gqa_sdpa_flop_count

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_jsonl(path):
    p = Path(path)
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()] if p.exists() else []


def append_rows(path, rows):
    with Path(path).open("a", encoding="utf-8") as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        out.flush()


def load_examples(paths):
    out = []
    for path in paths:
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(path)
        file_id = f"{path.name}:{sha(path)[:16]}"
        for i, row in enumerate(read_jsonl(path)):
            for k in ("context", "query", "gold"):
                if k not in row:
                    raise ValueError(f"{path}:{i+1}: missing {k}")
            gold = row["gold"] if isinstance(row["gold"], list) else [row["gold"]]
            if not isinstance(row["context"], str) or not isinstance(row["query"], str):
                raise ValueError(f"{path}:{i+1}: context/query must be strings")
            out.append(dict(id=f"{file_id}:{i}", context=row["context"],
                            query=row["query"], gold=[str(g) for g in gold]))
    return out


def tokens(tok, text):
    return tok.encode(text, add_special_tokens=False, truncation=False)


def rng_for(seed, *parts):
    return random.Random(int(hashlib.sha256(repr((seed, *parts)).encode()).hexdigest()[:16], 16))


def norm(text):
    return " ".join(text.casefold().split())


def select_samples(rows, tok, n, base, seed):
    # Preserve complete evidence at every bucket. Long originals are excluded, never truncated.
    eligible = [r for r in rows if 0 < len(tokens(tok, r["context"])) <= base
                and r["query"].strip() and r["gold"] and any(g.strip() for g in r["gold"])]
    if len(eligible) < n:
        raise ValueError(f"Only {len(eligible)} of {len(rows)} samples fit base length {base}; requested {n}")
    picked = random.Random(seed).sample(eligible, n)
    return picked, len(eligible)


def prepare_pool(rows, tok):
    """Deduplicate whole passages; pre-tokenize once."""
    seen, pool = set(), []
    for r in rows:
        c = norm(r["context"])
        if not c or c in seen:
            continue
        seen.add(c)
        ids = tokens(tok, r["context"] + "\n\n")
        if ids:
            pool.append((r, c, ids))
    return pool


class RankedPool(list):
    """Retrieve distractors once per query, outside the timed paths."""
    def __init__(self, pool, samples):
        super().__init__(pool)
        from sklearn.feature_extraction.text import TfidfVectorizer
        vec = TfidfVectorizer(stop_words="english", sublinear_tf=True)
        docs = vec.fit_transform([c for _, c, _ in self])
        scores = vec.transform([r["query"] for r in samples]) @ docs.T
        self.orders = {}
        for r, v in zip(samples, scores):
            self.orders[r["id"]] = v.indices[(-v.data).argsort(kind="stable")].tolist()


def distractor_stream(row, pool, tok, seed, needed):
    # Same seeded stream at every bucket. Avoid duplicate/overlapping exact evidence
    # and easily detectable answer-string leakage; semantic irrelevance is not guaranteed.
    rng = rng_for(seed, "noise", row["id"])
    evidence = norm(row["context"])
    gold_patterns = [re.compile(r"(?<!\w)" + re.escape(norm(g)) + r"(?!\w)")
                     for g in row["gold"] if len(norm(g)) >= 3 and norm(g) not in {"yes", "no", "true", "false"}]
    order = list(range(len(pool)))
    rng.shuffle(order)
    if hasattr(pool,"orders"):
        top = pool.orders[row["id"]]
        present = set(top)
        order = top + [j for j in order if j not in present]
    ids, donor_ids = [], []
    for j in order:
        donor, c, tids = pool[j]
        if (donor["id"] == row["id"] or norm(donor["query"]) == norm(row["query"])
                or evidence in c or c in evidence or any(p.search(c) for p in gold_patterns)):
            continue
        ids.extend(tids)
        donor_ids.append(donor["id"])
        if len(ids) >= needed + 128:
            return ids, donor_ids
    raise ValueError(f"Insufficient distractors for {row['id']} ({needed} tokens requested)")


def make_context(row, pool, tok, bucket, seed):
    evidence = row["context"]  # exact original string retained
    size = len(tokens(tok, evidence))
    if size > bucket:
        raise ValueError("Evidence does not fit; never truncate it.")
    if size == bucket:
        return evidence, size, "only", []
    noise, donors = distractor_stream(row, pool, tok, seed, bucket - size)
    # Balance evidence position across samples without changing it between buckets.
    position = rng_for(seed, "position", row["id"]).choice(("start", "middle", "end"))

    def build(k, sep="\n\n"):
        k = max(0, min(k, len(noise)))
        left = 0 if position == "start" else k if position == "end" else k // 2
        a = tok.decode(noise[:left], skip_special_tokens=False).strip()
        b = tok.decode(noise[left:k], skip_special_tokens=False).strip()
        return sep.join(x for x in (a, evidence, b) if x)

    # Tokenizer boundary effects mean padding with decoded IDs is not necessarily
    # length preserving. Retokenize the final string and find an exact fit.
    guess = bucket - size
    visited = set()
    for _ in range(20):
        guess = max(0, min(guess, len(noise)))
        if guess in visited:
            break
        visited.add(guess)
        context = build(guess)
        actual = len(tokens(tok, context))
        if actual == bucket:
            return context, size, position, donors
        guess += bucket - actual
    for k in sorted(range(max(0, guess-80), min(len(noise), guess+80)+1),
                    key=lambda v:abs(v-guess)):
        for sep in ("\n\n", "\n", " "):
            if k in visited and sep == "\n\n":
                continue
            context = build(k,sep)
            if len(tokens(tok, context)) == bucket:
                return context, size, position, donors
    # A separator can cost more than the remaining one or two tokens.
    for k in range(max(0,guess-6),max(0,guess)+2):
        for suffix in ("\n", "\n\n", " "):
            candidate = build(k) + suffix
            if len(tokens(tok,candidate)) == bucket:
                return candidate, size, position, donors
    raise RuntimeError(f"Could not build exact {bucket}-token context for {row['id']}; inspect tokenizer.")


def atomic_json(path, value):
    p = Path(path)
    temp = p.with_suffix(p.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False))
    temp.replace(p)


def verify_manifest(path, value):
    p = Path(path)
    if p.exists():
        old = json.loads(p.read_text())
        if old != value:
            changes = [k for k in value if old.get(k) != value[k]]
            raise RuntimeError(f"Run configuration changed ({changes}). Use a new --out directory.")
    else:
        atomic_json(p, value)


def load_router(args):
    import torch
    import examples.train_pisco as pisco
    from jinja2.exceptions import TemplateError
    # The supplied example references TemplateError without importing it.
    pisco.TemplateError = TemplateError
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required. No mock/CPU timings will be produced.")
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    model = pisco.PiscoRouter.from_pretrained(args.router)
    if model.clf is None:
        raise RuntimeError("Expected a trained router checkpoint (router_config.json + routing_clf.pt).")
    if not model._base_model_path:
        raise RuntimeError("Router does not identify its base model.")
    if "mistral" not in model._base_model_path.lower() and not args.allow_other_base:
        raise RuntimeError(f"Checkpoint base is {model._base_model_path}; expected PISCO Mistral. "
                           "Use --allow-other-base only after verifying a renamed local checkpoint.")
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]
    model.model.to(dtype=dtype)
    model.park_gpu()
    model.clf.float().eval()
    model.eval()
    if hasattr(model.model.decoder, "generation_config"):
        model.model.decoder.generation_config.do_sample = False
    return model


def run_path(router, context, query, method, cap, threshold, profile=False, compress_batch=0):
    """Run one independent real path. The FLOP-counter pass is never used for timing."""
    import torch
    from contextlib import nullcontext
    if profile:
        from torch.utils.flop_counter import FlopCounterMode
        counter = FlopCounterMode(display=False)
    else:
        counter = None
    stage_ms, stage_flops = {}, {}

    # Avoid an extra device-wide barrier for each routed stage.
    events = {}
    if not profile:
        for name in STAGES:
            if name != "chunk":
                events[name] = (torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True))
    used = []
    def stage(name, function):
        if counter is None:
            if name == "chunk":
                start = time.perf_counter()
                result = function()
                stage_ms[name] = (time.perf_counter()-start)*1000
            else:
                a,b = events[name]
                a.record()
                result = function()
                b.record()
                used.append(name)
        else:
            before = counter.get_total_flops()
            result = function()
            stage_flops[name] = counter.get_total_flops() - before
        return result

    def decoder_adapter():
        if "decoder_adapter" in router.model.adapter_keys:
            router.model.decoder.set_adapter("decoder_adapter")

    def generate_comp(emb):
        # Same remote PISCO method as examples/train_pisco.py, but explicit
        # cap: the original single-sample wrapper silently discards kwargs.
        decoder_adapter()
        return router.model.generate_from_compressed_documents_and_questions(
            questions=[query], compressed_documents=emb, max_new_tokens=cap)[0]

    def compress(chunks):
        if not compress_batch or len(chunks) <= compress_batch:
            return router.compress(chunks, query=query)
        # PISCO compresses chunks independently (see PiscoRouter.compress_batch).
        # Keep this setting constant across buckets; it affects latency.
        return torch.cat([router.compress(chunks[i:i+compress_batch], query=query)
                          for i in range(0,len(chunks),compress_batch)],dim=0)

    def features(emb):
        # Match training semantics: collect features using the decoder adapter.
        decoder_adapter()
        return router.extract_clf_features(emb, query)

    probability, mem, chunks_count = None, None, None
    torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.inference_mode(), (counter if counter is not None else nullcontext()):
        if method == "full":
            route = "full"
            answer = stage("generation", lambda: router.generate_full(
                context, query, max_new_tokens=cap))
        else:
            chunks = stage("chunk", lambda: router._chunk_text(context))
            chunks_count = len(chunks)
            emb = stage("compression", lambda: compress(chunks))
            mem = int(router.count_tokens_compressed(emb, query))
            if method == "overflowguard":
                h = stage("features", lambda: features(emb))
                probability = stage("classifier", lambda: float(router.clf.predict(h).item()))
                route = "compressed" if probability <= threshold else "full"
            elif method == "pisco":
                route = "compressed"
            else:
                raise ValueError(method)
            if route == "compressed":
                answer = stage("generation", lambda: generate_comp(emb))
            else:
                answer = stage("generation", lambda: router.generate_full(
                    context, query, max_new_tokens=cap))
    torch.cuda.synchronize()
    elapsed = (time.perf_counter() - start) * 1000
    result = dict(answer=str(answer), route=route, probability=probability,
                  memory_tokens=mem, chunks=chunks_count)
    if profile:
        result.update(gflops=counter.get_total_flops()/1e9,
                      stage_gflops={k:v/1e9 for k,v in stage_flops.items()})
    else:
        for name in used:
            a,b=events[name]
            stage_ms[name]=a.elapsed_time(b)
        result.update(e2e_ms=elapsed, stage_ms=stage_ms,
                      output_tokens_reencoded=len(tokens(router.tokenizer, str(answer))))
    return result


def run(args):
    import torch
    import transformers

    patch_gqa_flop_counter()
    
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.n < 1 or args.profile_n < 0 or args.one_token_n < 0 or args.compress_batch < 0 or args.warmup < 0 or args.max_new_tokens < 1:
        raise ValueError("Invalid sample/warmup/profile/generation configuration")
    if any(b < args.base_length for b in args.buckets) or len(set(args.buckets)) != len(args.buckets):
        raise ValueError("Buckets must be unique and >= base length.")
    router = load_router(args)
    tok = router.tokenizer
    threshold = router.routing_threshold if args.threshold is None else args.threshold
    if not 0 <= threshold <= 1:
        raise ValueError("Threshold must be in [0,1]")
    test = load_examples(args.test)
    samples, eligible = select_samples(test, tok, args.n, args.base_length, args.seed)
    pool = prepare_pool(load_examples(args.distractors), tok)
    if args.noise == "tfidf":
        pool = RankedPool(pool, samples)
    clf_hash = hashlib.sha256()
    for key, val in sorted(router.clf.state_dict().items()):
        clf_hash.update(key.encode())
        clf_hash.update(val.detach().cpu().contiguous().numpy().tobytes())
    manifest = dict(version=VERSION, noise=args.noise, seed=args.seed, n=args.n, eligible=eligible,
                    total_test=len(test), base_length=args.base_length,
                    test={str(Path(p).resolve()):sha(p) for p in args.test},
                    distractors={str(Path(p).resolve()):sha(p) for p in args.distractors},
                    sample_ids=[r["id"] for r in samples], profile_n=min(args.n,args.profile_n),
                    one_token_n=min(args.n,args.one_token_n), compress_batch=args.compress_batch,
                    router=args.router, base=router._base_model_path, clf_sha256=clf_hash.hexdigest(),
                    stored_threshold=router.routing_threshold, threshold=threshold,
                    feature_layer=router.MID_LAYER, dtype=args.dtype,
                    max_new_tokens=args.max_new_tokens, warmup=args.warmup,
                    torch=str(torch.__version__), transformers=transformers.__version__,
                    gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda,
                    code_sha256=sha(__file__),
                    backend_sha256=sha(ROOT/"examples/train_pisco.py"),
                    base_pipeline_sha256=sha(ROOT/"overflowguard/base.py"))
    verify_manifest(out/"manifest.json", manifest)
    print(f"Base={router._base_model_path}; threshold={threshold}; {eligible}/{len(test)} eligible; "
          f"selected={len(samples)}; unique distractors={len(pool)}", flush=True)
    for b in args.buckets:
        dest = out/f"bucket_{b}.jsonl"
        prior = read_jsonl(dest)
        done = {r["id"] for r in prior}
        if len(done) != len(prior) or not done.issubset({r["id"] for r in samples}):
            raise RuntimeError(f"Invalid existing rows in {dest}")
        if len(done) == len(samples):
            print(f"{b}: already complete", flush=True)
            continue
        # Warm exactly the paths and lengths being measured, excluding warmups.
        for row in [s for s in samples if s["id"] not in done][:args.warmup]:
            ctx, *_ = make_context(row, pool, tok, b, args.seed)
            for m in METHODS:
                run_path(router, ctx, row["query"], m, args.max_new_tokens, threshold, compress_batch=args.compress_batch)
        for i,row in enumerate(samples):
            if row["id"] in done:
                continue
            ctx, original_len, position, donors = make_context(row, pool, tok, b, args.seed)
            full_prompt_len = int(router._full_inputs(ctx,row["query"])[0].shape[-1])
            limit = getattr(router.model.decoder.config,"max_position_embeddings",None)
            if limit and full_prompt_len + args.max_new_tokens > limit:
                raise ValueError(f"Prompt + generation cap exceeds decoder limit {limit} for bucket {b}")
            order = list(METHODS)
            rng_for(args.seed, "method", b, row["id"]).shuffle(order)
            paths = {m:run_path(router, ctx, row["query"], m, args.max_new_tokens, threshold, compress_batch=args.compress_batch)
                     for m in order}
            chosen = "full" if paths["overflowguard"]["route"] == "full" else "pisco"
            if paths[chosen]["answer"] != paths["overflowguard"]["answer"]:
                print(f"WARNING: routed answer differs from {chosen} for {row['id']} at {b}",flush=True)
            if i < manifest["profile_n"]:
                for m in order:
                    p = run_path(router, ctx, row["query"], m, args.max_new_tokens, threshold, profile=True, compress_batch=args.compress_batch)
                    if p["route"] != paths[m]["route"] or p["answer"] != paths[m]["answer"]:
                        raise RuntimeError(f"Profile/timed path mismatch ({b}, {row['id']}, {m}); "
                                           "check deterministic decoder configuration.")
                    paths[m].update(gflops=p["gflops"],stage_gflops=p["stage_gflops"])
            if i < manifest["one_token_n"]:
                for m in order:
                    one = run_path(router, ctx, row["query"], m, 1, threshold,
                                   compress_batch=args.compress_batch)
                    if one["route"] != paths[m]["route"]:
                        raise RuntimeError("One-token diagnostic selected a different routing path")
                    paths[m].update(one_token_e2e_ms=one["e2e_ms"],
                                    one_token_generation_ms=one["stage_ms"]["generation"])
            actual_len = len(tokens(tok, ctx))
            if actual_len != b or row["context"] not in ctx:
                raise AssertionError("Token length/evidence preservation failed")
            append_rows(dest, [dict(id=row["id"], bucket=b, context=ctx, query=row["query"],
                                    gold=row["gold"], original_tokens=original_len,
                                    context_tokens=actual_len, full_prompt_tokens=full_prompt_len,
                                    evidence_position=position, distractor_stream_sources=donors,
                                    execution_order=order, paths=paths)])
            print(f"{b} | {i+1}/{len(samples)} | " + " | ".join(
                f"{m}={paths[m]['e2e_ms']:.0f}ms" for m in METHODS) +
                f" | route={paths['overflowguard']['route']}", flush=True)


def raw_rows(out):
    for path in sorted(Path(out).glob("bucket_*.jsonl")):
        yield from read_jsonl(path)


def row_key(row):
    return (row["bucket"], row["id"])


def row_hash(row):
    return hashlib.sha256(json.dumps(row, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def score(args):
    from overflowguard.evaluate import em_score, token_f1, llm_judge
    out = Path(args.out)
    raw = list(raw_rows(out))
    if not raw:
        raise RuntimeError("No benchmark rows available")
    destination = out/f"scores_{args.judge}.jsonl"
    verify_manifest(out/f"scoring_{args.judge}.json", dict(
        judge=args.judge, model=args.judge_model if args.judge=="deepseek" else None,
        base_url=args.judge_url if args.judge=="deepseek" else None,
        evaluator_sha256=sha(ROOT/"overflowguard/evaluate.py")))
    done = {row_key(r):r for r in read_jsonl(destination)}
    for row in raw:
        if row_key(row) in done and done[row_key(row)]["raw_sha256"] != row_hash(row):
            raise RuntimeError("Raw data changed after scoring")
    pending = [r for r in raw if row_key(r) not in done]
    if not pending:
        return
    if args.judge_batch < 1 or args.concurrency < 1:
        raise ValueError("Positive judge batch and concurrency required")
    judge = (llm_judge(model=args.judge_model,base_url=args.judge_url,concurrency=args.concurrency)
             if args.judge=="deepseek" else None)

    class JudgeErrors(logging.Handler):
        def __init__(self):
            super().__init__()
            self.errors = []
        def emit(self, record):
            if "Judge error" in record.getMessage():
                self.errors.append(record.getMessage())

    handler = JudgeErrors()
    logger = logging.getLogger("overflowguard.evaluate")
    logger.addHandler(handler)
    try:
        for start in range(0,len(pending),args.judge_batch):
            batch = pending[start:start+args.judge_batch]
            records, extra = [], []
            if judge:
                for r in batch:
                    p = r["paths"]
                    records.append(dict(context=r["context"],query=r["query"],gold=r["gold"],
                                        id=r["id"],full_answer=p["full"]["answer"],
                                        comp_answer=p["pisco"]["answer"]))
                    selected = "full" if p["overflowguard"]["route"] == "full" else "pisco"
                    if p["overflowguard"]["answer"] != p[selected]["answer"]:
                        extra.append((len(records)-1,dict(context=r["context"],query=r["query"],
                            gold=r["gold"],id=r["id"],full_answer=p["overflowguard"]["answer"],
                            comp_answer=p["overflowguard"]["answer"])))
                handler.errors.clear()
                judge(records)
                if extra:
                    judge([x[1] for x in extra])
                if handler.errors:
                    raise RuntimeError("Judge calls failed; no scores for this batch were saved. "
                                       "Retry score after resolving the API error: "+handler.errors[0])
            extra_map = dict(extra)
            scored = []
            for i,r in enumerate(batch):
                metrics = {}
                for method in METHODS:
                    answer = r["paths"][method]["answer"]
                    em = max(em_score(answer,g) for g in r["gold"])
                    f1 = max(token_f1(answer,g) for g in r["gold"])
                    metrics[method] = dict(em=int(em),f1=f1,correct=int(em or f1>=0.5))
                if judge:
                    metrics["full"]["correct"] = int(records[i]["full_correct"])
                    metrics["pisco"]["correct"] = int(records[i]["comp_correct"])
                    selected = "full" if r["paths"]["overflowguard"]["route"] == "full" else "pisco"
                    metrics["overflowguard"]["correct"] = int(
                        extra_map[i]["full_correct"] if i in extra_map else metrics[selected]["correct"])
                scored.append(dict(id=r["id"],bucket=r["bucket"],raw_sha256=row_hash(r),metrics=metrics))
            append_rows(destination, scored)
            print(f"{args.judge}: {min(start+len(batch),len(pending))}/{len(pending)} new rows scored",flush=True)
    finally:
        logger.removeHandler(handler)


def quantile(xs, p):
    if not xs:
        return None
    x=sorted(xs); pos=(len(x)-1)*p; i=int(pos)
    return x[i]+(x[min(i+1,len(x)-1)]-x[i])*(pos-i)


def mean(xs):
    return st.fmean(xs) if xs else None


def auc(labels, probs):
    pos=[s for y,s in zip(labels,probs) if y]
    neg=[s for y,s in zip(labels,probs) if not y]
    return mean([(a>b)+0.5*(a==b) for a in pos for b in neg]) if pos and neg else None


def paired_ci(diff, seed, repetitions=2000):
    rng=random.Random(seed)
    means=[st.fmean(rng.choices(diff,k=len(diff))) for _ in range(repetitions)]
    return quantile(means,.025),quantile(means,.975)


def summarize(args):
    out=Path(args.out)
    manifest=json.loads((out/"manifest.json").read_text())
    raw=list(raw_rows(out))
    scores={row_key(r):r for r in read_jsonl(out/f"scores_{args.judge}.jsonl")}
    rows=[]
    if not raw:
        raise RuntimeError("No results")
    for b in sorted({r["bucket"] for r in raw}):
        group=[r for r in raw if r["bucket"]==b]
        scored=[r for r in group if row_key(r) in scores]
        for r in scored:
            if scores[row_key(r)]["raw_sha256"]!=row_hash(r):
                raise RuntimeError("Raw data changed after scoring")
        n=len(group); ns=len(scored)
        if n!=manifest["n"] or ns!=n:
            print(f"WARNING bucket {b}: measured {n}/{manifest['n']}, scored {ns}/{n}",flush=True)
        fallback=mean([r["paths"]["overflowguard"]["route"]=="full" for r in group])
        measured=[r for r in group if all("gflops" in r["paths"][m] for m in METHODS)]
        one_token=[r for r in group if all("one_token_e2e_ms" in r["paths"][m] for m in METHODS)]
        full_mean=mean([r["paths"]["full"]["e2e_ms"] for r in group])
        full_flops=mean([r["paths"]["full"]["gflops"] for r in measured])
        def metric(r,m,k):
            return scores[row_key(r)]["metrics"][m][k]
        def mix(a,c,p):
            return p*a+(1-p)*c
        auc_value=None
        if ns:
            labels=[metric(r,"full","correct") and not metric(r,"pisco","correct") for r in scored]
            probs=[r["paths"]["overflowguard"]["probability"] for r in scored]
            auc_value=auc(labels,probs)
            detector_acc=mean([int((p>manifest["threshold"])==bool(y)) for p,y in zip(probs,labels)])
        for m in METHODS+("random_matched",):
            real=m!="random_matched"
            def path_mean(key, subset):
                if real:
                    return mean([r["paths"][m][key] for r in subset])
                return mean([mix(r["paths"]["full"][key],r["paths"]["pisco"][key],fallback)
                             for r in subset])
            elapsed=path_mean("e2e_ms",group)
            flops=path_mean("gflops",measured)
            diff=([r["paths"][m]["e2e_ms"]-r["paths"]["full"]["e2e_ms"] for r in group]
                  if real else [])
            lo,hi=paired_ci(diff,manifest["seed"]) if real and m!="full" else (None,None)
            row=dict(bucket=b,method=m,n=n,n_scored=ns,n_flops=len(measured),
                     latency_source="live" if real else "counterfactual_expectation",
                     mean_e2e_ms=elapsed,p50_e2e_ms=quantile([r["paths"][m]["e2e_ms"] for r in group],.5) if real else None,
                     p95_e2e_ms=quantile([r["paths"][m]["e2e_ms"] for r in group],.95) if real else None,
                     speedup_vs_full=full_mean/elapsed,delta_ms_vs_full=elapsed-full_mean,
                     delta_ms_ci_low=lo,delta_ms_ci_high=hi,mean_gflops=flops,
                     flops_ratio_vs_full=flops/full_flops if flops is not None and full_flops else None,
                     mean_output_tokens_reencoded=path_mean("output_tokens_reencoded",group),
                     n_one_token=len(one_token),
                     mean_one_token_e2e_ms=path_mean("one_token_e2e_ms",one_token),
                     mean_one_token_generation_ms=path_mean("one_token_generation_ms",one_token),
                     fallback_rate=1.0 if m=="full" else 0.0 if m=="pisco" else fallback,
                     overflow_auc=auc_value if m=="overflowguard" else None,
                     overflow_detection_accuracy=detector_acc if m=="overflowguard" and ns else None,
                     accuracy=None,em=None,f1=None,random_accuracy_p025=None,random_accuracy_p975=None)
            for stage in STAGES:
                row[stage+"_ms"]=mean([r["paths"][m]["stage_ms"].get(stage,0) for r in group]) if real else None
                row[stage+"_gflops"]=mean([r["paths"][m]["stage_gflops"].get(stage,0) for r in measured]) if real else None
            def selected_mem(r, method):
                p=r["paths"][method]
                return r["context_tokens"] if p["route"]=="full" else p["memory_tokens"]
            used=(sum(selected_mem(r,m) for r in group) if real else
                  sum(mix(r["context_tokens"],selected_mem(r,"pisco"),fallback) for r in group))
            row["selected_answer_mismatches"]=sum(
                r["paths"]["overflowguard"]["answer"] != r["paths"][
                    "full" if r["paths"]["overflowguard"]["route"]=="full" else "pisco"]["answer"]
                for r in group) if m=="overflowguard" else None
            row["context_token_savings"]=1-used/sum(r["context_tokens"] for r in group)
            if ns:
                # If scoring is incomplete use match rate on same scored subset.
                sf=mean([r["paths"]["overflowguard"]["route"]=="full" for r in scored])
                for key, dest in (("correct","accuracy"),("em","em"),("f1","f1")):
                    row[dest]=(mean([metric(r,m,key) for r in scored]) if real else
                               mean([mix(metric(r,"full",key),metric(r,"pisco",key),sf) for r in scored]))
                if not real:
                    k=round(sf*ns)
                    rng=random.Random(manifest["seed"])
                    comp=[metric(r,"pisco","correct") for r in scored]
                    delta=[metric(r,"full","correct")-c for r,c in zip(scored,comp)]
                    base=sum(comp)
                    values=[(base+sum(delta[i] for i in rng.sample(range(ns),k)))/ns for _ in range(2000)]
                    row["random_accuracy_p025"]=quantile(values,.025)
                    row["random_accuracy_p975"]=quantile(values,.975)
            rows.append(row)
    path=out/f"summary_{args.judge}.csv"
    with path.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)
    atomic_json(out/f"summary_{args.judge}.json",rows)
    print(path)
    for r in rows:
        print(f"{r['bucket']:5} {r['method']:18} {r['mean_e2e_ms']:8.1f} ms "
              f"speedup={r['speedup_vs_full']:.3f} accuracy={r['accuracy']}")
    observed=[r for r in rows if r["method"]=="overflowguard" and r["n"]==manifest["n"] and r["speedup_vs_full"]>1]
    if observed:
        print(f"First observed faster tested bucket: {observed[0]['bucket']} tokens (not interpolated).")
    else:
        print("No faster complete tested bucket observed.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command",required=True)
    r=sub.add_parser("run",help="Run live inference and separate FLOP profiles")
    r.add_argument("--router",required=True,help="Published/local trained PISCO Mistral router")
    r.add_argument("--test",nargs="+",required=True,help="Original held-out JSONL split(s)")
    r.add_argument("--distractors",nargs="+",required=True,help="Training JSONL passages used as distractors")
    r.add_argument("--out",required=True)
    r.add_argument("--noise",choices=["random","tfidf"],default="random",
                   help="Random passages or query-ranked TF-IDF distractors with random backfill")
    r.add_argument("--buckets",nargs="+",type=int,default=[300,512,1024,2048,4096,8192])
    r.add_argument("--n",type=int,default=250)
    r.add_argument("--base-length",type=int,default=300)
    r.add_argument("--seed",type=int,default=42)
    r.add_argument("--profile-n",type=int,default=25,help="Separate FLOP profiling passes per bucket")
    r.add_argument("--one-token-n",type=int,default=0,help="Separate cap=1 passes per bucket (TTFT proxy, not streamed TTFT)")
    r.add_argument("--compress-batch",type=int,default=0,help="Maximum chunks per compressor call; 0=all chunks together")
    r.add_argument("--warmup",type=int,default=2)
    r.add_argument("--max-new-tokens",type=int,default=64)
    r.add_argument("--dtype",choices=["bf16","fp16","fp32"],default="bf16")
    r.add_argument("--threshold",type=float,default=None,help="Default: checkpoint threshold; never tune on test")
    r.add_argument("--allow-other-base",action="store_true")
    r.set_defaults(func=run)
    s=sub.add_parser("score",help="Score saved answers without rerunning inference")
    s.add_argument("--out",required=True)
    s.add_argument("--judge",choices=["deepseek","em_f1"],default="deepseek")
    s.add_argument("--judge-model",default="deepseek-chat")
    s.add_argument("--judge-url",default="https://api.deepseek.com")
    s.add_argument("--judge-batch",type=int,default=25)
    s.add_argument("--concurrency",type=int,default=20)
    s.set_defaults(func=score)
    t=sub.add_parser("summarize",help="Aggregate completed results and identify tested crossover")
    t.add_argument("--out",required=True)
    t.add_argument("--judge",choices=["deepseek","em_f1"],default="deepseek")
    t.set_defaults(func=summarize)
    a=p.parse_args()
    a.func(a)

if __name__=="__main__":
    main()
