# OverflowGuard length buckets

Run from the repository root in the existing OverflowGuard CUDA environment
(BF16, torch 2.6, transformers 4.57.6). 

Each eligible SQuAD question keeps its gold evidence (up to 300 tokens).
Seeded random training passages fill the remaining context budget.
This tests synthetic noise with guaranteed evidence. Retrieval is excluded.
Each bucket times full context, compression alone with generation, and
OverflowGuard with online compression, routing and generation. FLOPs use
separate profiling passes. Random in the reviewer figures is the expected
50/50 baseline computed from saved answers, with no measured latency.

## Run one model (Bash)

Choose pisco or oscar. For a smoke test set n=3, profile=1 and buckets=(300 8192).
Use a fresh output folder if changing settings. Repeat an identical command to resume.

```bash
d=experiments/length_buckets
model=pisco
n=125
profile=25
buckets=(300 512 1024 2048 4096 8192)
out="results/${model}_squad_${n}_new"
case "$model" in
  pisco) runner=benchmark.py; router=wexumin/pisco_mistral-7b_router ;;
  oscar) runner=oscar_squad.py; router=wexumin/oscar-7b-router ;;
esac
CUDA_VISIBLE_DEVICES=0 python "$d/$runner" run --router "$router" \
  --test squad/test.jsonl --distractors squad/train.jsonl hotpotqa/train.jsonl \
  --out "$out" --n "$n" --profile-n "$profile" --seed 42 \
  --buckets "${buckets[@]}"
```

## Score and plot

For saved predictions skip generation and set out to the existing run folder.
Use judge=deepseek only with DEEPSEEK_API_KEY set. This sends evaluation
inputs to the paid deepseek-chat API. Local em_f1 uses the repo evaluator.

```bash
d=experiments/length_buckets
judge=em_f1
python "$d/benchmark.py" score --out "$out" --judge "$judge"
python "$d/benchmark.py" summarize --out "$out" --judge "$judge"
python "$d/squad_plots.py" "$out" --judge "$judge"
```

Under each run, manifest.json identifies samples and settings, bucket_*.jsonl
stores predictions and timings, scores_*.jsonl holds per-example scores and
summary_*.csv includes FLOPs. Use reviewer/<judge>/metrics.csv and the adjacent
figures for the paper. Plot each model separately. The internal pisco path
also denotes compressed OSCAR. Check IDs and contexts before paired comparisons.


