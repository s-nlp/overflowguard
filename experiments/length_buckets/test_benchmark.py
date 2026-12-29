"""CPU-only tests of paired context construction and summary calculations."""
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

spec = importlib.util.spec_from_file_location("bench",Path(__file__).with_name("benchmark.py"))
b = importlib.util.module_from_spec(spec)
spec.loader.exec_module(b)


class WordTokenizer:
    def encode(self, text, **kwargs):
        return text.split()
    def decode(self, ids, **kwargs):
        return " ".join(ids)


class TestBenchmark(unittest.TestCase):
    def test_paired_contexts(self):
        tok=WordTokenizer()
        r={"id":"question-1","context":"The answer is Jupiter.","query":"Which planet?","gold":["Jupiter"]}
        donors=[{"id":str(i),"context":" ".join(f"noise{i}_{j}" for j in range(50)),
                 "query":f"unrelated {i}","gold":["other"]} for i in range(100)]
        pool=b.prepare_pool(donors,tok)
        for length in [4,5,30,60,120,300,512,1024,2048]:
            ctx,evidence,position,used=b.make_context(r,pool,tok,length,42)
            self.assertEqual(len(tok.encode(ctx)),length)
            self.assertIn(r["context"],ctx)
            self.assertEqual(evidence,4)
            self.assertEqual(ctx,b.make_context(r,pool,tok,length,42)[0])
        self.assertEqual(b.select_samples([r],tok,1,4,42)[0],[r])
        with self.assertRaises(ValueError):
            b.select_samples([r],tok,1,3,42)

    def test_summary(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)
            b.atomic_json(out/"manifest.json",{"n":2,"seed":42,"threshold":0.5})
            rows=[]; scores=[]
            for i in range(2):
                paths={}
                for method,ms,flops,route,prob in [
                    ("full",100,20,"full",None),
                    ("pisco",50,10,"compressed",None),
                    ("overflowguard",70 if i==0 else 110,14 if i==0 else 25,
                     "compressed" if i==0 else "full",0.1 if i==0 else 0.9)]:
                    paths[method]=dict(answer="example",e2e_ms=ms,gflops=flops,route=route,probability=prob,
                                       memory_tokens=8,output_tokens_reencoded=4,
                                       stage_ms={"generation":ms},stage_gflops={"generation":flops})
                row=dict(id=str(i),bucket=300,context_tokens=300,paths=paths)
                rows.append(row)
                scores.append(dict(id=str(i),bucket=300,raw_sha256=b.row_hash(row),
                                   metrics={m:{"correct":int(m!="pisco" or i==0),"em":1,"f1":1}
                                            for m in b.METHODS}))
            b.append_rows(out/"bucket_300.jsonl",rows)
            b.append_rows(out/"scores_deepseek.jsonl",scores)
            b.summarize(SimpleNamespace(out=d,judge="deepseek"))
            summary={r["method"]:r for r in json.loads((out/"summary_deepseek.json").read_text())}
            self.assertAlmostEqual(summary["overflowguard"]["mean_e2e_ms"],90)
            self.assertAlmostEqual(summary["overflowguard"]["overflow_auc"],1)
            self.assertAlmostEqual(summary["random_matched"]["accuracy"],0.75)
            self.assertAlmostEqual(summary["random_matched"]["mean_e2e_ms"],75)
            self.assertAlmostEqual(summary["random_matched"]["mean_gflops"],15)
            self.assertEqual(summary["overflowguard"]["fallback_rate"],0.5)

if __name__=="__main__":
    unittest.main()
