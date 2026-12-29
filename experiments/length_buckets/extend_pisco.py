"""Run from the OverflowGuard root. Requires your GQA-patched benchmark.py."""
import argparse,json,sys,subprocess,tempfile,shutil,hashlib
from pathlib import Path
def read(path): return json.loads(path.read_text())
def lines(path):
    with path.open() as f:
        for line in f:
            if line.strip(): yield json.loads(line)
def digest(r):
    return hashlib.sha256(json.dumps(r,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
def check(ok,msg):
    if not ok: raise SystemExit(msg)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=Path('results/pisco_squad_121'))
    p.add_argument('--out',type=Path,default=Path('results/pisco_squad_125'))
    p.add_argument('--oscar',type=Path,default=Path('results/oscar_squad_125'))
    p.add_argument('--judge',choices=['em_f1','deepseek'],default='em_f1')
    p.add_argument('--check',action='store_true')
    a=p.parse_args()
    src,out=a.source,a.out
    old=read(src/'manifest.json')
    tests={k:v for k,v in old['test'].items() if Path(k).parent.name.lower()=='squad'}
    check(len(tests)==1 and 'pisco' in old['base'].lower(),'Expected PISCO results containing SQuAD')
    prefix=next(iter(tests.values()))[:16]
    ids=[i for i in old['sample_ids'] if i.split(':')[-2]==prefix]
    check(len(set(ids))==len(ids)==121,'Expected exactly 121 original SQuAD IDs')
    buckets=[300,8192,2048,4096,1024,512]
    def subset(folder,b,chosen):
        data=[r for r in lines(folder/f'bucket_{b}.jsonl') if r['id'] in chosen]
        check(len(data)==len(chosen) and {r['id'] for r in data}==set(chosen) and
              all(r['bucket']==r['context_tokens']==b for r in data),f'Incomplete or invalid bucket {b} in {folder}')
        return data
    rows={b:subset(src,b,ids) for b in buckets}
    existing={r['query'].strip().casefold() for r in rows[300]}
    ref=a.oscar/'manifest.json'
    target=read(ref)['sample_ids'] if ref.exists() else []
    if target: print('OSCAR IDs shared before extension:',len(set(ids)&set(target)))
    print('Verified 121 SQuAD rows in each of six buckets.')
    if a.check:return
    bench=Path('experiments/length_buckets/benchmark.py')
    work=out.with_name(out.name+'_extra4')
    if not out.exists():
        sys.path.insert(0,str(bench.parent.resolve()))
        import benchmark as b
        select=b.select_samples
        def pick(data,tok,n,base,seed):
            pool=[r for r in data if r['id'] not in ids and r['query'].strip().casefold() not in existing]
            # Use the existing sampler, excluding repeated question text.
            picked=[]
            for j in range(n):
                candidates=[r for r in pool if r['query'].strip().casefold() not in existing]
                sample,_=select(candidates,tok,1,base,seed+j)
                picked.extend(sample)
                existing.add(sample[0]['query'].strip().casefold())
            return picked,sum(0<len(b.tokens(tok,r['context']))<=base and bool(r['query'].strip()) and any(g.strip() for g in r['gold']) for r in data)
        b.select_samples=pick
        verify=b.verify_manifest
        def guard(path,value):
            for k in ('base','router','threshold','clf_sha256','feature_layer','dtype','max_new_tokens','seed','noise','base_length','compress_batch','gpu','torch','transformers','backend_sha256','base_pipeline_sha256','code_sha256'):
                check(value[k]==old[k],f'Original and new settings differ: {k}. Use the original environment and patched benchmark.')
            check(sorted(value['distractors'].values())==sorted(old['distractors'].values()) and list(value['test'].values())==list(tests.values()),'Dataset hash mismatch')
            value['excluded_ids']=ids
            verify(path,value)
        b.verify_manifest=guard
        sys.argv=[str(bench),'run','--router',old['router'],'--test','squad/test.jsonl','--distractors','squad/train.jsonl','hotpotqa/train.jsonl','--out',str(work),'--n','4','--profile-n','0','--seed',str(old['seed']),'--buckets',*map(str,buckets)]
        b.main()
        extra=read(work/'manifest.json')
        new=extra['sample_ids']
        check(len(set(ids+new))==125,'Duplicate sample IDs')
        out.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
            d=Path(tmp)/'merged';d.mkdir()
            hashes={}
            counts=[]
            for length in buckets:
                combined=rows[length]+subset(work,length,new)
                counts.append(sum('gflops' in r['paths']['full'] for r in combined))
                with (d/f'bucket_{length}.jsonl').open('w') as f:
                    for r in combined:
                        hashes[length,r['id']]=digest(r)
                        print(json.dumps(r,ensure_ascii=False),file=f)
            check(len(set(counts))==1,'Inconsistent FLOP coverage')
            meta=dict(old,test=tests,n=125,sample_ids=ids+new,profile_n=counts[0],eligible=extra['eligible'],total_test=extra['total_test'],extended_from=str(src.resolve()),added_ids=new)
            (d/'manifest.json').write_text(json.dumps(meta,indent=2))
            for judge in ['deepseek','em_f1']:
                name=f'scores_{judge}.jsonl'
                if not (src/name).exists():continue
                seen=set()
                with (d/name).open('w') as f:
                    for s in lines(src/name):
                        key=s['bucket'],s['id']
                        if key not in hashes:continue
                        check(key not in seen and hashes[key]==s['raw_sha256'],'Duplicate or stale scores')
                        seen.add(key)
                        print(json.dumps(s),file=f)
                cfg=f'scoring_{judge}.json'
                if (src/cfg).exists():shutil.copy2(src/cfg,d/cfg)
                print('Reused',len(seen),judge,'scores')
            d.rename(out)
    meta=read(out/'manifest.json')
    check(meta.get('extended_from')==str(src.resolve()) and meta['sample_ids'][:121]==ids and meta['n']==125,'Unrelated output directory. Choose a fresh --out.')
    if target:print('OSCAR IDs shared after extension:',len(set(meta['sample_ids'])&set(target)))
    for cmd in ('score','summarize'):
        subprocess.run([sys.executable,str(bench),cmd,'--out',str(out),'--judge',a.judge],check=True)
    subprocess.run([sys.executable,str(bench.with_name('squad_plots.py')),str(out),'--judge',a.judge],check=True)
if __name__=='__main__':main()
