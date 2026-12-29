"""Extract a SQuAD subset, then use benchmark.py score."""
import argparse,json,hashlib
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('source',type=Path)
p.add_argument('--out',type=Path)
p.add_argument('--match',type=Path,help='Completed OSCAR folder to match exactly')
p.add_argument('--n',type=int,help='Require exactly this many unique questions')
a=p.parse_args()
def manifest(path):return json.loads((path/'manifest.json').read_text())
def load(path):
    rows=[json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    d={r['id']:r for r in rows}
    if len(d)!=len(rows):raise ValueError(f'Duplicate IDs in {path}')
    return d
def files(path):return {int(f.stem.split('_')[1]):f for f in path.glob('bucket_*.jsonl')}
def encode(r):return json.dumps(r,ensure_ascii=False,sort_keys=True)
m=manifest(a.source)
if 'pisco' not in m['base'].lower():p.error('Expected a PISCO source')
test={k:v for k,v in m['test'].items() if Path(k).parent.name.lower()=='squad'}
if len(test)!=1:p.error('Cannot identify SQuAD test file')
prefix=next(iter(test.values()))[:16]
ids=[i for i in m['sample_ids'] if i.split(':')[-2]==prefix]
buckets=files(a.source)
if a.match:
    target=manifest(a.match)
    if 'oscar' not in target['base'].lower():p.error('Expected OSCAR reference')
    wanted=target['sample_ids']
    missing=set(wanted)-set(ids)
    if missing:p.error(f'{len(missing)} OSCAR IDs missing from PISCO. Try the separate PISCO 250 folder.')
    ids=wanted
    if set(files(a.match))!=set(buckets):p.error('Bucket sets differ')
if a.n and not a.match and len(ids)>=a.n:ids=ids[:a.n]
n=len(ids)
if not n or len(set(ids))!=n or (a.n is not None and n!=a.n):p.error(f'Only {n} available or count mismatch')
out=a.out or a.source.parent/f'pisco_squad_{n}_extracted'
if out.exists():p.error(f'{out} exists. Choose a fresh --out.')
if not buckets:p.error('No buckets found')
selected={}
profiles={}
for b,path in sorted(buckets.items()):
    d=load(path)
    ref=load(files(a.match)[b]) if a.match else {}
    selected[b]=[]
    for i in ids:
        if i not in d or d[i]['bucket']!=b or d[i]['context_tokens']!=b:p.error(f'Incomplete {b}: {i}')
        r=d[i]
        if a.match and (i not in ref or any(r[k]!=ref[i][k] for k in ['context','query','gold'])):p.error(f'Input mismatch {i} at {b}')
        selected[b].append(r)
    profiles[b]=sum('gflops' in r['paths']['full'] for r in selected[b])
out.mkdir(parents=True)
m.update(test=test,n=n,sample_ids=ids,profile_n=min(profiles.values()),profiles_by_bucket=profiles,
         extracted_from=str(a.source),matched_to=str(a.match) if a.match else None,eligible=None,total_test=None)
(out/'manifest.json').write_text(json.dumps(m,indent=2))
for b,rows in selected.items():
    (out/f'bucket_{b}.jsonl').write_text(''.join(encode(r)+'\n' for r in rows))
print(out)
