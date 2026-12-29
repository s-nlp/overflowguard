"""Run python experiments/length_buckets/squad_plots.py results/oscar_squad_125 --judge deepseek
Random = expected score under independent 50/50 routing.
"""
import argparse,csv,hashlib,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
plt.rcParams.update({"font.family":"serif","font.serif":["Times New Roman","Liberation Serif","STIXGeneral","DejaVu Serif"],"font.size":9,"axes.labelweight":"bold","axes.linewidth":.7,"xtick.labelsize":8,"ytick.labelsize":8,"legend.fontsize":8,"pdf.fonttype":42})
p=argparse.ArgumentParser(description=__doc__)
p.add_argument("folders",nargs="+",type=Path)
p.add_argument("--judge",choices=["em_f1","deepseek"],default="em_f1")
a=p.parse_args()
ref=None
def read(path):
    with path.open() as f:
        for line in f:
            if line.strip(): yield json.loads(line)
for folder in a.folders:
    meta=json.loads((folder/"manifest.json").read_text())
    if len(meta["test"])!=1 or Path(next(iter(meta["test"]))).parent.name.lower()!="squad":
        raise ValueError("Expected SQuAD-only run")
    model="OSCAR" if "oscar" in meta["base"].lower() else "PISCO"
    dest=folder/"reviewer"/a.judge
    scores={}
    for s in read(folder/f"scores_{a.judge}.jsonl"):
        key=s["bucket"],s["id"]
        if key in scores: raise ValueError("Duplicate scores")
        scores[key]=s
    F,C,O,R="full","pisco","overflowguard","random"
    rows=[]; keys={}
    for file in sorted(folder.glob("bucket_*.jsonl"),key=lambda x:int(x.stem.split("_")[1])):
        b=int(file.stem.split("_")[1])
        raw=list(read(file))
        if len(raw)!=meta["n"] or set(r["id"] for r in raw)!=set(meta["sample_ids"]):
            raise ValueError(f"Incomplete {file}")
        vals=[]
        for r in raw:
            k=b,r["id"]
            s=scores[k]
            if s["raw_sha256"]!=hashlib.sha256(json.dumps(r,sort_keys=True,ensure_ascii=False).encode()).hexdigest():
                raise ValueError(f"Stale score {k}")
            if r["context_tokens"]!=b: raise ValueError(k)
            keys[k]=hashlib.sha256(json.dumps([r["context"],r["query"],r["gold"]]).encode()).hexdigest()
            vals.append(s["metrics"])
        paths=[r["paths"] for r in raw]
        fallback=np.array([d[O]["route"]=="full" for d in paths])
        rate=fallback.mean()
        savings=np.array([1-d[C]["memory_tokens"]/b for d in paths])
        for m in [F,C,O,R]:
            q={F:1,C:0,O:rate,R:.5}[m]
            row=dict(tokens=b,model=model,method=model if m==C else m,n=len(raw),
                fallback_rate=q,fallback_count=int(fallback.sum()) if m==O else None,
                savings=np.mean(savings*(~fallback)) if m==O else (1-q)*savings.mean(),
                seconds=np.mean([d[m]["e2e_ms"] for d in paths])/1000 if m!=R else None)
            for col,field in [("accuracy","correct"),("em","em"),("f1","f1")]:
                row[col]=np.mean([s[m][field] if m!=R else .5*(s[F][field]+s[C][field]) for s in vals])
            rows.append(row)
    if not rows: raise ValueError("No buckets")
    if ref is not None and keys!=ref: raise ValueError("Different IDs, contexts or buckets. Run each folder separately.")
    ref=keys
    dest.mkdir(parents=True,exist_ok=True)
    with (dest/"metrics.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    styles={F:("Full context","#875516","s","-"),model:(model,"#9972ed","^","-"),
            O:("OverflowGuard","#2197c2","o","-"),R:("Random","#484848","x","--")}
    for field,title,methods in [
        ("seconds","End-to-end latency (s)",[F,model,O]),
        ("accuracy","Judge accuracy" if a.judge=="deepseek" else "EM or F1 ≥ 0.5",[F,model,R,O]),
        ("f1","Token F1",[F,model,R,O]),
        ("savings","Decoder context tokens saved",[F,model,R,O]),
        ("fallback_rate","Full-context fallback rate",[R,O])]:
        fig,ax=plt.subplots(figsize=(3.55,2.8))
        lengths=sorted(set(r["tokens"] for r in rows))
        x=np.log2(lengths)
        ax.set_xticks(x,[str(n) for n in lengths])
        ax.set_xlabel("Context length (tokens)");ax.set_ylabel(title)
        ax.grid(lw=.4,color="#ddd");ax.set_axisbelow(True)
        for m in methods:
            label,c,marker,ls=styles[m]
            y=[r[field] for r in rows if r["method"]==m]
            ax.plot(x,y,label=label,color=c,marker=marker,ls=ls,lw=1.3,ms=3.6)
        if field!="seconds": ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
        if field in ("fallback_rate","savings"): ax.set_ylim(-.03,1.03)
        if field=="seconds": ax.set_ylim(bottom=0)
        ax.legend(loc="upper center",bbox_to_anchor=(.5,-.22),frameon=False,ncol=2,handlelength=1.6,columnspacing=1.1)
        for ext in ("pdf","png"):fig.savefig(dest/f"{field}.{ext}",dpi=350,bbox_inches="tight",pad_inches=.05)
        plt.close(fig)
    print(dest)
