"""Run from the project root with the existing GQA-patched benchmark."""
import sys
from pathlib import Path
root=Path(__file__).resolve().parents[2]
import benchmark as b

def load_oscar(args):
    import torch
    if args.dtype != "bf16": raise ValueError("Use bf16 for OSCAR")
    from examples.train_oscar import OscarRouter
    if not torch.cuda.is_available(): raise RuntimeError("CUDA required")
    torch.manual_seed(args.seed)
    r=OscarRouter.from_pretrained(args.router)
    if r.clf is None or 'oscar' not in r._base_model_path.lower():
        raise ValueError("Expected trained OSCAR router with router_config.json and routing_clf.pt")
    r.MID_LAYER=17
    r.model.to(dtype=torch.bfloat16)
    r.park_gpu()
    r.clf.cuda().float().eval()
    r.eval()
    r.model.decoder.generation_config.do_sample=False
    print("OSCAR",r._base_model_path,"threshold",r.routing_threshold,"chunk length",r.model.doc_max_length)
    return r

if __name__=="__main__":
    b.load_router=load_oscar
    verify=b.verify_manifest
    def verify_oscar(path,value):
        value.update(backend_sha256=b.sha(root/"examples/train_oscar.py"),
                     wrapper_sha256=b.sha(__file__), compressor="oscar",
                     path_alias={"pisco":"oscar"})
        verify(path,value)
    b.verify_manifest=verify_oscar
    b.main()
