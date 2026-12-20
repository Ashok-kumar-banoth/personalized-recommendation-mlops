"""Reproducible CLI: fit on train, select on validation, refit, freeze test."""
import argparse,hashlib,json,platform,time
from pathlib import Path
import numpy as np
from .data import download,load,fixture,split,audit
from .models import fit,SPECS
from .evaluate import evaluate,paired_bootstrap
from .registry import write_model
from .monitor import monitor

def run(events,root,synthetic=False):
    train,val,test=split(events); past=np.concatenate([train,val])
    report={"synthetic":synthetic,"audit":audit(events),"split":{
        "train":audit(train),"validation":audit(val),"test":audit(test)},
        "validation":{},"test":{},"runtime":{"platform":platform.platform(),"python":platform.python_version(),
        "numpy":np.__version__}}
    for name in SPECS:
        t=time.perf_counter();m=fit(train,name);fit_s=time.perf_counter()-t
        report["validation"][name]=evaluate(m,val)
        report["validation"][name]["fit_seconds"]=fit_s
    winner=max(SPECS,key=lambda n:report["validation"][n]["overall"]["ndcg"])
    report["selected"]=winner
    for name in SPECS:
        t=time.perf_counter();m=fit(past,name);fit_s=time.perf_counter()-t
        report["test"][name]=evaluate(m,test)
        report["test"][name]["fit_seconds"]=fit_s
        if name==winner:
            metadata={"name":name,"data_sha256":hashlib.sha256(past.astype("<i8").tobytes()).hexdigest(),
            "source_sha256":hashlib.sha256(b"".join(p.read_bytes() for p in sorted(Path(__file__).parent.glob("*.py")))).hexdigest(),
            "seed":42,"cutoff":int(test[:,3].min()),"numpy":np.__version__}
            report["version"]=write_model(m,root,metadata)
            report["monitor"]=monitor(past,test,m.users,m.items)
            report["paired_vs_popularity"]=paired_bootstrap(m,fit(past,"popularity"),test)
    return report

def main():
    p=argparse.ArgumentParser();p.add_argument("--fixture",action="store_true")
    p.add_argument("--download",action="store_true");p.add_argument("--data",default="data/ml-100k")
    p.add_argument("--artifacts",default="artifacts");p.add_argument("--output",default="results/run.json")
    args=p.parse_args()
    if args.download:download(args.data)
    events,_=fixture() if args.fixture else load(args.data)
    report=run(events,args.artifacts,args.fixture)
    out=Path(args.output);out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(report,indent=2));print(json.dumps({"selected":report["selected"],"version":report["version"],"test":report["test"][report["selected"]]},indent=2))
if __name__=="__main__":main()
