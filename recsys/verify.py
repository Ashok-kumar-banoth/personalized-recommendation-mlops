"""Quality report comparison (timings and runtime metadata are intentionally ignored)."""
import argparse,json,math

def compare(a,b,path=""):
    if isinstance(a,dict):
        keys=set(a)-{"runtime","version","fit_seconds","latency_ms_p50","latency_ms_p95"}
        assert keys==set(b)-{"runtime","version","fit_seconds","latency_ms_p50","latency_ms_p95"},path
        for k in keys:compare(a[k],b[k],path+"/"+k)
    elif isinstance(a,list):
        assert len(a)==len(b),path
        for i,(x,y) in enumerate(zip(a,b)):compare(x,y,path+"/"+str(i))
    elif isinstance(a,float):assert math.isclose(a,b,abs_tol=1e-9,rel_tol=1e-7),(path,a,b)
    else:assert a==b,(path,a,b)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("reference");p.add_argument("actual");a=p.parse_args()
    with open(a.reference) as l,open(a.actual) as r:compare(json.load(l),json.load(r))
    print("Quality report reproduced (timings and environment excluded)")
