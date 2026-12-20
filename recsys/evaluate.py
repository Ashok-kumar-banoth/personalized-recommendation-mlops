"""Macro top-K metrics against all held-out relevant items, including unavailable items."""
import time
import numpy as np

def metrics(ranked,relevant,k):
    hits=np.array([i in relevant for i in ranked[:k]],float)
    discounts=1/np.log2(np.arange(2,len(hits)+2))
    ideal=np.sum(1/np.log2(np.arange(2,min(k,len(relevant))+2)))
    return np.array([hits.sum()/len(relevant),hits.sum()/k,
                     hits@discounts/ideal, float(np.any(hits))])

def evaluate(model,events,k=10):
    groups={}
    for u,i,r,_ in events:
        if r>=4:
            groups.setdefault(int(u),set()).add(int(i))
    rows=[]; warm=[]; cold=[]; coverage=set(); times=[]
    catalog=set(model.items.tolist()); targets=unavailable=0
    for u,rel in sorted(groups.items()):
        start=time.perf_counter()
        ranked,_=model.recommend(u,k)
        times.append((time.perf_counter()-start)*1000)
        row=metrics(ranked,rel,k); rows.append(row)
        idx=model.user_index.get(u)
        (warm if idx is not None and model.positives[idx].any() else cold).append(row)
        coverage.update(ranked.tolist()); targets+=len(rel); unavailable+=len(rel-catalog)
    def summarize(r):
        return dict(zip(("recall","precision","ndcg","hit_rate"),np.mean(r,axis=0).tolist())) if r else None
    return {"k":k,"users":len(rows),"warm_users":len(warm),"cold_users":len(cold),
            "targets":targets,"unavailable_targets":unavailable,
            "overall":summarize(rows),"warm":summarize(warm),"cold":summarize(cold),
            "coverage":len(coverage)/len(catalog),"catalog":len(catalog),
            "latency_ms_p50":float(np.median(times)),"latency_ms_p95":float(np.quantile(times,.95))}

def paired_bootstrap(model,baseline,events,k=10,seed=42,reps=2000):
    groups={}
    for u,i,r,_ in events:
        if r>=4: groups.setdefault(int(u),set()).add(int(i))
    delta=np.array([metrics(model.recommend(u,k)[0],rel,k)[2]-
                    metrics(baseline.recommend(u,k)[0],rel,k)[2]
                    for u,rel in sorted(groups.items())])
    rng=np.random.default_rng(seed)
    sampled=delta[rng.integers(0,len(delta),(reps,len(delta)))].mean(axis=1)
    return {"mean_ndcg_difference":float(delta.mean()),"user_bootstrap_95_ci":np.quantile(sampled,[.025,.975]).tolist(),
            "repetitions":reps,"assumption":"users exchangeable; temporal and exposure bias not modeled"}
