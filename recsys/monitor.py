"""Monitor rating-stream distribution shift, separately from recommendation quality."""
import numpy as np

def js_divergence(p,q):
    p=np.asarray(p,float)+1e-12;q=np.asarray(q,float)+1e-12
    p=p/p.sum();q=q/q.sum();m=(p+q)/2
    return float(.5*np.sum(p*np.log2(p/m))+.5*np.sum(q*np.log2(q/m)))

def monitor(reference,current,known_users,known_items):
    if not len(reference) or not len(current):
        raise ValueError("Empty monitoring window")
    hist=lambda x:np.bincount(x[:,2],minlength=6)[1:]
    js=js_divergence(hist(reference),hist(current))
    unknown_users=float(np.mean(~np.isin(current[:,0],known_users)))
    unknown_items=float(np.mean(~np.isin(current[:,1],known_items)))
    return {"rating_js_bits":js,"unknown_user_event_fraction":unknown_users,
            "unknown_item_event_fraction":unknown_items,
            "alerts":{"rating_shift":js>.05,"unknown_users":unknown_users>.2,
                      "unknown_items":unknown_items>.1},
            "thresholds_heuristic":True,"window_events":len(current)}
