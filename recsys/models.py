"""Exact top-K retrieval and three independently implemented model families."""
from dataclasses import dataclass
import numpy as np

@dataclass
class Model:
    users: np.ndarray
    items: np.ndarray
    seen: np.ndarray
    positives: np.ndarray
    popularity: np.ndarray
    name: str
    user_vectors: np.ndarray | None = None
    item_vectors: np.ndarray | None = None
    similarity: np.ndarray | None = None

    def __post_init__(self):
        self.user_index={int(v):i for i,v in enumerate(self.users)}

    def score(self,user):
        u=self.user_index.get(int(user))
        if u is None or not self.positives[u].any() or self.name=="popularity":
            scores=self.popularity.copy()
        elif self.name.startswith("itemcf"):
            scores=self.positives[u] @ self.similarity
        else:
            scores=self.user_vectors[u] @ self.item_vectors.T
        if u is not None:
            scores=np.where(self.seen[u],-np.inf,scores)
        return scores

    def recommend(self,user,k=10):
        if not 1<=k<=100:
            raise ValueError("k must be 1..100")
        scores=self.score(user)
        # Stable item-ID tie breaking; never return masked items.
        order=np.lexsort((self.items,-scores))
        order=order[np.isfinite(scores[order])][:k]
        return self.items[order],scores[order]

def matrices(events):
    users=np.unique(events[:,0]); items=np.unique(events[:,1])
    u=np.searchsorted(users,events[:,0]); i=np.searchsorted(items,events[:,1])
    seen=np.zeros((len(users),len(items)),bool); seen[u,i]=True
    p=np.zeros_like(seen,dtype=np.float64); p[u,i]=(events[:,2]>=4)
    return users,items,seen,p

def als(p,rank=32,alpha=20.,reg=.1,epochs=10,seed=42):
    """Hu-Koren-Volinsky weighted implicit MF. Unobserved p=0, c=1."""
    rng=np.random.default_rng(seed)
    y=rng.normal(0,.01,(p.shape[1],rank))
    def update(q,other):
        gram=other.T@other+reg*np.eye(rank)
        out=np.zeros((len(q),rank))
        for j,row in enumerate(q):
            v=other[row>0]
            out[j]=np.linalg.solve(gram+alpha*(v.T@v),(1+alpha)*v.sum(axis=0))
        return out
    for _ in range(epochs):
        x=update(p,y); y=update(p.T,x)
    return x,y

def bpr(p,seen,rank=32,epochs=12,seed=42,lr=.05,reg=.002):
    """Pairwise MF with a sampled unobserved item; mini-batch scatter gradients."""
    rng=np.random.default_rng(seed)
    x=rng.normal(0,.1,(p.shape[0],rank)); y=rng.normal(0,.1,(p.shape[1],rank))
    u,i=np.where(p>0)
    negatives=[np.flatnonzero(~row) for row in seen]
    valid=np.array([len(negatives[j])>0 for j in u])
    u,i=u[valid],i[valid]
    for _ in range(epochs):
        order=rng.permutation(len(u))
        for batch in np.array_split(order,max(1,(len(order)+255)//256)):
            a,b=u[batch],i[batch]
            c=np.array([rng.choice(negatives[j]) for j in a],dtype=int)
            xu,yi,yj=x[a].copy(),y[b].copy(),y[c].copy()
            d=1/(1+np.exp(np.clip(np.sum(xu*(yi-yj),axis=1),-50,50)))
            np.add.at(x,a,lr*(d[:,None]*(yi-yj)-reg*xu))
            np.add.at(y,b,lr*(d[:,None]*xu-reg*yi))
            np.add.at(y,c,lr*(-d[:,None]*xu-reg*yj))
    return x,y

SPECS=("popularity","itemcf-10","itemcf-50","als-16","als-32","bpr-16","bpr-32")
def fit(events,name):
    users,items,seen,p=matrices(events)
    m=Model(users,items,seen,p,p.sum(axis=0),name)
    if name.startswith("itemcf"):
        overlap=p.T@p
        norm=np.sqrt(np.diag(overlap))
        denom=norm[:,None]*norm[None,:]
        sim=np.divide(overlap,denom,out=np.zeros_like(overlap),where=denom>0)
        sim*=overlap/(overlap+float(name.split("-")[1]))
        np.fill_diagonal(sim,0)
        m.similarity=sim
    elif name.startswith("als"):
        m.user_vectors,m.item_vectors=als(p,rank=int(name.split("-")[1]))
    elif name.startswith("bpr"):
        m.user_vectors,m.item_vectors=bpr(p,seen,rank=int(name.split("-")[1]))
    elif name!="popularity":
        raise ValueError("Unknown model")
    return m
