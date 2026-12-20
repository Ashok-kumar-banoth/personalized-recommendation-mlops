"""Public research dataset acquisition and causal split construction."""
from pathlib import Path
import hashlib
import io
import subprocess
import tempfile
import zipfile
import numpy as np

URL = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"
SHA = "50d2a982c66986937beb9ffb3aa76efe955bf3d5c6b761f4e3a7cd717c6a3229"

def download(root=Path("data/ml-100k")):
    root = Path(root)
    # Native curl uses the runner's configured certificate trust; never disable TLS verification.
    with tempfile.TemporaryDirectory() as temp:
        archive = Path(temp) / "ml-100k.zip"
        subprocess.run(["curl", "--fail", "--location", "--retry", "2", "--max-time", "90",
                        "--output", str(archive), URL], check=True)
        raw = archive.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA:
        raise ValueError("Dataset digest mismatch")
    root.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        for name in ("u.data", "u.item", "README"):
            (root / name).write_bytes(z.read("ml-100k/" + name))
    return root

def load(root):
    root = Path(root)
    events = np.loadtxt(root / "u.data", dtype=np.int64)
    titles = {}
    for line in (root / "u.item").read_text(encoding="latin-1").splitlines():
        fields = line.split("|")
        titles[int(fields[0])] = fields[1]
    validate(events)
    if not set(events[:, 1]).issubset(titles):
        raise ValueError("Missing item metadata")
    return events, titles

def validate(events):
    if events.ndim != 2 or events.shape[1] != 4 or not len(events):
        raise ValueError("Expected nonempty user,item,rating,timestamp rows")
    if np.any(events[:, [0,1,3]] <= 0) or np.any((events[:,2]<1)|(events[:,2]>5)):
        raise ValueError("Invalid identifiers, timestamps or ratings")
    if len(np.unique(events[:,:2], axis=0)) != len(events):
        raise ValueError("Duplicate user/item events; dataset contract violated")

def split(events):
    """Global timestamp cutoffs; tied timestamps never cross boundaries."""
    validate(events)
    times = np.sort(events[:,3])
    a,b = times[int(.70*len(times))], times[int(.85*len(times))]
    return events[events[:,3]<a], events[(events[:,3]>=a)&(events[:,3]<b)], events[events[:,3]>=b]

def audit(events):
    users, uc = np.unique(events[:,0],return_counts=True)
    items, ic = np.unique(events[:,1],return_counts=True)
    return {"events":len(events),"users":len(users),"items":len(items),
            "density":len(events)/(len(users)*len(items)),
            "rating_counts":{str(i):int(np.sum(events[:,2]==i)) for i in range(1,6)},
            "min_timestamp":int(events[:,3].min()),"max_timestamp":int(events[:,3].max()),
            "user_activity_quantiles":np.quantile(uc,[0,.25,.5,.75,1]).tolist(),
            "item_activity_quantiles":np.quantile(ic,[0,.25,.5,.75,1]).tolist(),
            "positive_fraction":float(np.mean(events[:,2]>=4))}

def fixture(seed=42):
    """Synthetic test fixture, not a research benchmark."""
    rng=np.random.default_rng(seed)
    rows=[]
    for u in range(1,31):
        ids=rng.choice(np.arange(1,41),20,replace=False)
        for j,i in enumerate(ids):
            rows.append((u,i,int(4 if i%3==u%3 else rng.integers(1,6)),1000+j*30+u))
    return np.array(rows), {i:f"Movie {i}" for i in range(1,41)}
