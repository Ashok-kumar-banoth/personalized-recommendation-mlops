"""Local content-addressed registry. No pickle or uploaded model artifacts."""
import hashlib,json,os,tempfile
from pathlib import Path
import numpy as np
from .models import Model

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def write_model(model,root,metadata):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    version=hashlib.sha256(json.dumps(metadata,sort_keys=True).encode()).hexdigest()[:16]
    arrays={k:v for k,v in vars(model).items() if isinstance(v,np.ndarray)}
    with tempfile.TemporaryDirectory(dir=root) as temp:
        p=Path(temp)/"model.npz";np.savez_compressed(p,**arrays)
        manifest={"version":version,"name":model.name,"sha256":digest(p),"metadata":metadata}
        target=root/version
        if target.exists():
            read_model(root,version)
            return version
        (Path(temp)/"manifest.json").write_text(json.dumps(manifest,indent=2))
        os.replace(temp,target)
    return version

def read_model(root,version):
    if len(version)!=16 or any(c not in "0123456789abcdef" for c in version):
        raise ValueError("Invalid version")
    target=Path(root)/version
    manifest=json.loads((target/"manifest.json").read_text())
    p=target/"model.npz"
    if (manifest["version"]!=version or digest(p)!=manifest["sha256"] or
        hashlib.sha256(json.dumps(manifest["metadata"],sort_keys=True).encode()).hexdigest()[:16]!=version):
        raise ValueError("Artifact integrity failure")
    with np.load(p,allow_pickle=False) as a:
        return Model(name=manifest["name"],**{k:a[k] for k in a.files})
