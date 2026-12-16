"""Read-only loader for the exact V2 feature caches and group manifests."""
from pathlib import Path
from dataclasses import dataclass
import hashlib, json, time, os, sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
LABELS = ["angry","disgust","fearful","happy","neutral","sad"]
STRESS_COLS = [f"mfcc_{i}_{s}" for i in range(1,14) for s in ("mean","std")] + [f"chroma_{i}_{s}" for i in range(1,13) for s in ("mean","std")] + [f"{name}_{s}" for name in ("zcr","rms","centroid","bandwidth","rolloff") for s in ("mean","std")] + ["f0_median","f0_std","voiced_ratio"]

class Progress:
    def __init__(self, total, label):
        self.total=max(1,total); self.label=label; self.start=time.monotonic(); self.show(0,"Starting")
    def show(self,i,msg=""):
        rate=min(1,i/self.total); elapsed=time.monotonic()-self.start
        eta=f"{elapsed*(1-rate)/rate/60:.1f} min" if rate else "?"
        print(f"[{'#'*int(rate*25):25s}] {rate:6.2%} | {self.label} | {i}/{self.total} | elapsed {elapsed/60:.1f} min | ETA {eta} | {msg}",flush=True)

def csv(path):
    if not path.is_file(): raise FileNotFoundError(str(path))
    return pd.read_csv(path)
def npy(path):
    if not path.is_file(): raise FileNotFoundError(str(path))
    return np.load(path,allow_pickle=False)
def atomic_json(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+".tmp"); tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf-8"); tmp.replace(path)
def atomic_csv(path,df):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+".tmp"); df.to_csv(tmp,index=False); tmp.replace(path)
def atomic_np(path,arr):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+".tmp")
    with tmp.open("wb") as f: np.save(f,arr,allow_pickle=False)
    tmp.replace(path)
def sha_file(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(2**20),b""): h.update(chunk)
    return h.hexdigest()
def require(condition,message):
    if not condition: raise ValueError(message)

@dataclass
class Data:
    x: np.ndarray
    y: np.ndarray
    groups: np.ndarray
    meta: pd.DataFrame
    task: str
    acoustic_cols: list
    def __post_init__(self):
        self.x=np.ascontiguousarray(self.x,dtype=np.float32)
        self.y=np.asarray(self.y,dtype=np.float32 if self.task=="verbio" else np.int64)
        self.groups=np.asarray(self.groups,dtype=str)
        self.meta=self.meta.reset_index(drop=True)
        require(len(self.x)==len(self.y)==len(self.groups)==len(self.meta),"Length mismatch")
        require(self.x.ndim==2 and np.isfinite(self.x).all(),"Invalid features; rerun V2 audit, do not silently impute")
        require(np.isfinite(self.y).all(),"Invalid labels")
    def signature(self):
        h=hashlib.sha256(); h.update(self.x);h.update(self.y)
        h.update(pd.util.hash_pandas_object(self.meta,index=False).to_numpy().tobytes())
        h.update(json.dumps(self.acoustic_cols).encode()); return h.hexdigest()
    def subset(self,ix):
        return Data(self.x[ix],self.y[ix],self.groups[ix],self.meta.iloc[ix],self.task,self.acoustic_cols)

def load_emotion(root):
    out=root/"reports/v2"; d=root/"data/processed"
    h=npy(out/"emotion_hybrid.npy"); meta=csv(out/"hybrid_manifest.csv")
    cols=list(csv(out/"emotion_acoustic.csv").columns)
    require(h.shape==(len(meta),1568) and len(cols)==32,"Expected V2 hybrid 1536 + 32")
    expected=[]; blocks=[]
    for ds in ("RAVDESS","CREMA-D"):
        p=d/"COMBINED/wav2vec2/embedding_variants/WavLM_base_plus"/ds
        m=csv(p/"metadata.csv"); x=npy(p/"mean_std_1536.npy")
        require(x.shape==(len(m),1536),"Invalid WavLM array")
        require(m.actor_id.notna().all(),"Missing actor ID")
        m["emotion"]=m.emotion.astype(str).str.lower(); keep=m.emotion.isin(LABELS)
        m=m.loc[keep].copy();m["dataset"]=ds;m["group"]=ds+"_"+m.actor_id.astype(str)
        expected.append(m);blocks.append(x[keep.to_numpy()])
    ref=pd.concat(expected,ignore_index=True)
    pd.testing.assert_frame_equal(meta,ref,check_dtype=False)
    require(np.allclose(h[:,:1536],np.vstack(blocks),rtol=1e-5,atol=1e-7),"SSL / hybrid mismatch")
    y=np.array([LABELS.index(s) for s in meta.emotion])
    require(set(y)==set(range(6)),"Missing emotion classes")
    return Data(h,y,meta.group,meta,"emotion",cols)

def load_stress(root,task):
    d=root/"data/processed"; ad=root/"reports/v2/advanced"
    if task=="mas":
        paths=[d/"MAS"/f"mas_{s}_group_split.csv" for s in ("train","test")]
        cols=STRESS_COLS; group="source_video"
    else:
        p=d/"VerBIO/regression";paths=[p/f"verbio_regression_{s}.csv" for s in ("train","test")]
        cols=[s.strip() for s in (p/"verbio_regression_feature_columns.txt").read_text(encoding="utf-8-sig").splitlines() if s.strip()]
        require(len(cols)==63 and set(cols)==set(STRESS_COLS),"VerBIO acoustic schema mismatch")
        group="participant"
    a,b=[csv(p) for p in paths]
    require(a[group].notna().all() and b[group].notna().all(),f"Missing {group}")
    require(not set(a[group].astype(str))&set(b[group].astype(str)),f"Group leakage: {task}")
    m=pd.concat([a,b],ignore_index=True); old=csv(ad/f"{task}_manifest.csv")
    pd.testing.assert_frame_equal(m,old,check_dtype=False,rtol=1e-9,atol=1e-10)
    z=npy(ad/f"{task}_ssl.npy"); require(z.shape==(len(m),1536),"Invalid stress SSL shape")
    require(len(cols)==63 and set(cols)<=set(m),"Missing 63 acoustic features")
    x=np.column_stack([z,m[cols].to_numpy(dtype=np.float32)])
    if task=="mas":
        require(set(m.target)=={"stress","no_stress"},"Unexpected MAS labels")
        y=(m.target=="stress").to_numpy(int)
    else:
        y=m.fused_mean.to_numpy(float); require(np.all((0<=y)&(y<=1)),"Regression target outside [0,1]")
    return Data(x[:len(a)],y[:len(a)],a[group],a,task,cols),Data(x[len(a):],y[len(a):],b[group],b,task,cols)

def sequences(data,length):
    """Past-only contiguous 5-second windows; no crossing split, speaker or recording."""
    m=data.meta; keys=["participant","session","audio_file","start_sec"]
    require(set(keys)<=set(m),"Missing temporal metadata")
    require(m[keys].notna().all().all(),"Missing temporal metadata values")
    groups=list(m[keys[:-1]].astype(str).itertuples(index=False,name=None))
    starts=m.start_sec.to_numpy(float)
    # Round only at sub-millisecond precision; reject duplicate windows.
    lookup={(g,round(float(t),4)):i for i,(g,t) in enumerate(zip(groups,starts))}
    require(len(lookup)==len(m),"Duplicate sequence windows")
    ix=np.empty((len(m),length),dtype=np.int64)
    for i,(g,t) in enumerate(zip(groups,starts)):
        row=[i]; last=i; contiguous=True
        for lag in range(1,length):
            j=lookup.get((g,round(float(t)-5*lag,4))) if contiguous else None
            if j is None: contiguous=False
            else: last=j
            row.append(last)
        ix[i]=row[::-1]
    return ix

def load_tess(root,accols,needs_acoustic,cache):
    p=root/"data/processed/TESS/WavLM_base_plus"; m=csv(p/"metadata.csv"); x=npy(p/"embeddings.npy")
    require(x.shape==(len(m),1536),"TESS embeddings mismatch")
    m["emotion"]=m.emotion.astype(str).str.lower();keep=m.emotion.isin(LABELS)
    m=m.loc[keep].reset_index(drop=True);x=x[keep.to_numpy()]
    require(set(m.emotion)==set(LABELS),"Missing TESS class")
    y=np.array([LABELS.index(s) for s in m.emotion])
    if "actor_id" in m and m.actor_id.notna().all(): g=m.actor_id.astype(str)
    elif "speaker" in m and m.speaker.notna().all(): g=m.speaker.astype(str)
    else:
        names=m["filename"] if "filename" in m else m["audio_path"]
        g=names.astype(str).str.replace("\\","/",regex=False).str.rsplit("/",n=1).str[-1].str.split("_").str[0].str.upper()
        if not set(g)<={"OAF","YAF"}: g=pd.Series(["unknown"]*len(m))
    m["dataset"]="TESS";m["group"]=g
    if not needs_acoustic:
        # Models marked SSL slice the first 1536; no synthetic acoustic feature is used.
        return Data(x,y,g,m,"emotion",[])
    sys.path.insert(0,str(root/"src"))
    from common_features import extract_common_features
    index={}
    for f in (root/"data/raw/TESS").rglob("*.wav"): index.setdefault(f.name.lower(),[]).append(f)
    rows=[]; progress=Progress(len(m),"TESS acoustic cache")
    cache.mkdir(parents=True,exist_ok=True)
    ext_hash=sha_file(root/"src/common_features.py")
    for i,r in m.iterrows():
        fn=str(r["filename"] if "filename" in r and pd.notna(r["filename"]) else r["audio_path"]).replace("\\","/").rsplit("/",1)[-1]
        matches=index.get(fn.lower(),[]);require(len(matches)==1,f"TESS WAV match {fn}: {len(matches)}")
        f=matches[0]; key=hashlib.sha256(json.dumps([str(f),f.stat().st_size,f.stat().st_mtime_ns,ext_hash,accols]).encode()).hexdigest()
        dest=cache/f"{key}.npy"
        if dest.exists(): row=npy(dest)
        else:
            feat=extract_common_features(f);require(set(accols)<=set(feat),f"Acoustic schema {fn}")
            row=np.array([feat[c] for c in accols],dtype=np.float32);require(np.isfinite(row).all(),f"Nonfinite {fn}");atomic_np(dest,row)
        require(row.shape==(len(accols),),f"Bad cache {fn}");rows.append(row)
        if (i+1)%25==0 or i+1==len(m): progress.show(i+1,fn)
    return Data(np.column_stack([x,np.vstack(rows)]),y,g,m,"emotion",accols)
