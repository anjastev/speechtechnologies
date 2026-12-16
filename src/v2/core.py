import time
class Progress:
    def __init__(self,total,label):
        self.total=max(1,total); self.label=label; self.start=time.monotonic(); self.update(0,'Starting')
    def update(self,n,message=''):
        elapsed=time.monotonic()-self.start; fraction=min(1,n/self.total); eta=f'{elapsed*(1-fraction)/fraction:.0f}s' if fraction else '?'
        bar='#'*int(25*fraction)+'-'*(25-int(25*fraction))
        print(f'[{bar}] {100*fraction:6.2f}% | {self.label} | {n}/{self.total} | elapsed {elapsed:.0f}s | ETA {eta} | {message}',flush=True)

from pathlib import Path
import numpy as np, pandas as pd, joblib
from sklearn.model_selection import StratifiedGroupKFold, GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestClassifier
from sklearn.metrics import f1_score, accuracy_score, recall_score, roc_auc_score, mean_absolute_error, mean_squared_error, r2_score
from sklearn.base import clone
ROOT=Path(__file__).resolve().parents[2]; D=ROOT/'data/processed'; OUT=ROOT/'reports/v2'; MODELS=ROOT/'models/v2'
for p in (OUT,MODELS): p.mkdir(parents=True,exist_ok=True)
LABELS=['angry','disgust','fearful','happy','neutral','sad']
def pipe(m): return make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),m)
def emotion():
    xs=[]; ms=[]
    for ds in ['RAVDESS','CREMA-D']:
        p=D/'COMBINED/wav2vec2/embedding_variants/WavLM_base_plus'/ds
        x=np.load(p/'mean_std_1536.npy'); m=pd.read_csv(p/'metadata.csv'); assert len(x)==len(m)
        assert m.actor_id.notna().all(); m['emotion']=m.emotion.str.lower(); keep=m.emotion.isin(LABELS); m=m.loc[keep].copy(); m['dataset']=ds; m['group']=ds+'_'+m.actor_id.astype(str); xs.append(x[keep]); ms.append(m)
    return np.vstack(xs),pd.concat(ms,ignore_index=True)
def acoustic(m):
    progress=Progress(len(m),"Audio features")
    import sys
    sys.path.insert(0,str(ROOT/'src')); from common_features import extract_common_features
    rows=[]
    for ds, subset in m.groupby('dataset',sort=False):
        index={}
        for p in (ROOT/'data/raw'/ds).rglob('*.wav'): index.setdefault(p.name.lower(),[]).append(p)
        for i,r in subset.iterrows():
            name=str(r['filename'] if 'filename' in r and pd.notna(r['filename']) else r['audio_path']).replace('\\','/').split('/')[-1].lower(); paths=index.get(name,[])
            if len(paths)!=1: raise ValueError(f'Audio match {ds} {name}: {len(paths)}')
            rows.append((i,extract_common_features(paths[0])))
            if len(rows)%25==0 or len(rows)==len(m): progress.update(len(rows),ds)
    return pd.DataFrame([r for _,r in rows],index=[i for i,_ in rows]).loc[m.index]
def stress():
    a,b=[pd.read_csv(D/'MAS'/f'mas_{s}_group_split.csv') for s in ['train','test']]
    meta='dataset_source label_type stress_label stress_score target split session participant recording_id filename audio_filename audio_file source_video annotation_file window_index start_sec end_sec window_size recording_duration fused_mean fused_min fused_max fused_std'.split(); cols=[c for c in a if c not in meta]; assert len(cols)==63
    assert a.source_video.notna().all() and b.source_video.notna().all(); assert not set(a.source_video)&set(b.source_video)
    return a,b,cols
def regression():
    p=D/'VerBIO/regression'; a,b=[pd.read_csv(p/f'verbio_regression_{s}.csv') for s in ['train','test']]; cols=(p/'verbio_regression_feature_columns.txt').read_text(encoding='utf-8').splitlines(); cols=[c.strip() for c in cols if c.strip()]; assert len(cols)==63; assert a.participant.notna().all() and b.participant.notna().all(); assert not set(a.participant)&set(b.participant); return a,b,cols
def cv_class(x,y,g,models,tag):
    rows=[]; splits=list(StratifiedGroupKFold(5,shuffle=True,random_state=42).split(x,y,g))
    progress=Progress(len(models)*len(splits),tag+" CV")
    for name,model in models.items():
        for k,(a,b) in enumerate(splits):
            progress.update(len(rows),f"Training {name}, fold {k+1}/5"); assert not set(g[a])&set(g[b]); p=clone(model).fit(x[a],y[a]).predict(x[b]); row=dict(model=name,fold=k+1,macro_f1=f1_score(y[b],p,average='macro'),accuracy=accuracy_score(y[b],p)); rows.append(row); print(row,flush=True); progress.update(len(rows),f"Finished {name}, fold {k+1}/5")
    df=pd.DataFrame(rows); df.to_csv(OUT/f'{tag}_cv.csv',index=False); return df.groupby('model').macro_f1.mean().idxmax()
def regmetrics(y,p): return dict(MAE=mean_absolute_error(y,p),RMSE=mean_squared_error(y,p)**.5,R2=r2_score(y,p))
