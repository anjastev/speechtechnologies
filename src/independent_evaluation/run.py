"""Frozen cross-corpus evaluation. No fit, threshold adjustment or training."""
from pathlib import Path
import argparse, hashlib, json, os, sys, time, tempfile, importlib.util
import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import (accuracy_score, f1_score, confusion_matrix, classification_report,
    recall_score, roc_auc_score, mean_absolute_error, mean_squared_error, r2_score)
from scipy.stats import spearmanr

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src/final_optimization'))
from dataio import Data, LABELS, STRESS_COLS, atomic_csv, atomic_json, sha_file, require, sequences, Progress
from models import predict as reference_predict
from new_models import predict_mas as new_mas_predict
SHARED=['angry','happy','neutral','sad']
MAP=dict(ang='angry',hap='happy',neu='neutral',sad='sad')
MAP.update({s:s for s in SHARED})
OUT=ROOT/'reports/independent_evaluation'

def readj(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def col(d,*names):
    for n in names:
        if n in d.columns:return n
    raise ValueError(f'Missing any of {names}; found {list(d.columns)}')
def load_iemocap():
    f=ROOT/'data/processed/IEMOCAP/iemocap_utterance_features.csv'
    require(f.is_file(),f'Missing {f}')
    d=pd.read_csv(f)
    uid=col(d,'utterance_id','utterance','turn_id','utterance_name','utterance_file','id')
    e=col(d,'emotion','emotion_label','emotion_code','emotion_raw')
    d=d.rename(columns={uid:'id',e:'emotion_raw'}).copy()
    d['id']=d.id.astype(str)
    d['emotion']=d.emotion_raw.astype(str).str.lower().map(MAP).fillna('')
    require(d.id.is_unique,'Duplicate utterance IDs')
    # IEMOCAP canonical IDs encode the speaker (Ses01F..._F000).
    d['speaker']=d.id.str.extract(r'^(Ses\d{2})',expand=False)+d.id.str.extract(r'_([FM])\d+$',expand=False)
    require(d.speaker.notna().all(),'Cannot reconstruct IEMOCAP speaker IDs; inspect IDs')
    require(set(['valence','arousal','dominance'])<=set(d.columns),'VAD columns missing')
    index={}
    for p in (ROOT/'data/raw/IEMOCAP').rglob('*.wav'):
        index.setdefault(p.stem.lower(),[]).append(p)
    paths=[]
    for ident in d.id:
        hits=index.get(Path(ident.replace('\\','/')).stem.lower(),[])
        require(len(hits)==1,f'{ident}: expected exactly one utterance WAV, got {len(hits)}')
        paths.append(str(hits[0]))
    d['path']=paths
    d['dataset']='IEMOCAP'
    return d[['id','speaker','path','dataset','emotion','emotion_raw','valence','arousal','dominance']]

def load_external(manifest):
    d=pd.read_csv(manifest,keep_default_na=False)
    require(set(['id','speaker','path','stress_label','stress_rating'])<=set(d.columns),'Use manifest template')
    require(len(d)>0 and d.id.is_unique,'Empty manifest or duplicate IDs')
    require(d.speaker.astype(str).str.strip().ne('').all(),'Speaker IDs required')
    for c in ('id','speaker','path'):d[c]=d[c].astype(str)
    require(set(d.stress_label.astype(str))<={'','0','1'},'stress_label: 0 / 1 or empty; never derive from emotion')
    d['stress_rating']=pd.to_numeric(d.stress_rating.replace('',np.nan),errors='raise')
    require(d.stress_rating.dropna().between(0,1).all(),'Ratings must be normalized by known scale to [0,1]')
    require(d.stress_rating.notna().any() or d.stress_label.astype(str).ne('').any(),'No direct labels supplied')
    def resolve(s):
        q=Path(s)
        q=q if q.is_absolute() else manifest.parent/q
        q=q.resolve()
        require(q.is_file(),f'Missing {q}')
        require('raw' in [x.lower() for x in q.parts],f'Place authorized corpus in data/raw, got {q}')
        return str(q)
    d['path']=d.path.map(resolve)
    require(d.path.is_unique,'One row per unique recording required')
    prohibited={'iemocap','tess','crema-d','ravdess','mas','verbio'}
    require(not any(any(x.lower() in prohibited for x in Path(p).parts) for p in d.path),'External manifest must be a new corpus, not any prior corpus')
    d['dataset']='NEW_STRESS';d['emotion']=''
    return d

def frozen_models():
    ref=ROOT/'reports/conference_validation/today'; rm=ROOT/'models/conference_validation/today'
    fin=ROOT/'reports/final_optimization';fm=ROOT/'models/final_optimization'
    configs={}
    audit={}
    for name,task,sel,base,kind in [
      ('emotion_final','emotion',readj(fin/'emotion_selection.json'),None,'reference'),
      ('mas_previous','mas',readj(ref/'mas_selection.json'),rm,'reference'),
      ('mas_final','mas',readj(fin/'mas_selection.json'),None,'new'),
      ('verbio_final','verbio',readj(ref/'verbio_selection.json'),rm,'reference')]:
        if base is None:
            old=sel['source']=='previous_frozen'
            base=(rm/task/sel['reference_key']) if old else (fm/task/sel['key'])
            kind='reference' if old else 'new'
        else:base=base/task/sel['key']
        bundles=[]; hashes={}
        for spec in sel['selected']:
            p=base/f"{spec['name']}.joblib";h=sha_file(p)
            require(h==sel['model_sha256'][spec['name']],f'Hash mismatch: {p}')
            hashes[str(p.relative_to(ROOT))]=h;bundles.append(joblib.load(p))
        configs[name]=(task,bundles,float(sel.get('threshold',.5)),kind)
        audit[name]={'hashes':hashes,'threshold':configs[name][2],'specs':sel['selected']}
    # V2 MAS comparison: export pre-existing checkpoints, no fit.
    import torch
    sys.path.insert(0,str(ROOT/'src/v2'))
    try:
        from deep import Net
        from core import stress
        require(stress()[2]==STRESS_COLS,'V2 MAS acoustic order differs; stop before inference')
    finally:sys.path.pop(0)
    v2=ROOT/'models/v2/final'; nets=[]
    hashes={}
    for i,kind in enumerate(('mlp','residual')):
        p=v2/f'mas_{i}.pt'; hashes[str(p.relative_to(ROOT))]=sha_file(p)
        ck=torch.load(p,map_location='cpu',weights_only=False)
        net=Net(1599,2,kind);net.load_state_dict(ck['state']);net.eval()
        nets.append((net,ck['stats']))
    t=float(readj(v2/'mas_threshold.json')['threshold'])
    configs['mas_v2']=('mas',nets,t,'v2')
    audit['mas_v2']={'hashes':hashes,'threshold':t,'specs':['mlp','residual']}
    return configs,audit

def calc(config,data,threads):
    task,bundles,t,kind=config; predictions=[]
    if kind=='v2':
        import torch
        with torch.inference_mode():
            for net,(med,m,s) in bundles:
                z=np.clip((np.where(np.isfinite(data.x),data.x,med)-m)/s,-10,10).astype('float32')
                predictions.append(np.concatenate([net(torch.from_numpy(z[i:i+256])).softmax(1).numpy() for i in range(0,len(z),256)]))
    else:
        for b in bundles:
            predictions.append(reference_predict(b,data,threads) if kind=='reference' else new_mas_predict(b,data))
    p=np.mean(predictions,axis=0)
    require(np.isfinite(p).all() and len(p)==len(data.x),'Bad predictions')
    return p

def import_extractor(name,rel):
    spec=importlib.util.spec_from_file_location(name,ROOT/'src'/rel);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    return m.extract_features

class Features:
    def __init__(self,threads):
        import torch, librosa, soundfile
        from transformers import AutoFeatureExtractor,WavLMModel
        torch.set_num_threads(threads)
        self.torch,self.librosa,self.sf=torch,librosa,soundfile
        sys.path.insert(0,str(ROOT/'src'))
        from common_features import extract_common_features
        self.emotion=extract_common_features
        self.mas=import_extractor('extract_mas','mas/phase4/02_extract_mas_window_features.py')
        self.verbio=import_extractor('extract_verbio','verbio/10_extract_verbio_window_features.py')
        self.ecols=list(pd.read_csv(ROOT/'reports/v2/emotion_acoustic.csv',nrows=0).columns)
        self.vcols=[s.strip() for s in (ROOT/'data/processed/VerBIO/regression/verbio_regression_feature_columns.txt').read_text(encoding='utf-8-sig').splitlines() if s.strip()]
        require(len(self.ecols)==32 and set(self.vcols)==set(STRESS_COLS),'Feature schema mismatch')
        print('Loading pretrained WavLM (no training; first load may download)',flush=True)
        self.processor=AutoFeatureExtractor.from_pretrained('microsoft/wavlm-base-plus')
        self.model=WavLMModel.from_pretrained('microsoft/wavlm-base-plus').eval()
        self.sig=hashlib.sha256(json.dumps([sha_file(ROOT/'src/common_features.py'),sha_file(ROOT/'src/mas/phase4/02_extract_mas_window_features.py'),sha_file(ROOT/'src/verbio/10_extract_verbio_window_features.py'),self.ecols,self.vcols,sha_file(Path(__file__)),getattr(self.model.config,'_commit_hash',None)]).encode()).hexdigest()
    def emb(self,a):
        with self.torch.inference_mode():
            h=self.model(**self.processor(a,sampling_rate=16000,return_tensors='pt')).last_hidden_state[0]
            return self.torch.cat([h.mean(0),h.std(0,unbiased=False)]).numpy()
    def run(self,path,emo,stress):
        a,_=self.librosa.load(path,sr=16000,mono=True)
        require(np.isfinite(a).all(),f'Invalid waveform {path}')
        x=np.empty((0,1568),np.float32);mas=[];vb=[];starts=[]
        # Whole utterance for SER, no 5s segmentation of emotion.
        if emo and len(a)>=400:
            ac=self.emotion(Path(path))
            x=np.array([np.r_[self.emb(a),[ac[c] for c in self.ecols]]],dtype=np.float32)
        # Full, nonoverlapping five-second windows; no padding of short clips.
        if stress:
            for i in range(len(a)//80000):
                w=a[i*80000:(i+1)*80000]
                if np.sqrt(np.mean(w*w))<1e-4:continue
                z=self.emb(w);m=self.mas(w);v=self.verbio(w)
                mas.append(np.r_[z,[m[c] for c in STRESS_COLS]])
                vb.append(np.r_[z,[v[c] for c in self.vcols]])
                starts.append(i*5)
        result=dict(e=x,m=np.array(mas,dtype=np.float32).reshape(-1,1599),v=np.array(vb,dtype=np.float32).reshape(-1,1599),starts=np.array(starts,dtype=np.int64),duration=len(a)/16000)
        require(all(np.isfinite(v).all() for v in result.values()),f'Nonfinite features {path}')
        return result

def collect(d,configs,threads,out,stress_only=False):
    ex=Features(threads);cache=OUT/'feature_cache';cache.mkdir(parents=True,exist_ok=True)
    erows=[];ef=[];mrows=[];mf=[];vf=[];exclusions=[]
    prog=Progress(len(d),'Independent feature extraction (resumable)')
    for i,r in enumerate(d.to_dict('records'),1):
        p=Path(r['path']);emo=not stress_only and r['emotion'] in SHARED
        k=hashlib.sha256(json.dumps([str(p),p.stat().st_size,p.stat().st_mtime_ns,ex.sig,emo]).encode()).hexdigest()
        dst=cache/f'{k}.npz'
        if not dst.exists():
            arr=ex.run(p,emo,True)
            tmp=cache/f'{k}.tmp'
            with tmp.open('wb') as f:np.savez_compressed(f,**arr)
            tmp.replace(dst)
        with np.load(dst,allow_pickle=False) as z:
            if len(z['e']):erows.append(r);ef.append(z['e'][0])
            elif emo:exclusions.append({'id':r['id'],'task':'emotion','reason':'too_short'})
            if not len(z['m']):exclusions.append({'id':r['id'],'task':'stress','reason':'no_full_nonsilent_5s_window'})
            for j,s in enumerate(z['starts']):
                mrows.append(dict(r,participant=r['speaker'],session=r['id'],audio_file=r['id'],start_sec=float(s)))
                mf.append(z['m'][j]);vf.append(z['v'][j])
        prog.show(i,r['id'])
    atomic_csv(out/'exclusions.csv',pd.DataFrame(exclusions,columns=['id','task','reason']))
    if erows:
        meta=pd.DataFrame(erows);y=meta.emotion.map(LABELS.index).to_numpy()
        data=Data(np.vstack(ef),y,meta.speaker.to_numpy(),meta,'emotion',ex.ecols)
        p=calc(configs['emotion_final'],data,threads)
        for j,s in enumerate(LABELS):meta['p_'+s]=p[:,j]
        meta['prediction']=[LABELS[i] for i in p.argmax(1)]
        restricted=[LABELS.index(s) for s in SHARED]
        meta['prediction_4']=[SHARED[i] for i in p[:,restricted].argmax(1)]
        atomic_csv(out/'emotion_predictions.csv',meta.drop(columns=['path']))
    else:require(stress_only,'No emotion predictions available')
    if mrows:
        m=pd.DataFrame(mrows);n=len(m)
        mas=Data(np.vstack(mf),np.zeros(n,int),m.speaker,m,'mas',STRESS_COLS)
        vb=Data(np.vstack(vf),np.zeros(n),m.speaker,m,'verbio',ex.vcols)
        for name in ('mas_v2','mas_previous','mas_final'):m[name]=calc(configs[name],mas,threads)[:,1]
        m['verbio_final']=calc(configs['verbio_final'],vb,threads)
        atomic_csv(out/'stress_window_predictions.csv',m.drop(columns=['path']))
        base=d.drop(columns=['path']).set_index('id')
        scores=['mas_v2','mas_previous','mas_final','verbio_final']
        avg=m.groupby('id')[scores].mean().join(m.groupby('id').size().rename('n_windows')).join(base)
        avg=avg.reset_index()
        atomic_csv(out/'stress_recording_predictions.csv',avg)
    else:require(False,'No complete nonsilent five-second stress windows found')

def bootstrap(d,fun,reps=500):
    # Resample speakers, not windows; conditional descriptive interval.
    rng=np.random.default_rng(42);groups=list(d.groupby('speaker').indices.values())
    if len(groups)<2:return (np.nan,np.nan)
    values=[]
    for _ in range(reps):
        ix=np.concatenate([groups[j] for j in rng.integers(len(groups),size=len(groups))])
        try:
            a=fun(d.iloc[ix])
            if np.isfinite(a):values.append(a)
        except ValueError:pass
    return tuple(np.quantile(values,[.025,.975])) if len(values)>=100 else (np.nan,np.nan)

def score(out,configs,stress_only=False):
    rows=[]
    if not stress_only:
        d=pd.read_csv(out/'emotion_predictions.csv')
        require(set(d.emotion)==set(SHARED),'Missing one of four predeclared emotions')
        for p in ['prediction','prediction_4']:
            # All predictions of other classes count as errors for the primary 6-output evaluation.
            f=lambda z:f1_score(z.emotion,z[p],labels=SHARED,average='macro',zero_division=0)
            lo,hi=bootstrap(d,f)
            rows.append(dict(model='emotion_final',protocol=p,n=len(d),speakers=d.speaker.nunique(),macro_f1=f(d),accuracy=accuracy_score(d.emotion,d[p]),f1_ci_low=lo,f1_ci_high=hi))
            labels=SHARED if p=='prediction_4' else LABELS
            cm=pd.crosstab(d.emotion,d[p]).reindex(index=SHARED,columns=labels,fill_value=0)
            cm.to_csv(out/f'emotion_{p}_confusion.csv')
            pd.DataFrame(classification_report(d.emotion,d[p],labels=SHARED,output_dict=True,zero_division=0)).T.to_csv(out/f'emotion_{p}_classes.csv')
        atomic_csv(out/'emotion_metrics.csv',pd.DataFrame(rows));print(pd.DataFrame(rows).to_string(index=False))
    d=pd.read_csv(out/'stress_recording_predictions.csv')
    scores=['mas_v2','mas_previous','mas_final','verbio_final']
    rows=[]
    if not stress_only:
        for s in scores:
            for v in ['valence','arousal','dominance']:
                z=d.dropna(subset=[v,s])
                f=lambda a:spearmanr(a[v],a[s]).statistic
                lo,hi=bootstrap(z,f)
                rows.append(dict(model=s,dimension=v,n=len(z),speakers=z.speaker.nunique(),spearman_r=f(z),ci_low=lo,ci_high=hi,protocol='exploratory association, not stress accuracy'))
        atomic_csv(out/'stress_vad_correlations.csv',pd.DataFrame(rows))
        atomic_csv(out/'stress_by_emotion.csv',d.groupby('emotion_raw')[scores].agg(['count','mean','std']).reset_index())
    else:
        for s in scores[:3]:
            z=d.dropna(subset=['stress_label']).copy()
            if not len(z):continue
            y=z.stress_label.astype(int);require(set(y)=={0,1},'Both binary labels required')
            t=configs[s][2];p=(z[s]>=t).astype(int)
            fun=lambda a:f1_score(a.stress_label.astype(int),(a[s]>=t).astype(int),labels=[0,1],average='macro',zero_division=0)
            lo,hi=bootstrap(z,fun)
            rows.append(dict(model=s,n=len(z),speakers=z.speaker.nunique(),threshold=t,macro_f1=fun(z),accuracy=accuracy_score(y,p),recall=recall_score(y,p),specificity=recall_score(y,p,pos_label=0),auc=roc_auc_score(y,z[s]),f1_ci_low=lo,f1_ci_high=hi))
            pd.DataFrame(confusion_matrix(y,p,labels=[0,1]),index=[0,1],columns=[0,1]).to_csv(out/f'{s}_confusion.csv')
        z=d.dropna(subset=['stress_rating'])
        if len(z)>=2:
            y=z.stress_rating;p=z.verbio_final
            lo,hi=bootstrap(z,lambda a:mean_absolute_error(a.stress_rating,a.verbio_final))
            rows.append(dict(model='verbio_final',n=len(z),speakers=z.speaker.nunique(),MAE=mean_absolute_error(y,p),RMSE=mean_squared_error(y,p)**.5,R2=r2_score(y,p) if y.nunique()>1 else np.nan,Spearman=spearmanr(y,p).statistic,mae_ci_low=lo,mae_ci_high=hi))
        atomic_csv(out/'external_stress_metrics.csv',pd.DataFrame(rows));print(pd.DataFrame(rows).to_string(index=False))
    print('Results:',out,flush=True)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('action',choices=['audit','iemocap','external'])
    ap.add_argument('--manifest',type=Path)
    ap.add_argument('--pilot',type=int,default=0,help='Diagnostic subset only; separate output')
    ap.add_argument('--threads',type=int,default=min(4,os.cpu_count() or 1))
    a=ap.parse_args();require(0<=a.pilot,'Negative pilot')
    external=a.action=='external'
    if external:require(a.manifest is not None,'Supply authorized annotated manifest')
    d=load_external(a.manifest.resolve()) if external else load_iemocap()
    configs,audit=frozen_models()
    print(f'Audit OK: {len(d)} recordings, {d.speaker.nunique()} speakers. Four-class counts:',d.emotion.value_counts().to_dict(),flush=True)
    if a.action=='audit':return
    if a.pilot:
        d=d.sample(n=min(a.pilot,len(d)),random_state=42).sort_values('id').reset_index(drop=True)
    out=OUT/('external' if external else 'iemocap')/('pilot' if a.pilot else 'full')
    out.mkdir(parents=True,exist_ok=True)
    # Lock model identities and the input set before extracting or reporting scores.
    frozen={'models':audit,'manifest_sha256':hashlib.sha256(d.to_csv(index=False).encode()).hexdigest(),'code_sha256':sha_file(Path(__file__)),'pilot':a.pilot,'protocol':'no fitting; no threshold tuning; group bootstrap; exploratory IEMOCAP VAD'}
    lock=out/'freeze.json'
    if lock.exists():require(readj(lock)==frozen,'Frozen input/models changed; preserve prior output and investigate')
    else:atomic_json(lock,frozen)
    collect(d,configs,a.threads,out,external)
    score(out,configs,external)
    atomic_json(out/'complete.json',{'status':'complete','input_recordings':len(d),'pilot':bool(a.pilot),'not_stress_ground_truth':not external})
if __name__=='__main__':main()
