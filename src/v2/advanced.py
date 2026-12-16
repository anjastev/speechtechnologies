from core import *
from sklearn.decomposition import PCA
from sklearn.compose import ColumnTransformer
from sklearn.svm import SVC, SVR
from sklearn.ensemble import VotingClassifier
from sklearn.dummy import DummyRegressor
from sklearn.metrics import confusion_matrix
import hashlib
A=OUT/'advanced'; M=MODELS/'advanced'; A.mkdir(exist_ok=True); M.mkdir(exist_ok=True)
def save(df,name):
    df.to_csv(A/f'{name}.csv',index=False); print(df.to_string(index=False),flush=True)
def emo():
    x,m=emotion(); h=np.load(OUT/'emotion_hybrid.npy'); old=pd.read_csv(OUT/'hybrid_manifest.csv'); assert m.equals(old) or m.astype(str).equals(old.astype(str)), 'Manifest mismatch'; assert h.shape==(len(m),1568) and np.allclose(h[:,:1536],x); return h,m

def ep(weight=1,dim=None,model=None):
    ssl=make_pipeline(StandardScaler(),PCA(n_components=dim,random_state=42)) if dim else StandardScaler()
    return make_pipeline(ColumnTransformer([('ssl',ssl,slice(0,1536)),('ac',StandardScaler(),slice(1536,1568))],transformer_weights={'ssl':1,'ac':weight}),model if model is not None else LogisticRegression(C=.1,max_iter=1000))
def mlp(alpha=.01): return MLPClassifier(hidden_layer_sizes=(128,),alpha=alpha,max_iter=150,random_state=42,early_stopping=False)
def evaluate(x,y,g,models,name,reg=False):
    splits=list((GroupKFold(5) if reg else StratifiedGroupKFold(5,shuffle=True,random_state=42)).split(x,y,g)); rows=[]; p=Progress(len(models)*5,name)
    for n,model in models.items():
        for k,(tr,va) in enumerate(splits):
            assert not set(g[tr])&set(g[va]); p.update(len(rows),f'{n} fold {k+1}/5'); pred=clone(model).fit(x[tr],y[tr]).predict(x[va]); r=regmetrics(y[va],np.clip(pred,0,1)) if reg else dict(macro_f1=f1_score(y[va],pred,average='macro'),accuracy=accuracy_score(y[va],pred)); rows.append(dict(model=n,fold=k+1,**r)); pd.DataFrame(rows).to_csv(A/f'{name}.partial.csv',index=False); p.update(len(rows),str(r))
    df=pd.DataFrame(rows); save(df,name); return df

def emotion_run(models,name):
    x,m=emo(); return evaluate(x,m.emotion.to_numpy(),m.group.to_numpy(),models,name)
def extract_windows(kind):
    a,b,c=stress() if kind=='mas' else regression(); df=pd.concat([a,b],ignore_index=True); folder=ROOT/'data/raw'/('MAS/clips' if kind=='mas' else 'VerBIO'); index={}
    for p in folder.rglob('*.wav'): index.setdefault(p.name.lower(),[]).append(p)
    paths=[]
    for _,r in df.iterrows():
        name=str(r.audio_filename if kind=='mas' else r.audio_file).replace('\\','/').split('/')[-1].lower(); matches=index.get(name,[]); assert len(matches)==1,(name,matches); paths.append(matches[0])
    import torch, librosa
    from transformers import AutoFeatureExtractor, WavLMModel
    torch.set_num_threads(4); cache=A/f'{kind}_cache'; cache.mkdir(exist_ok=True); p=Progress(len(df),kind+' WavLM'); model=processor=None; rows=[]
    for i,r in df.iterrows():
        path=paths[i]; key=hashlib.sha256(str((path,path.stat().st_size,path.stat().st_mtime_ns,r.start_sec,r.end_sec,'wavlm-base-plus-v1')).encode()).hexdigest(); f=cache/f'{key}.npy'
        if not f.exists():
            if model is None:
                print('Loading WavLM...',flush=True); processor=AutoFeatureExtractor.from_pretrained('microsoft/wavlm-base-plus'); model=WavLMModel.from_pretrained('microsoft/wavlm-base-plus').eval()
            audio,_=librosa.load(path,sr=16000,offset=float(r.start_sec),duration=float(r.end_sec-r.start_sec)); assert len(audio)>=400,(path,i)
            with torch.inference_mode():
                h=model(**processor(audio,sampling_rate=16000,return_tensors='pt')).last_hidden_state[0]; v=torch.cat([h.mean(0),h.std(0,unbiased=False)]).numpy()
            assert np.isfinite(v).all(); tmp=f.with_suffix('.tmp');
            with tmp.open('wb') as fp: np.save(fp,v)
            tmp.replace(f)
        rows.append(np.load(f)); p.update(i+1,path.name)
    np.save(A/f'{kind}_ssl.npy',np.stack(rows)); df.to_csv(A/f'{kind}_manifest.csv',index=False)
def stress_data(kind,mode):
    a,b,c=stress() if kind=='mas' else regression(); df=pd.concat([a,b],ignore_index=True); x=df[c].to_numpy(float)
    if mode!='acoustic':
        old=pd.read_csv(A/f'{kind}_manifest.csv'); pd.testing.assert_frame_equal(df,old,check_dtype=False,rtol=1e-9,atol=1e-10); z=np.load(A/f'{kind}_ssl.npy'); assert z.shape==(len(df),1536); x=z if mode=='ssl' else np.column_stack([z,x])
    return a,b,df,x

def stress_models(): return {'LR':pipe(LogisticRegression(C=.1,max_iter=1500,class_weight='balanced')),'ExtraTrees':pipe(ExtraTreesClassifier(n_estimators=200,min_samples_leaf=3,n_jobs=4,random_state=42,class_weight='balanced')),'RF':pipe(RandomForestClassifier(n_estimators=200,min_samples_leaf=3,n_jobs=4,random_state=42,class_weight='balanced'))}
def mas_run(final=False):
    results=[]; candidates={}
    for mode in ['acoustic','ssl','hybrid']:
        a,b,df,x=stress_data('mas',mode); y=(a.target=='stress').to_numpy(int); g=a.source_video.to_numpy(); models=stress_models(); res=pd.read_csv(A/f'mas_{mode}.csv') if final else evaluate(x[:len(a)],y,g,models,'mas_'+mode); results.append(res.assign(mode=mode)); candidates[mode]=models
    allr=pd.concat(results); save(allr,'mas_all_cv');
    if final:
        mode,n=allr.groupby(['mode','model']).macro_f1.mean().idxmax(); a,b,df,x=stress_data('mas',mode); y=(a.target=='stress').to_numpy(int); g=a.source_video.to_numpy(); model=candidates[mode][n]; oof=np.zeros(len(a)); p=Progress(6,'MAS threshold')
        for k,(tr,va) in enumerate(StratifiedGroupKFold(5,shuffle=True,random_state=42).split(x[:len(a)],y,g)):
            oof[va]=clone(model).fit(x[tr],y[tr]).predict_proba(x[va])[:,1]; p.update(k+1)
        t=max(np.arange(.2,.81,.05),key=lambda t:f1_score(y,oof>=t,average='macro')); model.fit(x[:len(a)],y); prob=model.predict_proba(x[len(a):])[:,1]; yy=(b.target=='stress').astype(int); pred=prob>=t; save(pd.DataFrame([dict(mode=mode,model=n,threshold=t,macro_f1=f1_score(yy,pred,average='macro'),accuracy=accuracy_score(yy,pred),recall=recall_score(yy,pred),specificity=recall_score(yy,pred,pos_label=0),auc=roc_auc_score(yy,prob))]),'mas_final'); joblib.dump(dict(model=model,mode=mode,threshold=t),M/'mas.joblib'); p.update(6)
def temporal(df,x):
    # Causal previous contiguous window, never crossing recording or split.
    keys=['participant','session','audio_file','start_sec']; lookup={tuple(r):i for i,r in enumerate(df[keys].itertuples(index=False,name=None))}; assert len(lookup)==len(df); prev=[]; p=Progress(len(df),'Temporal context')
    for i,r in enumerate(df[keys].itertuples(index=False,name=None)):
        j=lookup.get((*r[:-1],r[-1]-5),i); prev.append(x[j]);
        if (i+1)%100==0 or i+1==len(df): p.update(i+1)
    return np.column_stack([x,np.asarray(prev)])
def reg_run(final=False):
    results=[]; models={'Ridge10':pipe(Ridge(alpha=10)),'Ridge1000':pipe(Ridge(alpha=1000)),'Mean':DummyRegressor()}
    for mode in ['acoustic','ssl','hybrid','temporal']:
        a,b,df,x=stress_data('verbio','hybrid' if mode=='temporal' else mode); x=temporal(df,x) if mode=='temporal' else x; y=a.fused_mean.to_numpy(); g=a.participant.to_numpy(); res=pd.read_csv(A/f'verbio_{mode}.csv') if final else evaluate(x[:len(a)],y,g,models,'verbio_'+mode,True); results.append(res.assign(mode=mode))
    allr=pd.concat(results); save(allr,'verbio_all_cv')
    if final:
        mode,n=allr.groupby(['mode','model']).RMSE.mean().idxmin(); a,b,df,x=stress_data('verbio','hybrid' if mode=='temporal' else mode); x=temporal(df,x) if mode=='temporal' else x; p=Progress(2,'Final regression'); model=models[n].fit(x[:len(a)],a.fused_mean); p.update(1); pred=np.clip(model.predict(x[len(a):]),0,1); save(pd.DataFrame([dict(mode=mode,model=n,**regmetrics(b.fused_mean,pred)),dict(mode='baseline',model='train_mean',**regmetrics(b.fused_mean,np.full(len(b),a.fused_mean.mean())))]),'verbio_final'); joblib.dump(dict(model=model,mode=mode),M/'verbio.joblib'); p.update(2)
