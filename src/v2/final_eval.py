from deep import *
import json, shutil, time
from sklearn.metrics import classification_report, confusion_matrix
F=OUT/'final'; W=MODELS/'final'; F.mkdir(exist_ok=True); W.mkdir(exist_ok=True)
def report(rows,name):
    df=pd.DataFrame(rows); df.to_csv(F/f'{name}.csv',index=False); print(df.to_string(index=False),flush=True)
def loadtask(task):
    x,y,g,n,m=data(task)
    assert np.isfinite(x).all() and np.isfinite(y).all() and pd.notna(g).all()
    assert not set(g[:n])&set(g[n:])
    if task=='verbio': x=sequences(x,m,5)
    return x,y,g,n,m

def audit_final():
    rows=[]; p=Progress(3,'Protocol audit')
    for task in ['emotion','mas','verbio']:
        x,y,g,n,m=loadtask(task); rows.append(dict(task=task,train=n,test=len(y)-n,groups_train=len(set(g[:n])),groups_test=len(set(g[n:])),overlap=0,protocol='development CV' if task=='emotion' else 'reused holdout')); p.update(len(rows))
    report(rows,'protocol'); print('Group audit only; not proof of speaker identity or raw audio deduplication.')

def specs(task): return {'emotion':[('mlp',False),('residual',False),('mlp',True)],'mas':[('mlp',False),('residual',False)],'verbio':[('gru',False)]}[task]
def train(task):
    x,y,g,n,m=loadtask(task); tr=np.arange(n); p=Progress(len(specs(task)),task+' full training')
    for i,(kind,aug) in enumerate(specs(task)):
        # Existing fit reports metrics on its second index; use training subset only, never test.
        tag=f'final_{task}_{i}'; fit(x,y,tr,tr[:min(n,256)],task,kind,tag,aug,epochs=25); shutil.copy2(N/f'{tag}.pt',W/f'{task}_{i}.pt'); p.update(i+1)

def predict(task,x):
    outputs=[]
    for i,(kind,aug) in enumerate(specs(task)):
        ck=torch.load(W/f'{task}_{i}.pt',map_location='cpu',weights_only=False); med,mean,sd=ck['stats']; z=np.clip((np.where(np.isfinite(x),x,med)-mean)/sd,-10,10).astype('float32'); net=Net(x.shape[-1],1 if task=='verbio' else 6 if task=='emotion' else 2,kind); net.load_state_dict(ck['state']); net.eval(); chunks=[]
        with torch.inference_mode():
            for j in range(0,len(z),256):
                o=net(torch.from_numpy(z[j:j+256])); chunks.append(o.squeeze(-1).clamp(0,1).numpy() if task=='verbio' else o.softmax(1).numpy())
        outputs.append(np.concatenate(chunks))
    return np.mean(outputs,axis=0)
def cls(task,y,p,g,name,threshold=None):
    pred=p.argmax(1) if threshold is None else (p[:,1]>=threshold).astype(int); labels=list(range(p.shape[1])); r=dict(macro_f1=f1_score(y,pred,labels=labels,average='macro',zero_division=0),accuracy=accuracy_score(y,pred))
    if task=='mas': r.update(recall=recall_score(y,pred),specificity=recall_score(y,pred,pos_label=0),auc=roc_auc_score(y,p[:,1]),threshold=threshold)
    report([r],name); pd.DataFrame(confusion_matrix(y,pred,labels=labels)).to_csv(F/f'{name}_confusion.csv',index=False); pd.DataFrame(classification_report(y,pred,labels=labels,output_dict=True,zero_division=0)).T.to_csv(F/f'{name}_classes.csv'); df=pd.DataFrame(dict(y=y,pred=pred,group=g));
    for j in labels: df[f'p{j}']=p[:,j]
    df.to_csv(F/f'{name}_predictions.csv',index=False)
def emotion_eval():
    x,y,g,n,m=loadtask('emotion'); p=np.load(B/'emotion_ensemble_oof.npy'); assert p.shape==(n,6); cls('emotion',y,p,g,'emotion_oof'); print('Development OOF; model selection already used these folds.')
def external():
    path=D/'TESS/WavLM_base_plus'; x=np.load(path/'embeddings.npy'); m=pd.read_csv(path/'metadata.csv'); m['dataset']='TESS'; assert len(x)==len(m); cols=pd.read_csv(OUT/'emotion_acoustic.csv',nrows=0).columns.tolist(); a=acoustic(m)[cols]; x=np.column_stack([x,a]); y=np.array([LABELS.index(v) for v in m.emotion.str.lower()]); g=m.actor_id.to_numpy() if 'actor_id' in m else np.repeat('unknown',len(m)); cls('emotion',y,predict('emotion',x),g,'tess_reused')
def mas_eval():
    x,y,g,n,m=loadtask('mas'); o=np.load(B/'mas_ensemble_oof.npy'); assert o.shape==(n,2); t=max(np.linspace(.2,.8,25),key=lambda t:f1_score(y[:n],o[:,1]>=t,average='macro')); (W/'mas_threshold.json').write_text(json.dumps({'threshold':float(t)})); cls('mas',y[n:],predict('mas',x[n:]),g[n:],'mas_reused',t)
def verbio_eval():
    x,y,g,n,m=loadtask('verbio'); p=predict('verbio',x[n:]); base=np.full(len(p),y[:n].mean()); report([dict(model='GRU5',**regmetrics(y[n:],p)),dict(model='train_mean',**regmetrics(y[n:],base))],'verbio_reused'); pd.DataFrame(dict(y=y[n:],pred=p,baseline=base,group=g[n:])).to_csv(F/'verbio_reused_predictions.csv',index=False)
def statistics():
    rng=np.random.default_rng(42); rows=[]; names=['emotion_oof','mas_reused','verbio_reused']; prog=Progress(3000,'Group bootstrap')
    for k,name in enumerate(names):
        d=pd.read_csv(F/f'{name}_predictions.csv'); groups=list(d.groupby('group').indices.values()); vals=[]
        for i in range(1000):
            ix=np.concatenate([groups[j] for j in rng.integers(len(groups),size=len(groups))]); a=d.iloc[ix]; vals.append(mean_absolute_error(a.y,a.pred) if name.startswith('verbio') else f1_score(a.y,a.pred,labels=list(range(6 if name.startswith('emotion') else 2)),average='macro',zero_division=0));
            if (i+1)%100==0: prog.update(k*1000+i+1)
        rows.append(dict(task=name,metric='MAE' if name.startswith('verbio') else 'macro_f1',lower=np.quantile(vals,.025),upper=np.quantile(vals,.975),groups=len(groups),note='conditional exploratory group bootstrap'))
    report(rows,'bootstrap')
def benchmark():
    rows=[]; p=Progress(3,'Benchmark')
    for task in ['emotion','mas','verbio']:
        x,*_=loadtask(task); times=[]
        for i in range(5):
            start=time.perf_counter(); predict(task,x[i:i+1]); times.append((time.perf_counter()-start)*1000)
        rows.append(dict(task=task,median_ms=np.median(times),note='includes checkpoint loading; excludes audio and embeddings')); p.update(len(rows))
    report(rows,'benchmark')
def compare():
    rows=[]
    for name in ['emotion_oof','tess_reused','mas_reused','verbio_reused']:
        for r in pd.read_csv(F/f'{name}.csv').to_dict('records'): rows.append(dict(task=name,version='V2 final',**r))
    for task,v in [('emotion_oof',.689356),('tess_reused',.386045),('mas_reused',.638406)]: rows.append(dict(task=task,version='V1 historical',macro_f1=v))
    rows.append(dict(task='verbio_reused',version='V1 historical',model='RF',MAE=.119801,RMSE=.144474,R2=-.146809)); report(rows,'comparison')
def figures():
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    d=pd.read_csv(F/'comparison.csv'); p=Progress(4,'Figures')
    for i,(task,metric) in enumerate([('emotion_oof','macro_f1'),('tess_reused','macro_f1'),('mas_reused','macro_f1'),('verbio_reused','MAE')]):
        a=d[d.task==task].dropna(subset=[metric]); a=a[a.model!='train_mean'] if 'model' in a else a; fig,ax=plt.subplots(); ax.bar(a.version,a[metric]); ax.set_ylabel(metric); ax.set_title(task+' (descriptive)'); fig.tight_layout(); fig.savefig(F/f'{task}.png',dpi=300); plt.close(fig); p.update(i+1)
def export():
    meta=dict(labels=LABELS,emotion_features=1568,stress_features=1599,verbio_sequence=5,window_seconds=5,notes='PyTorch checkpoints; GUI preprocessing must match training; not standalone ONNX'); (W/'manifest.json').write_text(json.dumps(meta,indent=2)); print('100% Export manifest saved')
def summary():
    files=['protocol','emotion_oof','tess_reused','mas_reused','verbio_reused','bootstrap','benchmark','comparison']; p=Progress(len(files),'Summary'); lines=['# Final exploratory evaluation','Previously used holdouts; emotion OOF is development evidence, not independent test. Historical comparisons are descriptive.']
    for i,f in enumerate(files): lines.extend(['\n## '+f,pd.read_csv(F/f'{f}.csv').to_string(index=False)]); p.update(i+1)
    (F/'summary.md').write_text('\n'.join(lines),encoding='utf-8')
