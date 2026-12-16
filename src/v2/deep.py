from advanced import *
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import log_loss
from sklearn.ensemble import VotingClassifier
B=OUT/'deep'; N=MODELS/'deep'; B.mkdir(exist_ok=True); N.mkdir(exist_ok=True)
torch.set_num_threads(4)

def emit(rows,name):
    d=pd.DataFrame(rows); d.to_csv(B/f'{name}.csv',index=False); print(d.to_string(index=False),flush=True)

def clean(x): return np.where(np.isfinite(x),x,np.nan).astype('float32')

def data(task):
    if task=='emotion':
        x,m=emo(); return clean(x),np.array([LABELS.index(v) for v in m.emotion]),m.group.to_numpy(),len(m),m
    a,b,m,x=stress_data(task,'hybrid'); y=(m.target=='stress').to_numpy(int) if task=='mas' else m.fused_mean.to_numpy(float); g=m.source_video.to_numpy() if task=='mas' else m.participant.to_numpy(); return clean(x),y,g,len(a),m

class Net(nn.Module):
    def __init__(self,d,k,kind):
        super().__init__(); self.kind=kind
        self.inp=nn.Sequential(nn.Linear(d,128),nn.LayerNorm(128),nn.GELU(),nn.Dropout(.25)); self.block=nn.Sequential(nn.Linear(128,128),nn.GELU(),nn.Dropout(.25),nn.Linear(128,128)); self.out=nn.Linear(128,k)
        if kind in ('lstm','gru'): self.rnn=(nn.LSTM if kind=='lstm' else nn.GRU)(128,64,batch_first=True); self.out=nn.Linear(64,k)
    def forward(self,x):
        h=self.inp(x)
        if self.kind in ('lstm','gru'): h=self.rnn(h)[0][:,-1]
        elif self.kind=='residual': h=h+self.block(h)
        else: h=self.block(h)
        return self.out(h)

def transform(x,tr):
    z=x[tr].reshape(-1,x.shape[-1]); med=np.nanmedian(z,axis=0); med=np.nan_to_num(med); z=np.where(np.isfinite(z),z,med); mean=z.mean(0); sd=z.std(0); sd[sd<1e-6]=1
    return np.clip((np.where(np.isfinite(x),x,med)-mean)/sd,-10,10).astype('float32'),(med,mean,sd)

def fit(x,y,tr,va,task,kind,tag,augment=False,epochs=25):
    torch.manual_seed(42); reg=task=='verbio'; k=1 if reg else (6 if task=='emotion' else 2); z,stats=transform(x,tr); net=Net(x.shape[-1],k,kind); opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01); loss=nn.MSELoss() if reg else nn.CrossEntropyLoss(); yt=torch.tensor(y[tr],dtype=torch.float32 if reg else torch.long); dl=DataLoader(TensorDataset(torch.from_numpy(z[tr]),yt),batch_size=128,shuffle=True); p=Progress(epochs,tag); ck=N/f'{tag}.pt'
    # Fixed epochs: validation is not used for early stopping.
    for e in range(epochs):
        net.train(); total=0
        for xb,yb in dl:
            if augment: xb=xb+torch.randn_like(xb)*.05
            opt.zero_grad(); out=net(xb); l=loss(out.squeeze(-1) if reg else out,yb); l.backward(); opt.step(); total+=l.item()*len(xb)
        net.eval()
        with torch.no_grad(): o=net(torch.from_numpy(z[va])); pred=o.squeeze(-1).clamp(0,1).numpy() if reg else o.softmax(1).numpy()
        metric=regmetrics(y[va],pred) if reg else {'macro_f1':f1_score(y[va],pred.argmax(1),average='macro')}; p.update(e+1,f'loss={total/len(tr):.5f} validation={metric}')
        torch.save(dict(state=net.state_dict(),stats=stats,kind=kind,epoch=e+1,task=task),ck)
    return pred

def sequences(x,m,length=3):
    keys=['participant','session','audio_file','start_sec']; lookup={tuple(r):i for i,r in enumerate(m[keys].itertuples(index=False,name=None))}; assert len(lookup)==len(m); idx=[]; p=Progress(len(m),'Causal sequences')
    for i,r in enumerate(m[keys].itertuples(index=False,name=None)):
        row=[i]; j=i
        for lag in range(1,length):
            j=lookup.get((*r[:-1],r[-1]-5*lag),j); row.append(j)
        idx.append(row[::-1]);
        if (i+1)%500==0 or i+1==len(m): p.update(i+1)
    return x[np.array(idx)]

def run(task,kind,tag,augment=False,seq=3,domain=False):
    x,y,g,n,m=data(task)
    if kind in ('lstm','gru'): x=sequences(x,m,seq)
    splits=list(GroupKFold(5).split(x[:n],y[:n],g[:n]) if task=='verbio' else StratifiedGroupKFold(5,shuffle=True,random_state=42).split(x[:n],y[:n],g[:n]))
    if domain: splits=[(np.flatnonzero(m.dataset.to_numpy()!=d),np.flatnonzero(m.dataset.to_numpy()==d)) for d in m.dataset.unique()]
    rows=[]; oof=np.zeros((n,1 if task=='verbio' else (6 if task=='emotion' else 2)),dtype=np.float32); p=Progress(len(splits),tag+' folds')
    for i,(tr,va) in enumerate(splits):
        assert not set(g[tr])&set(g[va]); pred=fit(x,y,tr,va,task,kind,f'{tag}_fold{i+1}',augment); oof[va]=pred.reshape(len(va),-1); r=regmetrics(y[va],pred) if task=='verbio' else dict(macro_f1=f1_score(y[va],pred.argmax(1),average='macro'),accuracy=accuracy_score(y[va],pred.argmax(1))); rows.append(dict(fold=i+1,**r)); emit(rows,tag); p.update(i+1)
    np.save(B/f'{tag}_oof.npy',oof)

def ensemble(task,tags,tag):
    x,y,g,n,m=data(task); p=np.mean([np.load(B/f'{t}_oof.npy') for t in tags],axis=0); emit([dict(macro_f1=f1_score(y[:n],p.argmax(1),average='macro'),accuracy=accuracy_score(y[:n],p.argmax(1)))],tag); np.save(B/f'{tag}_oof.npy',p)

def audit():
    rows=[]; p=Progress(3,'Audit')
    for task in ['emotion','mas','verbio']:
        x,y,g,n,m=data(task); assert np.isfinite(y).all(); assert pd.notna(g).all(); assert not set(g[:n])&set(g[n:]); rows.append(dict(task=task,rows=len(x),train=n,features=x.shape[-1],missing=int(np.isnan(x).sum()))); p.update(len(rows),task)
    emit(rows,'audit')

def calibration():
    x,y,g,n,m=data('mas'); p=np.load(B/'mas_neural_oof.npy')[:,1]; rows=[]; prog=Progress(25,'Threshold sweep')
    for i,t in enumerate(np.linspace(.2,.8,25)):
        z=p>=t; rows.append(dict(threshold=t,macro_f1=f1_score(y[:n],z,average='macro'),recall=recall_score(y[:n],z),specificity=recall_score(y[:n],z,pos_label=0))); prog.update(i+1)
    emit(rows,'mas_threshold_exploratory')

def multi():
    # Shared SSL representation, task-specific heads; group-held-out fold 1 for each task.
    sets=[]; p=Progress(3,'Multitask preparation')
    for task in ['emotion','mas','verbio']:
        x,y,g,n,m=data(task); x=x[:n,:1536]; y=y[:n]; g=g[:n]; tr,va=next((GroupKFold(5) if task=='verbio' else StratifiedGroupKFold(5,shuffle=True,random_state=42)).split(x,y,g)); z,stats=transform(x,tr); sets.append((task,z,y,tr,va)); p.update(len(sets))
    return sets

def multitask():
    sets=multi(); torch.manual_seed(42); trunk=nn.Sequential(nn.Linear(1536,128),nn.LayerNorm(128),nn.GELU(),nn.Dropout(.25)); heads=nn.ModuleList([nn.Linear(128,6),nn.Linear(128,2),nn.Linear(128,1)]); opt=torch.optim.AdamW(list(trunk.parameters())+list(heads.parameters()),lr=.001); p=Progress(25,'Multitask epochs'); rows=[]
    for e in range(25):
        trunk.train(); heads.train(); losses=[]
        for i,(task,z,y,tr,va) in enumerate(sets):
            dl=DataLoader(TensorDataset(torch.tensor(z[tr]),torch.tensor(y[tr],dtype=torch.float32 if i==2 else torch.long)),batch_size=128,shuffle=True); total=0
            for xb,yb in dl:
                opt.zero_grad(); o=heads[i](trunk(xb)); loss=nn.functional.mse_loss(o.squeeze(-1),yb) if i==2 else nn.functional.cross_entropy(o,yb); loss.backward(); opt.step(); total+=loss.item()*len(xb)
            losses.append(total/len(tr))
        p.update(e+1,str(losses)); torch.save(dict(trunk=trunk.state_dict(),heads=heads.state_dict(),epoch=e+1),N/'multitask.pt')
    trunk.eval(); heads.eval()
    with torch.no_grad():
        for i,(task,z,y,tr,va) in enumerate(sets):
            o=heads[i](trunk(torch.tensor(z[va]))); r=regmetrics(y[va],o.squeeze(-1).clamp(0,1).numpy()) if i==2 else dict(macro_f1=f1_score(y[va],o.argmax(1).numpy(),average='macro')); rows.append(dict(task=task,**r))
    emit(rows,'multitask_exploratory')
