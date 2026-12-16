"""CPU-oriented, train-only models. No audio or pretrained model download."""
import numpy as np
from sklearn.preprocessing import StandardScaler,Normalizer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression,Ridge
from sklearn.svm import SVC
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import f1_score,mean_squared_error
from dataio import Progress, sequences, require

def candidates(task,profile):
    # Fixed grids before any holdout evaluation; 'full' adds candidates, not test-tuning.
    if task=="emotion":
        s=[
            dict(name="residual_hybrid",type="torch",mode="hybrid",arch="residual",width=256,epochs=30,drop=.25,noise=.035,balance=False,acweight=1.5,lr=.001),
            dict(name="balanced_ssl",type="torch",mode="ssl",arch="residual",width=256,epochs=30,drop=.3,noise=.06,balance=True,lr=.001),
            dict(name="balanced_hybrid",type="torch",mode="hybrid",arch="residual",width=192,epochs=30,drop=.35,noise=.05,balance=True,acweight=2.,lr=.0008),
            dict(name="rbf_ssl",type="svc",mode="ssl",pca=192,C=4.,balance=True)
        ]
        if profile=="full":s.append(dict(name="rbf_hybrid",type="svc",mode="hybrid",pca=256,C=8.,balance=True,acweight=2.))
    elif task=="mas":
        s=[
            dict(name="acoustic_lr",type="lr",mode="acoustic",C=.1),
            dict(name="acoustic_extratrees",type="et",mode="acoustic",leaf=3),
            dict(name="hybrid_extratrees",type="et",mode="hybrid",leaf=3),
            dict(name="hybrid_rbf",type="svc",mode="hybrid",pca=64,C=2.,acweight=3.),
            dict(name="hybrid_lr",type="lr",mode="hybrid",pca=64,C=.3,acweight=2.),
            dict(name="ssl_rbf",type="svc",mode="ssl",pca=64,C=2.)
        ]
        if profile=="full":s += [dict(name="hybrid_rbf_c8",type="svc",mode="hybrid",pca=96,C=8.,acweight=2.),dict(name="hybrid_et_leaf1",type="et",mode="hybrid",leaf=1)]
    else:
        s=[
            dict(name="gru5_residual",type="torch",mode="hybrid",arch="gru",seq=5,width=128,hidden=80,epochs=30,drop=.25,noise=.025,lr=.001,acweight=1.5),
            dict(name="gru10_context",type="torch",mode="hybrid",arch="gru",seq=10,width=128,hidden=96,epochs=32,drop=.3,noise=.035,lr=.0008,acweight=1.5),
            dict(name="gru15_ssl_huber",type="torch",mode="ssl",arch="gru",seq=15,width=128,hidden=80,epochs=30,drop=.25,noise=.025,loss="huber",lr=.001),
            dict(name="ridge_causal",type="ridge",mode="hybrid",seq=10,pca=128,alpha=100.)
        ]
        if profile=="full":s.append(dict(name="gru10_hybrid_wide",type="torch",mode="hybrid",arch="gru",seq=10,width=192,hidden=128,epochs=40,drop=.35,noise=.05,lr=.0007,acweight=2.))
    return s

def slice_x(data,spec):
    mode=spec["mode"]
    if mode=="ssl":return data.x[:,:1536]
    if mode=="acoustic":
        require(data.x.shape[1]>1536,"Acoustic data unavailable");return data.x[:,1536:]
    require(data.x.shape[1]>1536,"Hybrid data unavailable")
    return data.x

def weights(data,spec):
    if data.task=="emotion" and spec.get("balance"):
        ds=data.meta.dataset.to_numpy()
        # Equal total emphasis on corpus/class with square-root moderation and a cap.
        keys=[(str(d),int(y)) for d,y in zip(ds,data.y)]; from collections import Counter
        counts=Counter(keys); w=np.array([1/np.sqrt(counts[k]) for k in keys])
        return np.clip(w/w.mean(),.4,3.)
    return None

def sklearn_transform(spec,d):
    mode=spec["mode"]; n=spec.get("pca",0)
    def ssl():
        steps=[("scale",StandardScaler())]
        if n:steps.append(("pca",PCA(n_components=min(n,d[0]-1,1536),svd_solver="randomized",random_state=42)))
        return Pipeline(steps)
    if mode=="hybrid":
        return ColumnTransformer([("ssl",ssl(),slice(0,1536)),("ac",StandardScaler(),slice(1536,None))],transformer_weights={"ssl":1.,"ac":spec.get("acweight",1.)})
    return ssl() if mode=="ssl" else StandardScaler()

def fit_sklearn(train,spec,threads):
    x=slice_x(train,spec); y=train.y; typ=spec["type"]
    if typ=="ridge":
        sc=sklearn_transform(spec,x.shape); z=sc.fit_transform(x).astype(np.float32); idx=sequences(train,spec["seq"])
        features=history_features(z,idx); model=Ridge(alpha=spec["alpha"]).fit(features,y)
        return {"type":"ridge","spec":spec,"scaler":sc,"model":model}
    if typ=="et":
        model=ExtraTreesClassifier(n_estimators=400,min_samples_leaf=spec["leaf"],class_weight="balanced",max_features="sqrt",n_jobs=threads,random_state=42)
        model.fit(x,y);return {"type":"sk","spec":spec,"model":model}
    if typ=="svc":
        model=SVC(C=spec["C"],gamma="scale",kernel="rbf",probability=False,decision_function_shape="ovr",class_weight="balanced",cache_size=512)
    else: model=LogisticRegression(C=spec["C"],max_iter=1500,class_weight="balanced",random_state=42)
    model=Pipeline([("features",sklearn_transform(spec,x.shape)),("classifier",model)])
    w=weights(train,spec); model.fit(x,y,**({"classifier__sample_weight":w} if w is not None else {}))
    return {"type":"sk","spec":spec,"model":model}

def history_features(z,idx):
    # Fixed-size causal summary; memory O(rows * dims), not all windows at once.
    total=np.zeros_like(z); sq=np.zeros_like(z)
    for j in range(idx.shape[1]):
        a=z[idx[:,j]];total+=a;sq+=a*a
    avg=total/idx.shape[1]; std=np.sqrt(np.maximum(sq/idx.shape[1]-avg*avg,0))
    return np.column_stack([z,avg,std,z-z[idx[:,0]]])

def predict_sklearn(bundle,data):
    spec=bundle["spec"]; x=slice_x(data,spec)
    if bundle["type"]=="ridge":
        z=bundle["scaler"].transform(x).astype(np.float32);return np.clip(bundle["model"].predict(history_features(z,sequences(data,spec["seq"]))),0,1)
    model=bundle["model"]; k=6 if data.task=="emotion" else 2
    if hasattr(model,"predict_proba"):p=model.predict_proba(x)
    else:
        score=model.decision_function(x)
        # Monotonic sigmoid/softmax score for ranking/ensembling, NOT calibrated probability.
        if score.ndim==1: score=np.column_stack([-score,score])
        score=np.asarray(score,dtype=np.float64);score-=score.max(1,keepdims=True)
        p=np.exp(score);p/=p.sum(1,keepdims=True)
    require(np.array_equal(model.classes_,np.arange(k)),"Class ordering mismatch")
    return p

def torch_net(d,k,spec):
    import torch
    from torch import nn
    class Block(nn.Module):
        def __init__(self,w,drop):
            super().__init__(); self.net=nn.Sequential(nn.LayerNorm(w),nn.Linear(w,w),nn.GELU(),nn.Dropout(drop),nn.Linear(w,w))
        def forward(self,x):return x+self.net(x)
    class Net(nn.Module):
        def __init__(self):
            super().__init__(); w=spec["width"]; drop=spec["drop"]; self.temporal=spec["arch"]=="gru"
            self.proj=nn.Sequential(nn.Linear(d,w),nn.LayerNorm(w),nn.GELU(),nn.Dropout(drop))
            if self.temporal:
                h=spec["hidden"];self.rnn=nn.GRU(w,h,batch_first=True);self.head=nn.Sequential(nn.Linear(h*2+w,h),nn.GELU(),nn.Dropout(drop),nn.Linear(h,1))
            else:self.head=nn.Sequential(Block(w,drop),Block(w,drop),nn.LayerNorm(w),nn.Linear(w,k))
        def forward(self,x):
            p=self.proj(x)
            if self.temporal:
                h,_=self.rnn(p);return self.head(torch.cat([h[:,-1],h.mean(1),p[:,-1]],dim=-1)).squeeze(-1)
            return self.head(p)
    return Net()

def normalized(data,spec,stats):
    x=slice_x(data,spec); mean,sd=stats
    z=np.clip((x-mean)/sd,-8,8).astype(np.float32)
    if spec["mode"]=="hybrid": z[:,1536:]*=spec.get("acweight",1.)
    return z

def fit_torch(train,spec,threads,tag):
    import torch
    from torch import nn
    torch.set_num_threads(threads);torch.manual_seed(42)
    rng=np.random.default_rng(42); reg=train.task=="verbio"; k=1 if reg else 6
    x=slice_x(train,spec); mean=x.mean(0); sd=x.std(0); sd[sd<1e-6]=1
    stats=(mean,sd);z=normalized(train,spec,stats);idx=sequences(train,spec["seq"]) if reg else None
    net=torch_net(z.shape[1],k,spec);opt=torch.optim.AdamW(net.parameters(),lr=spec["lr"],weight_decay=.01)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=spec["epochs"],eta_min=spec["lr"]*.1)
    loss=nn.SmoothL1Loss(beta=.10) if reg and spec.get("loss")=="huber" else nn.MSELoss() if reg else nn.CrossEntropyLoss(label_smoothing=.04)
    w=weights(train,spec);prog=Progress(spec["epochs"],tag);n=len(z)
    for e in range(spec["epochs"]):
        net.train();order=rng.choice(n,n,replace=True,p=w/w.sum()) if w is not None else rng.permutation(n)
        total=0.
        for b in range(0,n,128):
            ii=order[b:b+128];xb=torch.from_numpy(z[idx[ii]] if reg else z[ii]);yb=torch.tensor(train.y[ii],dtype=torch.float32 if reg else torch.long)
            if spec.get("noise"):xb=xb+torch.randn_like(xb)*spec["noise"]
            opt.zero_grad();out=net(xb);out=out.sigmoid() if reg else out; l=loss(out,yb);l.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),5.);opt.step();total+=l.item()*len(ii)
        scheduler.step();prog.show(e+1,f"train loss {total/n:.5f}")
    state={k:v.detach().cpu().numpy() for k,v in net.state_dict().items()}
    return {"type":"torch","spec":spec,"stats":stats,"state":state,"task":train.task,"input_dim":z.shape[1]}

def predict_torch(bundle,data,threads):
    import torch
    torch.set_num_threads(threads);spec=bundle["spec"];reg=data.task=="verbio";z=normalized(data,spec,bundle["stats"])
    idx=sequences(data,spec["seq"]) if reg else None
    net=torch_net(bundle["input_dim"],1 if reg else 6,spec)
    net.load_state_dict({k:torch.from_numpy(v) for k,v in bundle["state"].items()});net.eval();out=[]
    with torch.inference_mode():
        for j in range(0,len(z),256):
            q=net(torch.from_numpy(z[idx[j:j+256]] if reg else z[j:j+256]));q=q.sigmoid() if reg else q.softmax(1);out.append(q.numpy())
    return np.concatenate(out)
def fit(train,spec,threads,tag):
    return fit_torch(train,spec,threads,tag) if spec["type"]=="torch" else fit_sklearn(train,spec,threads)
def predict(bundle,data,threads):
    return predict_torch(bundle,data,threads) if bundle["type"]=="torch" else predict_sklearn(bundle,data)
