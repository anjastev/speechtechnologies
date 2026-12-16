"""Train-only normalization, speaker-nuisance suppression, domain adversarial
emotion heads, and cross-fitted calibration for MAS. All inference transformations
are frozen from training; no target-corpus normalization or test labels."""
import importlib, importlib.util
from collections import Counter
import numpy as np
from scipy.special import expit, logit
from sklearn.decomposition import PCA
from sklearn.utils.extmath import randomized_svd
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.svm import SVC
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from dataio import Progress, require

def emotion_specs():
    return [
        dict(name="speaker_invariant_hybrid",kind="torch",mode="hybrid",row_norm=True,rank=16,strength=.8,width=192,epochs=32,drop=.32,mixup=.18,noise=.04,acweight=2.,lr=.0008,domain_adv=0.),
        dict(name="speaker_invariant_ssl",kind="torch",mode="ssl",row_norm=True,rank=8,strength=.7,width=192,epochs=30,drop=.35,mixup=.25,noise=.05,acweight=1.,lr=.0008,domain_adv=0.),
        dict(name="domain_adversarial_hybrid",kind="torch",mode="hybrid",row_norm=False,rank=8,strength=.5,width=192,epochs=32,drop=.30,mixup=.12,noise=.04,acweight=2.,lr=.0008,domain_adv=.15),
        dict(name="speaker_invariant_rbf",kind="rbf",mode="hybrid",row_norm=True,rank=12,strength=.7,pca=192,C=5.,acweight=2.),
    ]

def mas_specs():
    s=[
        dict(name="group_weighted_acoustic_lr",kind="lr",mode="acoustic",C=.15),
        dict(name="selected_hybrid_lr",kind="lr",mode="hybrid",k=96,C=.3,acweight=2.),
        dict(name="selected_hybrid_rbf",kind="svc",mode="hybrid",k=96,C=2.,acweight=2.5),
        dict(name="selected_hybrid_et",kind="et",mode="hybrid",k=128,leaf=4),
        dict(name="selected_hybrid_hist",kind="hist",mode="hybrid",k=96),
    ]
    # Optional tree boosters, deliberately fixed before evaluating holdout.
    for mod,kind in [("xgboost","xgb"),("lightgbm","lgbm")]:
        try:module=importlib.import_module(mod)
        except Exception as e:print(f"[optional] {mod} unavailable: {type(e).__name__}; skipping fixed candidate",flush=True);continue
        s.append(dict(name=f"selected_hybrid_{kind}",kind=kind,mode="hybrid",k=96,version=str(module.__version__)))
    return s

def group_weights(data,emotion=False):
    g=np.asarray(data.groups,dtype=str)
    gc=Counter(g); w=np.array([1./np.sqrt(gc[i]) for i in g],dtype=float)
    if emotion:
        # Moderate reweighting of both corpus and class, and smaller speakers.
        ds=data.meta.dataset.astype(str).to_numpy()
        keys=list(zip(ds,data.y.astype(int))); cc=Counter(keys)
        w*=np.array([1./np.sqrt(cc[k]) for k in keys])
    else:
        for y in (0,1):
            mask=data.y==y;require(mask.any(),"Missing MAS class");w[mask]/=w[mask].sum()
    return np.clip(w/w.mean(),.25,4.)

def row_transform(ssl,enabled):
    z=np.array(ssl,dtype=np.float32,copy=True)
    if enabled:
        for a,b in ((0,768),(768,1536)):
            block=z[:,a:b];block-=block.mean(1,keepdims=True)
            denom=np.sqrt(np.mean(block**2,axis=1,keepdims=True));block/=np.maximum(denom,1e-6)
    return z

def fit_emo_stats(data,spec):
    x=data.x
    z=row_transform(x[:,:1536],spec["row_norm"])
    mean=z.mean(0);sd=z.std(0);sd[sd<1e-6]=1
    z=np.clip((z-mean)/sd,-8,8)
    # Estimate nuisance directions from class-adjusted actor means on train ONLY.
    # Subtract class centroids before actor averaging to reduce removal of label signal.
    cc=np.stack([z[data.y==k].mean(0) for k in range(6)])
    residual=z-cc[data.y]; groups=np.unique(data.groups)
    centers=np.stack([residual[data.groups==g].mean(0) for g in groups]);centers-=centers.mean(0)
    rank=min(int(spec["rank"]),len(groups)-1,centers.shape[1])
    if rank>0:
        _,_,basis=randomized_svd(centers,n_components=rank,random_state=42)
    else:basis=np.zeros((0,1536),dtype=np.float32)
    out={"ssl_mean":mean,"ssl_sd":sd,"basis":basis.astype(np.float32)}
    if spec["mode"]=="hybrid":
        a=x[:,1536:];require(a.shape[1]==32,"Emotion hybrid requires 32 acoustic columns")
        am=a.mean(0);asd=a.std(0);asd[asd<1e-6]=1
        out.update(ac_mean=am,ac_sd=asd)
    return out

def transform_emo(data,spec,stats):
    z=row_transform(data.x[:,:1536],spec["row_norm"])
    z=np.clip((z-stats["ssl_mean"])/stats["ssl_sd"],-8,8)
    b=stats["basis"]
    if len(b): z=z-spec["strength"]*((z@b.T)@b)
    if spec["mode"]=="hybrid":
        a=np.asarray(data.x[:,1536:],dtype=np.float32); require(a.shape[1]==len(stats["ac_mean"]),"Missing hybrid acoustic columns")
        a=np.clip((a-stats["ac_mean"])/stats["ac_sd"],-8,8)*spec["acweight"]
        z=np.column_stack([z,a])
    return np.ascontiguousarray(z,dtype=np.float32)

def emotion_net(d,spec):
    import torch
    from torch import nn
    class RevGrad(torch.autograd.Function):
        @staticmethod
        def forward(ctx,x,scale):ctx.scale=scale;return x.view_as(x)
        @staticmethod
        def backward(ctx,grad):return -ctx.scale*grad,None
    class Block(nn.Module):
        def __init__(self,w,drop):
            super().__init__();self.net=nn.Sequential(nn.LayerNorm(w),nn.Linear(w,w),nn.GELU(),nn.Dropout(drop),nn.Linear(w,w))
        def forward(self,x):return x+self.net(x)
    class Net(nn.Module):
        def __init__(self):
            super().__init__();w=spec["width"];drop=spec["drop"]
            self.features=nn.Sequential(nn.Linear(d,w),nn.LayerNorm(w),nn.GELU(),nn.Dropout(drop),Block(w,drop),Block(w,drop),nn.LayerNorm(w))
            self.head=nn.Linear(w,6);self.domain=nn.Sequential(nn.Linear(w,w//2),nn.GELU(),nn.Linear(w//2,2))
        def forward(self,x,adv=0.):
            h=self.features(x);return self.head(h),self.domain(RevGrad.apply(h,adv))
    return Net()

def fit_emotion(train,spec,threads,tag):
    require(set(train.y)==set(range(6)),"All six training classes required")
    stats=fit_emo_stats(train,spec);z=transform_emo(train,spec,stats);w=group_weights(train,True)
    if spec["kind"]=="rbf":
        pca=PCA(n_components=min(spec["pca"],len(z)-1,z.shape[1]),svd_solver="randomized",random_state=42)
        q=pca.fit_transform(z); clf=SVC(C=spec["C"],gamma="scale",kernel="rbf",decision_function_shape="ovr",probability=False,cache_size=512)
        clf.fit(q,train.y,sample_weight=w)
        return {"kind":"emotion_rbf","spec":spec,"stats":stats,"pca":pca,"model":clf}
    import torch
    from torch import nn
    torch.set_num_threads(max(1,threads));torch.manual_seed(42);rng=np.random.default_rng(42)
    net=emotion_net(z.shape[1],spec);opt=torch.optim.AdamW(net.parameters(),lr=spec["lr"],weight_decay=.012)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=spec["epochs"],eta_min=spec["lr"]*.1)
    y=torch.tensor(train.y,dtype=torch.long); domains=(train.meta.dataset.astype(str).to_numpy()=="CREMA-D").astype(int)
    dom=torch.tensor(domains,dtype=torch.long);multi=len(np.unique(domains))==2
    ce=nn.CrossEntropyLoss(label_smoothing=.04);domain_loss=nn.CrossEntropyLoss()
    progress=Progress(spec["epochs"],tag)
    for e in range(spec["epochs"]):
        net.train();order=rng.choice(len(z),len(z),replace=True,p=w/w.sum());loss_sum=0.
        adv=spec["domain_adv"]*min(1.,(e+1)/max(1,spec["epochs"]*.35)) if multi else 0.
        for j in range(0,len(z),128):
            ii=order[j:j+128];xb=torch.from_numpy(z[ii]);yb=y[ii];db=dom[ii]
            xb=xb+torch.randn_like(xb)*spec["noise"]
            # Mix only within corpus; prevents ambiguous domain targets.
            perm=np.arange(len(ii))
            for d in (0,1):
                ids=np.flatnonzero(domains[ii]==d);perm[ids]=rng.permutation(ids)
            lam=float(rng.beta(spec["mixup"],spec["mixup"]));lam=max(lam,1-lam)
            mixed=lam*xb+(1-lam)*xb[perm];out,dout=net(mixed,adv)
            loss=lam*ce(out,yb)+(1-lam)*ce(out,yb[perm])
            if adv>0: loss=loss+domain_loss(dout,db) # reversal strength controls encoder gradient; head minimizes domain CE
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),5.);opt.step();loss_sum+=loss.item()*len(ii)
        sched.step();progress.show(e+1,f"train objective={loss_sum/len(z):.5f}; domain reversal={adv:.3f}")
    return {"kind":"emotion_nn","spec":spec,"stats":stats,"input_dim":z.shape[1],"state":{k:v.detach().cpu().numpy() for k,v in net.state_dict().items()}}

def predict_emotion(bundle,data,threads):
    spec=bundle["spec"];z=transform_emo(data,spec,bundle["stats"])
    if bundle["kind"]=="emotion_rbf":
        clf=bundle["model"];require(np.array_equal(clf.classes_,np.arange(6)),"Emotion class order")
        score=clf.decision_function(bundle["pca"].transform(z))
        score-=score.max(1,keepdims=True);s=np.exp(score);return s/s.sum(1,keepdims=True) # scores not calibrated probabilities
    import torch
    torch.set_num_threads(max(1,threads));net=emotion_net(bundle["input_dim"],spec)
    net.load_state_dict({k:torch.from_numpy(v) for k,v in bundle["state"].items()});net.eval();rows=[]
    with torch.inference_mode():
        for i in range(0,len(z),256):
            p,_=net(torch.from_numpy(z[i:i+256]));rows.append(p.softmax(1).numpy())
    return np.concatenate(rows)

def mas_features(spec):
    if spec["mode"]=="acoustic":
        return StandardScaler()
    # Supervised selection only within each train fit; scaling and acoustic
    # weighting are inside fitted pipeline.
    ssl=Pipeline([("scale",StandardScaler()),("select",SelectKBest(f_classif,k=spec["k"]))])
    return ColumnTransformer([("ssl",ssl,slice(0,1536)),("ac",StandardScaler(),slice(1536,None))],
        transformer_weights={"ssl":1.,"ac":spec.get("acweight",1.)})

def mas_x(data,spec):
    return data.x[:,1536:] if spec["mode"]=="acoustic" else data.x

def fit_mas_base(data,spec,threads):
    kind=spec["kind"]
    if kind=="lr":clf=LogisticRegression(C=spec["C"],max_iter=2000,random_state=42)
    elif kind=="svc":clf=SVC(C=spec["C"],kernel="rbf",gamma="scale",probability=False,cache_size=256)
    elif kind=="et":clf=ExtraTreesClassifier(n_estimators=350,max_features="sqrt",min_samples_leaf=spec["leaf"],random_state=42,n_jobs=threads)
    elif kind=="hist":clf=HistGradientBoostingClassifier(max_iter=120,max_leaf_nodes=7,max_depth=3,min_samples_leaf=15,l2_regularization=3.,learning_rate=.05,early_stopping=False,random_state=42)
    elif kind=="xgb":
        from xgboost import XGBClassifier
        clf=XGBClassifier(n_estimators=160,max_depth=2,learning_rate=.04,subsample=.85,colsample_bytree=.65,min_child_weight=5,reg_lambda=5.,reg_alpha=.1,n_jobs=threads,eval_metric="logloss",random_state=42,verbosity=0)
    else:
        from lightgbm import LGBMClassifier
        clf=LGBMClassifier(n_estimators=140,num_leaves=7,max_depth=3,min_child_samples=20,learning_rate=.04,reg_lambda=5.,colsample_bytree=.7,n_jobs=threads,random_state=42,verbosity=-1)
    pipe=Pipeline([("preprocess",mas_features(spec)),("classifier",clf)])
    pipe.fit(mas_x(data,spec),data.y,classifier__sample_weight=group_weights(data))
    return pipe

def raw_mas(model,data,spec):
    x=mas_x(data,spec);require(np.array_equal(model.classes_,[0,1]),"MAS class order")
    if hasattr(model,"decision_function"):
        s=np.asarray(model.decision_function(x),dtype=float)
    else:s=logit(np.clip(model.predict_proba(x)[:,1],1e-5,1-1e-5))
    require(s.shape==(len(x),) and np.isfinite(s).all(),"Invalid MAS raw scores")
    return s

def fit_calibrated_mas(train,spec,threads,tag):
    # Three inner grouped folds: fit base learners, predict held-out groups,
    # calibrate on cross-fitted raw scores. Outer validation is NEVER used here.
    splits=list(StratifiedGroupKFold(n_splits=3,shuffle=True,random_state=42).split(train.x,train.y,train.groups))
    scores=np.empty(len(train.y));seen=np.zeros(len(train.y),int);progress=Progress(4,tag+" / grouped calibration")
    for i,(a,b) in enumerate(splits):
        require(not set(train.groups[a])&set(train.groups[b]),"Inner group overlap")
        require(len(set(train.y[a]))==2,"Inner calibration train missing class")
        base=fit_mas_base(train.subset(a),spec,threads);scores[b]=raw_mas(base,train.subset(b),spec);seen[b]+=1
        progress.show(i+1,f"inner fold {i+1}/3")
    require(np.all(seen==1),"Calibration OOF coverage")
    # Platt-style logistic mapping of train cross-fitted decision scores.
    cal=LogisticRegression(C=1.,max_iter=500,random_state=42).fit(scores.reshape(-1,1),train.y)
    final=fit_mas_base(train,spec,threads);progress.show(4,"full outer-train base fit")
    return {"kind":"mas_calibrated","spec":spec,"model":final,"calibrator":cal}

def predict_mas(bundle,data):
    s=raw_mas(bundle["model"],data,bundle["spec"]);return bundle["calibrator"].predict_proba(s.reshape(-1,1))
