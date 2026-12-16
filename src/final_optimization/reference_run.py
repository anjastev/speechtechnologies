"""Development selection, freeze, then one reused-holdout evaluation.
Run from project root: python -u src/conference_validation/run.py all
"""
import os, sys, argparse, json, hashlib, itertools, time
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from threadpoolctl import threadpool_limits
from sklearn.model_selection import StratifiedGroupKFold, GroupKFold
from sklearn.metrics import (f1_score,accuracy_score,recall_score,roc_auc_score,
    mean_absolute_error,mean_squared_error,r2_score,classification_report,confusion_matrix)
from dataio import (ROOT,LABELS,Data,Progress,require,load_emotion,load_stress,load_tess,
    atomic_csv,atomic_json,atomic_np,npy,sha_file,sequences)
from models import candidates,fit,predict

TASKS=("emotion","mas","verbio")
BASE={
    "emotion_oof":{"macro_f1":.7095465408471732,"accuracy":.7073429042127559},
    "tess_reused":{"macro_f1":.27538442710796274,"accuracy":.33666666666666667},
    "mas_reused":{"macro_f1":.6253687315634218,"accuracy":.6299212598425197,"recall":.7580645161290323,"specificity":.5076923076923077,"auc":.6405707196029777},
    "verbio_reused":{"MAE":.08799369045636511,"RMSE":.1114839621226905,"R2":.3171316895701751},
}
# Aspirational planning values, not measured results or CIIT acceptance criteria.
GOALS={
    "emotion_oof":{"macro_f1":(.75,.80),"accuracy":(.76,.80)},
    "tess_reused":{"macro_f1":(.45,.55),"accuracy":(.50,.60)},
    "mas_reused":{"macro_f1":(.75,.80),"accuracy":(.75,.80),"recall":(.80,.85),"specificity":(.70,.80),"auc":(.75,.85)},
    "verbio_reused":{"MAE":(.08,.07),"RMSE":(.10,.09),"R2":(.40,.55)},
}

def paths(root,profile):
    out=root/"reports/conference_validation"/profile
    models=root/"models/conference_validation"/profile
    out.mkdir(parents=True,exist_ok=True);models.mkdir(parents=True,exist_ok=True)
    return out,models

def load_train(root,task):
    return load_emotion(root) if task=="emotion" else load_stress(root,task)[0]

def valid_prediction(p,n,task):
    shape=(n,) if task=="verbio" else (n,6 if task=="emotion" else 2)
    require(p.shape==shape and np.isfinite(p).all(),f"Bad prediction shape {p.shape}; expected {shape}")
    require(np.all(p>=0) and np.all(p<=1.000001),"Prediction outside score range")
    if task!="verbio":require(np.allclose(p.sum(1),1,atol=1e-4),"Class scores not normalized")

def predict_labels(p,task,t=.5):
    return p.argmax(1) if task=="emotion" else (p[:,1]>=t).astype(int)

def metrics(y,p,task,t=.5):
    if task=="verbio":return {"MAE":float(mean_absolute_error(y,p)),"RMSE":float(mean_squared_error(y,p)**.5),"R2":float(r2_score(y,p))}
    k=6 if task=="emotion" else 2; labels=list(range(k)); z=predict_labels(p,task,t)
    r={"macro_f1":float(f1_score(y,z,labels=labels,average="macro",zero_division=0)),"accuracy":float(accuracy_score(y,z))}
    if task=="mas":
        r.update(recall=float(recall_score(y,z,zero_division=0)),specificity=float(recall_score(y,z,pos_label=0,zero_division=0)),auc=float(roc_auc_score(y,p[:,1])) if len(np.unique(y))==2 else float("nan"))
    return r

def threshold(y,p):
    # Train OOF only. Deterministic tie-breaking favors balanced recall/specificity,
    # then proximity to 0.5; no evaluation labels used.
    vals=[]
    for t in np.linspace(.20,.80,61):
        z=p[:,1]>=t;r=recall_score(y,z,zero_division=0);s=recall_score(y,z,pos_label=0,zero_division=0)
        vals.append((f1_score(y,z,labels=[0,1],average="macro",zero_division=0),min(r,s),-abs(t-.5),float(t)))
    return max(vals)[-1]

def cv_splits(data,folds=5):
    if data.task=="verbio": split=GroupKFold(n_splits=folds).split(data.x,data.y,data.groups)
    else: split=StratifiedGroupKFold(n_splits=folds,shuffle=True,random_state=42).split(data.x,data.y,data.groups)
    result=list(split);seen=np.zeros(len(data.y),int)
    for tr,va in result:
        require(not set(data.groups[tr])&set(data.groups[va]),"CV group leakage")
        seen[va]+=1
        if data.task!="verbio": require(len(np.unique(data.y[tr]))==(6 if data.task=="emotion" else 2),"Missing train class")
    require(np.all(seen==1),"OOF coverage must be exactly once")
    return result

def domain_splits(data):
    ds=data.meta.dataset.to_numpy()
    return [(np.flatnonzero(ds!=d),np.flatnonzero(ds==d)) for d in sorted(set(ds))]

def code_signature():
    h=hashlib.sha256()
    for name in ("run.py","dataio.py","models.py"):h.update((Path(__file__).parent/name).read_bytes())
    return h.hexdigest()

def cache_key(data,specs,folds):
    text=json.dumps({"data":data.signature(),"specs":specs,"folds":folds,"code":code_signature(),"sklearn":__import__("sklearn").__version__},sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()[:20]

def score_candidate(data,p,loco=None):
    t=threshold(data.y,p) if data.task=="mas" else .5
    m=metrics(data.y,p,data.task,t)
    if data.task=="emotion":
        domain=float(np.mean([metrics(data.y[va],loco[va],"emotion")["macro_f1"] for _,va in domain_splits(data)]))
        m["loco_mean_macro_f1"]=domain; score=.70*m["macro_f1"]+.30*domain
    elif data.task=="mas":score=m["macro_f1"]
    else:score=-m["RMSE"]
    return score,t,m

def atom_joblib(path,bundle):
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(".tmp");joblib.dump(bundle,tmp,compress=2);tmp.replace(path)

def train_task(data,root,profile,threads,custom_specs=None,folds=5):
    task=data.task;out,modelroot=paths(root,profile)
    specs=custom_specs if custom_specs is not None else candidates(task,profile)
    key=cache_key(data,specs,folds);folder=out/task/key;folder.mkdir(parents=True,exist_ok=True)
    modeldir=modelroot/task/key;modeldir.mkdir(parents=True,exist_ok=True)
    splits=cv_splits(data,folds);dsplits=domain_splits(data) if task=="emotion" else []
    plans=[("group",splits)]+([("loco",dsplits)] if dsplits else [])
    progress=Progress(len(specs)*(len(splits)+len(dsplits)),task+" model selection (group folds + LOCO)")
    done=0; predictions={}; domainpred={}; rows=[]
    for spec in specs:
        name=spec["name"]
        for splitname,splitpairs in plans:
            allp=np.empty((len(data.y),) if task=="verbio" else (len(data.y),6 if task=="emotion" else 2),dtype=float)
            for i,(tr,va) in enumerate(splitpairs):
                require(not set(data.groups[tr])&set(data.groups[va]),"Group overlap")
                fp=folder/f"{name}_{splitname}_fold{i+1}.npy"
                progress.show(done,f"{name} {splitname} fold {i+1}/{len(splitpairs)}")
                if fp.exists():p=npy(fp);valid_prediction(p,len(va),task); print("  Reusing completed fold",flush=True)
                else:
                    bundle=fit(data.subset(tr),spec,threads,f"{task}/{name}/{splitname} {i+1}")
                    p=np.asarray(predict(bundle,data.subset(va),threads));valid_prediction(p,len(va),task);atomic_np(fp,p)
                    del bundle
                allp[va]=p
                foldmetric=metrics(data.y[va],p,task)
                rows.append({"candidate":name,"split":splitname,"fold":i+1,**foldmetric})
                atomic_csv(folder/"fold_metrics.csv",pd.DataFrame(rows))
                done+=1;progress.show(done,str(foldmetric))
            valid_prediction(allp,len(data.y),task)
            if splitname=="group":predictions[name]=allp
            else:domainpred[name]=allp
    # Evaluate predefined candidate singles and equal-weight two-member ensembles
    # on development OOF only. No reused holdout or TESS available to selection.
    names=list(predictions)
    combos=[(n,) for n in names]+list(itertools.combinations(names,2))+([tuple(names)] if len(names)>2 else [])
    ranking=[];best=None
    for combo in combos:
        p=np.mean([predictions[n] for n in combo],axis=0);loco=np.mean([domainpred[n] for n in combo],axis=0) if task=="emotion" else None
        score,t,m=score_candidate(data,p,loco)
        row=dict(candidate="+".join(combo),selection_score=float(score),threshold=float(t),**m)
        ranking.append(row)
        if best is None or score>best[0]:best=(score,combo,t,p,m)
    rank=pd.DataFrame(ranking).sort_values("selection_score",ascending=False);atomic_csv(folder/"selection_ranking.csv",rank)
    print(rank.head(10).to_string(index=False),flush=True)
    _,combo,t,p,m=best
    atomic_np(folder/"selected_oof.npy",p);write_result(folder,"selected_oof",data,p,t,bootstrap=False)
    chosen=[s for s in specs if s["name"] in combo]
    hashes={};fin=Progress(len(chosen),task+" full train (selection frozen by OOF)")
    for i,spec in enumerate(chosen):
        dest=modeldir/f"{spec['name']}.joblib"
        if not dest.is_file():
            bundle=fit(data,spec,threads,f"{task}/{spec['name']}/FULL")
            atom_joblib(dest,bundle)
        hashes[spec["name"]]=sha_file(dest);fin.show(i+1,spec["name"])
    selection={"task":task,"key":key,"profile":profile,"train_signature":data.signature(),"code_signature":code_signature(),"folds":folds,
               "selected":chosen,"threshold":float(t),"development_metrics":m,"model_sha256":hashes,
               "protocol":"selected on grouped development OOF; selection scores optimistic","acoustic_columns":data.acoustic_cols}
    atomic_json(out/f"{task}_selection.json",selection)
    print("Selected:",combo,"\nFrozen selection saved.",flush=True)
    return selection

def write_result(folder,name,data,p,t,bootstrap=True):
    valid_prediction(p,len(data.y),data.task);m=metrics(data.y,p,data.task,t)
    atomic_csv(folder/f"{name}_metrics.csv",pd.DataFrame([m]))
    if data.task=="verbio":
        df=pd.DataFrame({"y":data.y,"pred":p,"group":data.groups})
    else:
        k=6 if data.task=="emotion" else 2; labels=list(range(k));names=LABELS if k==6 else ["no_stress","stress"];z=predict_labels(p,data.task,t)
        df=pd.DataFrame({"y":data.y,"pred":z,"group":data.groups})
        for i in labels:df[f"score_{names[i]}"]=p[:,i]
        cm=pd.DataFrame(confusion_matrix(data.y,z,labels=labels),columns=names);cm.insert(0,"true_label",names)
        atomic_csv(folder/f"{name}_confusion.csv",cm)
        cr=pd.DataFrame(classification_report(data.y,z,labels=labels,target_names=names,output_dict=True,zero_division=0)).T.reset_index().rename(columns={"index":"label"})
        atomic_csv(folder/f"{name}_classes.csv",cr)
    atomic_csv(folder/f"{name}_predictions.csv",df)
    if bootstrap and len(set(data.groups))>=5:
        rng=np.random.default_rng(42);groups=list(df.groupby("group").indices.values());vals=[];prog=Progress(500,name+" conditional group bootstrap")
        metric="MAE" if data.task=="verbio" else "macro_f1"
        for i in range(500):
            ix=np.concatenate([groups[j] for j in rng.integers(len(groups),size=len(groups))])
            if data.task=="verbio":v=mean_absolute_error(data.y[ix],p[ix])
            else:v=f1_score(data.y[ix],predict_labels(p[ix],data.task,t),labels=list(range(6 if data.task=="emotion" else 2)),average="macro",zero_division=0)
            vals.append(v)
            if (i+1)%100==0:prog.show(i+1)
        atomic_csv(folder/f"{name}_bootstrap.csv",pd.DataFrame([{"metric":metric,"lo":np.quantile(vals,.025),"hi":np.quantile(vals,.975),"groups":len(groups),"n_boot":500,"note":"conditional; no model training/selection variability"}]))
    print(name,m,flush=True)
    return m

def audit(root,profile):
    out,_=paths(root,profile);rows=[];progress=Progress(3,"V2 input audit")
    for i,task in enumerate(TASKS):
        if task=="emotion":a=load_emotion(root);b=None
        else:a,b=load_stress(root,task)
        cv_splits(a)
        if task=="verbio":sequences(a,15);sequences(b,15)
        rows.append({"task":task,"train":len(a.y),"features":a.x.shape[1],"train_groups":len(set(a.groups)),
            "test":len(b.y) if b else 0,"test_groups":len(set(b.groups)) if b else 0,"finite":True,"train_group_overlap":0,
            "protocol":"grouped development" if b is None else "previously used holdout, not pristine"})
        progress.show(i+1,task)
    # Validate external cache metadata without scoring or selection.
    ext=root/"data/processed/TESS/WavLM_base_plus"
    x=npy(ext/"embeddings.npy");m=pd.read_csv(ext/"metadata.csv")
    require(x.shape==(len(m),1536),"TESS embeddings invalid")
    print(f"TESS: {len(m)} rows; labels will be evaluated only after all freezes.",flush=True)
    atomic_csv(out/"audit.csv",pd.DataFrame(rows))
    print("AUDIT PASSED. V2 files were not modified.",flush=True)

def evaluate(root,profile,threads):
    out,modelroot=paths(root,profile); dest=out/"evaluation"
    if (dest/"complete.json").exists():
        print("Evaluation already completed; no retuning. See",dest,flush=True);return
    selections={t:json.loads((out/f"{t}_selection.json").read_text(encoding="utf-8")) for t in TASKS}
    freeze_hash=hashlib.sha256(json.dumps(selections,sort_keys=True).encode()).hexdigest()
    lock=dest/"freeze.json"
    if lock.exists():
        require(json.loads(lock.read_text())["freeze_hash"]==freeze_hash,"Selection changed after evaluation began; do not re-tune on this holdout")
    else:atomic_json(lock,{"freeze_hash":freeze_hash,"protocol":"TESS external corpus already used; MAS/VerBIO reused holdouts. No new independent stress labels."})
    progress=Progress(3,"Frozen model evaluation")
    for i,task in enumerate(TASKS):
        selection=selections[task]
        require(selection["code_signature"]==code_signature(),"Code changed since selection; stop")
        if task=="emotion":train=load_emotion(root); test=None
        else:train,test=load_stress(root,task)
        require(selection["train_signature"]==train.signature(),"Training data changed since selection")
        # Persist selected OOF as the matched evaluated development architecture.
        folder=out/task/selection["key"];p=npy(folder/"selected_oof.npy")
        if task=="emotion":
            write_result(dest,"emotion_oof",train,p,selection["threshold"])
            need=any(s["mode"]!="ssl" for s in selection["selected"])
            test=load_tess(root,train.acoustic_cols,need,out/"tess_feature_cache");name="tess_reused"
        else:name=task+"_reused"
        bundle_predictions=[]
        for spec in selection["selected"]:
            path=modelroot/task/selection["key"]/f"{spec['name']}.joblib"
            require(sha_file(path)==selection["model_sha256"][spec["name"]],"Frozen model hash mismatch")
            bundle=joblib.load(path) # only own generated, hash-checked bundles
            bundle_predictions.append(predict(bundle,test,threads))
        p=np.mean(bundle_predictions,axis=0)
        write_result(dest,name,test,p,selection["threshold"])
        progress.show(i+1,task)
    atomic_json(dest/"complete.json",{"freeze_hash":freeze_hash,"note":"Measured results on reused evaluation sets; not independently confirmed targets."})

def summary(root,profile):
    out,_=paths(root,profile);dest=out/"evaluation";require((dest/"complete.json").exists(),"Run frozen evaluation first")
    rows=[]
    for dataset,goal in GOALS.items():
        measured=pd.read_csv(dest/f"{dataset}_metrics.csv").iloc[0]
        for metric,(target,ideal) in goal.items():
            v=float(measured[metric]);base=BASE[dataset][metric];low=metric in ("MAE","RMSE")
            rows.append({"evaluation":dataset,"metric":metric,"V2_historical":base,"new_measured":v,
                         "change":v-base,"target":target,"ideal_lower_goal":ideal,
                         "target_met":v<=target if low else v>=target,"ideal_met":v<=ideal if low else v>=ideal})
    df=pd.DataFrame(rows);atomic_csv(dest/"goal_comparison.csv",df)
    print(df.to_string(index=False),flush=True)
    notes=["# Conference validation – measured results vs goals",
           "All models chosen without TESS/MAS/VerBIO test scores. TESS was previously evaluated; MAS and VerBIO holdouts were reused.",
           "Emotion OOF is a development score selected on the same folds, not independent test accuracy. V2 historical OOF has a different third member than the deployed model.",
           "Historical comparisons are descriptive; no paired claim unless alignment and matched protocol are verified. No target is an actual result until measured.",
           "",df.to_string(index=False)]
    (dest/"summary.md").write_text("\n".join(notes),encoding="utf-8")
    print("RESULTS SAVED:",dest,flush=True)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=["audit","emotion","mas","verbio","evaluate","summary","all"])
    parser.add_argument("--root",type=Path,default=ROOT)
    parser.add_argument("--profile",choices=["today","full"],default="today")
    parser.add_argument("--threads",type=int,default=min(4,os.cpu_count() or 1))
    args=parser.parse_args();root=args.root.resolve()
    require(args.threads>=1,"Threads must be positive")
    out,_=paths(root,args.profile)
    if args.action in (*TASKS,"all") and (out/"evaluation/freeze.json").exists():
        raise SystemExit("Evaluation already started for this profile; do not tune on its scores. Resume evaluate/summary only.")
    if args.action in ("all","emotion","verbio"):
        try:import torch
        except ImportError:raise SystemExit("PyTorch missing: use the existing Speech V2 virtual environment.")
    with threadpool_limits(limits=args.threads):
        if args.action=="all":
            steps=["audit",*TASKS,"evaluate","summary"];pr=Progress(len(steps),"Total phases (equal step weighting, ETA approximate)")
        else:steps=[args.action];pr=None
        for i,step in enumerate(steps):
            if pr:pr.show(i,step)
            if step=="audit":audit(root,args.profile)
            elif step in TASKS:train_task(load_train(root,step),root,args.profile,args.threads)
            elif step=="evaluate":evaluate(root,args.profile,args.threads)
            else:summary(root,args.profile)
            if pr:pr.show(i+1,step+" finished")
if __name__=="__main__":main()
