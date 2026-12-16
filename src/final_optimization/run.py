"""Final exploratory optimization. Preserve prior V2 and conference_validation.
Previous OOF artifacts are the locked reference; test values are read only after freeze."""
from pathlib import Path
import argparse, hashlib, itertools, json, os, shutil
import numpy as np
import pandas as pd
import joblib
from threadpoolctl import threadpool_limits
from dataio import (ROOT,Data,Progress,require,load_emotion,load_stress,load_tess,
    atomic_csv,atomic_json,atomic_np,npy,sha_file)
from reference_run import cv_splits,domain_splits,valid_prediction,metrics,write_result,atom_joblib,GOALS
from models import predict as predict_reference
from new_models import emotion_specs,mas_specs,fit_emotion,predict_emotion,fit_calibrated_mas,predict_mas

TASKS=("emotion","mas")
def paths(root):
    out=root/"reports/final_optimization";models=root/"models/final_optimization"
    out.mkdir(parents=True,exist_ok=True);models.mkdir(parents=True,exist_ok=True);return out,models

def signature(names,folder):
    h=hashlib.sha256()
    for name in names:h.update((folder/name).read_bytes())
    return h.hexdigest()
def code_signature():
    return signature(("run.py","dataio.py","models.py","reference_run.py","new_models.py"),Path(__file__).parent)
def reference_paths(root):
    return root/"reports/conference_validation/today",root/"models/conference_validation/today"

def reference(data,root):
    ro,rm=reference_paths(root); task=data.task
    sel=json.loads((ro/f"{task}_selection.json").read_text(encoding="utf-8"))
    code=signature(("run.py","dataio.py","models.py"),root/"src/conference_validation")
    require(sel["task"]==task and sel["code_signature"]==code,"Previous code/selection mismatch. Restore the original conference_validation scripts.")
    require(sel["folds"]==5 and sel["train_signature"]==data.signature(),"Previous development training data changed; stop.")
    folder=ro/task/sel["key"]; p=npy(folder/"selected_oof.npy");valid_prediction(p,len(data.y),task)
    loco=None
    if task=="emotion":
        parts=[]
        for spec in sel["selected"]:
            a=np.zeros_like(p)
            for i,(_,va) in enumerate(domain_splits(data)):
                q=npy(folder/f"{spec['name']}_loco_fold{i+1}.npy");valid_prediction(q,len(va),task);a[va]=q
            parts.append(a)
        loco=np.mean(parts,axis=0)
    for spec in sel["selected"]:
        f=rm/task/sel["key"]/f"{spec['name']}.joblib"
        require(sha_file(f)==sel["model_sha256"][spec["name"]],"Previous frozen model hash mismatch")
    sig=hashlib.sha256(json.dumps(sel,sort_keys=True).encode()+p.tobytes()+(loco.tobytes() if loco is not None else b"")).hexdigest()
    return sel,p,loco,sig

def load_train(root,task):
    return load_emotion(root) if task=="emotion" else load_stress(root,task)[0]

def mas_objective(m):
    return .60*m["macro_f1"]+.25*min(m["recall"],m["specificity"])+.15*m["auc"]
def balanced_threshold(y,p):
    rows=[]
    for t in np.linspace(.2,.8,61):
        m=metrics(y,p,"mas",float(t))
        rows.append((mas_objective(m),m["macro_f1"],-abs(float(t)-.5),float(t)))
    return max(rows)[-1]

def score(data,p,loco=None,t=None):
    if data.task=="emotion":
        m=metrics(data.y,p,"emotion")
        m["loco_mean_macro_f1"]=float(np.mean([metrics(data.y[va],loco[va],"emotion")["macro_f1"] for _,va in domain_splits(data)]))
        return .70*m["macro_f1"]+.30*m["loco_mean_macro_f1"],.5,m
    t=balanced_threshold(data.y,p) if t is None else float(t)
    m=metrics(data.y,p,"mas",t)
    return mas_objective(m),t,m

def fit_new(data,spec,threads,tag):
    return fit_emotion(data,spec,threads,tag) if data.task=="emotion" else fit_calibrated_mas(data,spec,threads,tag)
def predict_new(bundle,data,threads):
    return predict_emotion(bundle,data,threads) if data.task=="emotion" else predict_mas(bundle,data)

def optimize(root,data,threads):
    task=data.task;out,modelroot=paths(root)
    old,refp,refloco,refsig=reference(data,root)
    specs=emotion_specs() if task=="emotion" else mas_specs()
    key=hashlib.sha256(json.dumps({"train":data.signature(),"reference":refsig,"code":code_signature(),"specs":specs,"sklearn":__import__("sklearn").__version__},sort_keys=True).encode()).hexdigest()[:20]
    dest=out/task/key;modeldir=modelroot/task/key;dest.mkdir(parents=True,exist_ok=True);modeldir.mkdir(parents=True,exist_ok=True)
    groups=cv_splits(data);domains=domain_splits(data) if task=="emotion" else []
    plans=[("group",groups)]+([("loco",domains)] if domains else [])
    prog=Progress(len(specs)*(len(groups)+len(domains)),task+" final development search");done=0
    rows=[];oo={};lo={}
    for spec in specs:
        name=spec["name"]
        for stage,splits in plans:
            p=np.empty_like(refp)
            for i,(tr,va) in enumerate(splits):
                require(not set(data.groups[tr])&set(data.groups[va]),"Group overlap")
                file=dest/f"{name}_{stage}_fold{i+1}.npy"
                prog.show(done,f"{name} {stage} fold {i+1}/{len(splits)}")
                if file.exists():pred=npy(file);valid_prediction(pred,len(va),task);print("Reusing completed fold",flush=True)
                else:
                    b=fit_new(data.subset(tr),spec,threads,f"{task} / {name} / {stage} {i+1}")
                    pred=np.asarray(predict_new(b,data.subset(va),threads));valid_prediction(pred,len(va),task);atomic_np(file,pred);del b
                p[va]=pred
                # MAS fold diagnostics use fixed .5, not outer validation label threshold tuning.
                rows.append({"candidate":name,"split":stage,"fold":i+1,**metrics(data.y[va],pred,task,.5)})
                atomic_csv(dest/"fold_metrics.csv",pd.DataFrame(rows));done+=1;prog.show(done,str(rows[-1]))
            valid_prediction(p,len(data.y),task)
            (oo if stage=="group" else lo)[name]=p
    # Reference competes against new singletons and fixed equal-weight ensembles.
    # Only grouped development OOF and training-corpus LOCO determine selection.
    refs=score(data,refp,refloco,old["threshold"])
    best=(refs[0],("previous_frozen",),refs[1],refp,refs[2])
    rank=[{"candidate":"previous_frozen","selection_score":refs[0],"threshold":refs[1],**refs[2]}]
    if task=="mas":
        sc,t,m=score(data,refp,refloco)
        rank.append({"candidate":"previous_rethresholded","selection_score":sc,"threshold":t,**m})
        if sc>best[0]+1e-8:best=(sc,("previous_rethresholded",),t,refp,m)
    names=list(oo)
    combos=[(x,) for x in names]+list(itertools.combinations(names,2))+([tuple(names)] if len(names)>2 else [])
    for combo in combos:
        p=np.mean([oo[n] for n in combo],axis=0);loco=np.mean([lo[n] for n in combo],axis=0) if task=="emotion" else None
        sc,t,m=score(data,p,loco);rank.append({"candidate":"+".join(combo),"selection_score":sc,"threshold":t,**m})
        if sc>best[0]+1e-8:best=(sc,combo,t,p,m)
    ranking=pd.DataFrame(rank).sort_values("selection_score",ascending=False);atomic_csv(dest/"selection_ranking.csv",ranking)
    print(ranking.head(12).to_string(index=False),flush=True)
    _,combo,t,p,m=best;atomic_np(dest/"selected_oof.npy",p);write_result(dest,"selected_oof",data,p,t,bootstrap=False)
    is_ref=combo in (("previous_frozen",),("previous_rethresholded",));chosen=old["selected"] if is_ref else [s for s in specs if s["name"] in combo]
    hashes={}
    if is_ref:
        hashes=old["model_sha256"];print("Development selection retained previous frozen model; no retraining",flush=True)
    else:
        fin=Progress(len(chosen),task+" full train after selection")
        for i,spec in enumerate(chosen):
            f=modeldir/f"{spec['name']}.joblib"
            if not f.exists():atom_joblib(f,fit_new(data,spec,threads,f"{task}/{spec['name']}/FULL"))
            hashes[spec["name"]]=sha_file(f);fin.show(i+1,spec["name"])
    selection={"task":task,"key":key,"source":"previous_frozen" if is_ref else "final_optimization",
        "train_signature":data.signature(),"reference_signature":refsig,"reference_key":old["key"],"code_signature":code_signature(),
        "threshold":float(t),"selection_label":"+".join(combo),"selected":chosen,"model_sha256":hashes,"development_metrics":m,
        "previous_development_metrics":refs[2],"selection_score":float(best[0]),"previous_selection_score":float(refs[0]),
        "protocol":"development selection only; final holdouts previously reused, exploratory; calibrated MAS uses nested group calibration"}
    atomic_json(out/f"{task}_selection.json",selection);print("FROZEN",task,selection["source"],combo,flush=True)
    return selection

def audit(root):
    out,_=paths(root);rows=[];p=Progress(2,"Final input / previous reference audit")
    for i,task in enumerate(TASKS):
        data=load_train(root,task);old,oldp,oldloco,refsig=reference(data,root)
        rows.append({"task":task,"train_rows":len(data.y),"groups":len(set(data.groups)),
                     "features":data.x.shape[1],"previous_models_verified":True,"reference_signature":refsig})
        p.show(i+1,task)
    atomic_csv(out/"audit.csv",pd.DataFrame(rows))
    print("AUDIT PASSED. No prior files overwritten.",flush=True)

def evaluate(root,threads):
    out,modelroot=paths(root);ro,rm=reference_paths(root);dest=out/"evaluation"
    if (dest/"complete.json").exists():print("Final evaluation already complete; never retune on these scores.",flush=True);return
    sels={s:json.loads((out/f"{s}_selection.json").read_text(encoding="utf-8")) for s in TASKS}
    freeze=hashlib.sha256(json.dumps(sels,sort_keys=True).encode()).hexdigest()
    lock=dest/"freeze.json"
    if lock.exists():require(json.loads(lock.read_text())["freeze_hash"]==freeze,"Frozen selection changed; stop")
    else:atomic_json(lock,{"freeze_hash":freeze,"protocol":"reused external TESS and MAS holdout; exploratory progression after earlier observed scores"})
    p=Progress(2,"Frozen final evaluation")
    for i,task in enumerate(TASKS):
        sel=sels[task];require(sel["code_signature"]==code_signature(),"Code changed since selection")
        if task=="emotion":train=load_emotion(root);test=None
        else:train,test=load_stress(root,task)
        require(train.signature()==sel["train_signature"],"Training data changed")
        old,_,_,refsig=reference(train,root);require(refsig==sel["reference_signature"],"Previous reference changed")
        oof=npy(out/task/sel["key"]/"selected_oof.npy")
        if task=="emotion":
            write_result(dest,"emotion_oof",train,oof,sel["threshold"])
            need=any(s["mode"]!="ssl" for s in sel["selected"])
            cache=out/"tess_feature_cache";cache.mkdir(parents=True,exist_ok=True)
            # Reuse archived acoustic features by COPYING; previous experiment remains immutable.
            if need:
                previous=ro/"tess_feature_cache"
                for f in previous.glob("*.npy"):
                    target=cache/f.name
                    if not target.exists():shutil.copy2(f,target)
            test=load_tess(root,train.acoustic_cols,need,cache);name="tess_reused"
        else:name="mas_reused"
        predictions=[]
        for spec in sel["selected"]:
            ref=sel["source"]=="previous_frozen"
            base=rm/task/sel["reference_key"] if ref else modelroot/task/sel["key"]
            f=base/f"{spec['name']}.joblib";require(sha_file(f)==sel["model_sha256"][spec["name"]],"Frozen model hash mismatch")
            bundle=joblib.load(f) # only own SHA-verified bundle
            pred=predict_reference(bundle,test,threads) if ref else predict_new(bundle,test,threads)
            valid_prediction(pred,len(test.y),task);predictions.append(pred)
        write_result(dest,name,test,np.mean(predictions,axis=0),sel["threshold"]);p.show(i+1,task)
    atomic_json(dest/"complete.json",{"freeze_hash":freeze,"note":"Measured reused test results, not new independent confirmation. VerBIO unchanged."})

def summary(root):
    out,_=paths(root);ro,_=reference_paths(root);dest=out/"evaluation"
    require((dest/"complete.json").exists(),"Complete frozen evaluation first")
    # Historical test metrics are read only here, AFTER freeze & evaluation.
    prior=pd.read_csv(ro/"evaluation/goal_comparison.csv")
    rows=[]
    for dataset,goals in GOALS.items():
        old=prior.loc[prior.evaluation==dataset].set_index("metric");meas=None if dataset=="verbio_reused" else pd.read_csv(dest/f"{dataset}_metrics.csv").iloc[0]
        for m,(target,ideal) in goals.items():
            v2=float(old.loc[m,"V2_historical"]);last=float(old.loc[m,"new_measured"]);v=last if meas is None else float(meas[m])
            lower=m in ("MAE","RMSE")
            rows.append({"evaluation":dataset,"metric":m,"V2_historical":v2,"conference_previous":last,"final_measured":v,
                "change_vs_previous":v-last,"desired":target,"ideal_threshold":ideal,"desired_met":v<=target if lower else v>=target,
                "ideal_met":v<=ideal if lower else v>=ideal,"status":"frozen_unchanged" if meas is None else "evaluated_reused"})
    df=pd.DataFrame(rows);atomic_csv(dest/"goal_comparison.csv",df)
    text="# Final optimization: measured results versus goals\n\nDevelopment-selected OOF scores are optimistic. TESS/MAS reused; final changes are exploratory after previous results were inspected, NOT a new untouched test. VerBIO unchanged (prior measured values copied, not retrained).\n\n"+df.to_string(index=False)
    (dest/"summary.md").write_text(text,encoding="utf-8")
    print(text,flush=True)

def main():
    parser=argparse.ArgumentParser(description="Final emotion + MAS study (VerBIO frozen)")
    parser.add_argument("action",choices=["audit","emotion","mas","evaluate","summary","all"])
    parser.add_argument("--root",type=Path,default=ROOT);parser.add_argument("--threads",type=int,default=min(4,os.cpu_count() or 1))
    args=parser.parse_args();root=args.root.resolve();require(args.threads>=1,"Threads must be positive")
    out,_=paths(root)
    if args.action in ("all","emotion","mas") and (out/"evaluation/freeze.json").exists():
        raise SystemExit("Final holdout evaluation already began. Continue evaluate/summary only; no test-based retuning.")
    if args.action in ("all","emotion"):
        try:import torch
        except ImportError:raise SystemExit("Use your existing V2 Python environment with PyTorch")
    with threadpool_limits(limits=args.threads):
        steps=["audit","emotion","mas","evaluate","summary"] if args.action=="all" else [args.action]
        p=Progress(len(steps),"Total phases (equal phase weighting, approximate ETA)")
        for i,s in enumerate(steps):
            p.show(i,s)
            if s=="audit":audit(root)
            elif s in TASKS:optimize(root,load_train(root,s),args.threads)
            elif s=="evaluate":evaluate(root,args.threads)
            else:summary(root)
            p.show(i+1,s+" complete")
if __name__=="__main__":main()
