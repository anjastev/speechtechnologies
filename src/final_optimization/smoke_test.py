"""Run with synthetic data only; no project files or models touched."""
import numpy as np
import pandas as pd
from dataio import Data
from new_models import (emotion_specs,mas_specs,fit_emotion,predict_emotion,fit_calibrated_mas,predict_mas,fit_emo_stats,transform_emo)
from reference_run import valid_prediction,cv_splits
from run import balanced_threshold,score
from threadpoolctl import threadpool_limits

def data(task):
    rng=np.random.default_rng(83);groups=np.repeat(np.arange(12),12);n=len(groups)
    y=np.tile(np.arange(6),n//6) if task=="emotion" else np.tile([0,1],n//2)
    d=1568 if task=="emotion" else 1599
    x=rng.normal(size=(n,d)).astype(np.float32);x[:,0]+=y
    meta=pd.DataFrame({"dataset":np.where(groups<6,"RAVDESS","CREMA-D"),"group":groups})
    return Data(x,y,groups,meta,task,list(map(str,range(d-1536))))

def main():
    with threadpool_limits(limits=2):
        emo=data("emotion");mas=data("mas")
        cv_splits(emo);cv_splits(mas)
        sp=emotion_specs()[3].copy();sp.update(pca=8,rank=3)
        tr,va=cv_splits(emo)[0]
        st=fit_emo_stats(emo.subset(tr),sp);assert transform_emo(emo.subset(va),sp,st).shape==(len(va),1568)
        b=fit_emotion(emo.subset(tr),sp,2,"smoke rbf");p=predict_emotion(b,emo.subset(va),2);valid_prediction(p,len(va),"emotion")
        for spec in mas_specs():
            b=fit_calibrated_mas(mas,spec,2,"smoke "+spec["name"])
            p=predict_mas(b,mas);valid_prediction(p,len(mas.y),"mas")
            t=balanced_threshold(mas.y,p);assert .2<=t<=.8;score(mas,p,t=t)
        try:import torch
        except ImportError:print("PyTorch unavailable; neural smoke test skipped.")
        else:
            for spec in emotion_specs()[:3]:
                s=spec.copy();s.update(width=16,epochs=1,rank=3)
                b=fit_emotion(emo,s,2,"smoke "+s["name"]);p=predict_emotion(b,emo,2);valid_prediction(p,len(emo.y),"emotion")
    print("SYNTHETIC SMOKE TEST PASSED")
if __name__=="__main__":main()
