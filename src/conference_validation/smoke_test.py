"""Synthetic validation; never loads or changes the user's datasets."""
from pathlib import Path
import tempfile
import numpy as np
import pandas as pd
from dataio import Data,sequences
from models import fit,predict
from run import cv_splits, train_task, valid_prediction, metrics, threshold
from threadpoolctl import threadpool_limits

def make(task):
    rng=np.random.default_rng(7);g=np.repeat(np.arange(12),12);n=len(g)
    y=np.tile(np.arange(6),n//6) if task=="emotion" else np.tile([0,1],n//2) if task=="mas" else np.clip(.4+.1*rng.normal(size=n),0,1)
    d=1568 if task=="emotion" else 1599;x=rng.normal(size=(n,d)).astype(np.float32);x[:,0]+=y*2
    m=pd.DataFrame({"dataset":np.repeat(["RAVDESS","CREMA-D"],n//2),"group":g,"participant":g,"session":"s","audio_file":"a","start_sec":np.tile(np.arange(12)*5.,12)})
    return Data(x,y,g,m,task,[str(i) for i in range(d-1536)])

def main():
    with tempfile.TemporaryDirectory() as tmp,threadpool_limits(limits=2):
        root=Path(tmp)
        emo=make("emotion")
        e=[dict(name="test_rbf",type="svc",mode="ssl",pca=8,C=1.),dict(name="test_lr",type="lr",mode="hybrid",pca=8,C=.1,acweight=1.)]
        train_task(emo,root,"synthetic",2,custom_specs=e,folds=3)
        mas=make("mas")
        s=[dict(name="test_mas_lr",type="lr",mode="hybrid",pca=8,C=.1),dict(name="test_mas_et",type="et",mode="acoustic",leaf=2)]
        train_task(mas,root,"synthetic",2,custom_specs=s,folds=3)
        v=make("verbio");ix=sequences(v,5)
        assert (ix[0]==0).all() and (ix[12]==12).all() and ix[3,-1]==3 and (ix<=np.arange(len(ix))[:,None]).all()
        vv=[dict(name="test_ridge",type="ridge",mode="hybrid",seq=5,pca=8,alpha=100.)]
        train_task(v,root,"synthetic",2,custom_specs=vv,folds=3)
        try:import torch
        except ImportError:print("PyTorch unavailable: neural smoke test skipped.")
        else:
            for data,spec in [(emo,dict(name="test_nn",type="torch",mode="hybrid",arch="residual",width=16,epochs=1,drop=.2,noise=.01,lr=.001,balance=True)),(v,dict(name="test_gru",type="torch",mode="hybrid",arch="gru",seq=5,width=16,hidden=8,epochs=1,drop=.2,noise=.01,lr=.001))]:
                bundle=fit(data,spec,2,"synthetic torch"); p=predict(bundle,data,2);valid_prediction(p,len(data.y),data.task)
    print("SYNTHETIC SMOKE TEST PASSED")
if __name__=="__main__":main()
