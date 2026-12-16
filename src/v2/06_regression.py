from core import *
print("Starting 06_regression",flush=True)

a,b,c=regression(); x=a[c].to_numpy(float); y=a.fused_mean.to_numpy(); g=a.participant.to_numpy(); models={'Ridge':pipe(Ridge(alpha=100)),'ExtraTrees':ExtraTreesRegressor(n_estimators=200,min_samples_leaf=10,random_state=42,n_jobs=4),'HistGB':HistGradientBoostingRegressor(max_iter=150,max_leaf_nodes=15,l2_regularization=5,random_state=42)}; rows=[]; progress=Progress(17,"VerBIO")
for name,model in models.items():
    for k,(tr,va) in enumerate(GroupKFold(5).split(x,y,g)):
        progress.update(len(rows),f"Training {name}, fold {k+1}/5")
        p=np.clip(clone(model).fit(x[tr],y[tr]).predict(x[va]),0,1); r=dict(model=name,fold=k+1,**regmetrics(y[va],p)); rows.append(r); print(r,flush=True); progress.update(len(rows),f"Finished {name} fold {k+1}/5")
df=pd.DataFrame(rows); df.to_csv(OUT/'verbio_cv.csv',index=False); best=df.groupby('model').RMSE.mean().idxmin(); progress.update(15,f"Final training {best}"); model=models[best].fit(x,y); progress.update(16,"Evaluating test data"); yy=b.fused_mean.to_numpy(); p=np.clip(model.predict(b[c].to_numpy(float)),0,1); result=pd.DataFrame([dict(model=best,**regmetrics(yy,p)),dict(model='train_mean',**regmetrics(yy,np.full(len(yy),y.mean())))]); result.to_csv(OUT/'verbio_test.csv',index=False); joblib.dump(dict(model=model,features=c),MODELS/'verbio.joblib'); print(result)

progress.update(17,"Model and metrics saved")
