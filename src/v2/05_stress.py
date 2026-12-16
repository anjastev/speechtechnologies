from core import *
print("Starting 05_stress",flush=True)

a,b,c=stress(); x=a[c].to_numpy(float); y=(a.target=='stress').to_numpy(int); g=a.source_video.to_numpy(); models={'LR':pipe(LogisticRegression(max_iter=2000,class_weight='balanced')),'RF':RandomForestClassifier(n_estimators=300,min_samples_leaf=3,class_weight='balanced',random_state=42,n_jobs=4),'ExtraTrees':ExtraTreesClassifier(n_estimators=300,min_samples_leaf=3,class_weight='balanced',random_state=42,n_jobs=4)}; best=cv_class(x,y,g,models,'mas'); model=models[best]; oof=np.zeros(len(y))
progress=Progress(7,"MAS threshold and final model")
for k,(tr,va) in enumerate(StratifiedGroupKFold(5,shuffle=True,random_state=42).split(x,y,g)):
    progress.update(k,f"Training threshold fold {k+1}/5"); oof[va]=clone(model).fit(x[tr],y[tr]).predict_proba(x[va])[:,1]
progress.update(5,"Selecting threshold and fitting final model")
t=max(np.arange(.2,.81,.025),key=lambda t:f1_score(y,oof>=t,average='macro')); model.fit(x,y); progress.update(6,"Evaluating test data"); p=model.predict_proba(b[c].to_numpy(float))[:,1]; yy=(b.target=='stress').astype(int); pred=p>=t; r=dict(model=best,threshold=t,macro_f1=f1_score(yy,pred,average='macro'),accuracy=accuracy_score(yy,pred),recall=recall_score(yy,pred),specificity=recall_score(yy,pred,pos_label=0),auc=roc_auc_score(yy,p)); pd.DataFrame([r]).to_csv(OUT/'mas_test.csv',index=False); joblib.dump(dict(model=model,threshold=t,features=c),MODELS/'mas.joblib'); print(r)

progress.update(7,"Model and metrics saved")
