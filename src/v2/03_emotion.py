from core import *
print("Starting 03_emotion",flush=True)

x,m=emotion(); h=np.load(OUT/'emotion_hybrid.npy'); assert m.equals(pd.read_csv(OUT/'hybrid_manifest.csv')) or m[['group','emotion','filename']].astype(str).equals(pd.read_csv(OUT/'hybrid_manifest.csv')[['group','emotion','filename']].astype(str)); y=m.emotion.to_numpy(); g=m.group.to_numpy(); models={'LR':pipe(LogisticRegression(max_iter=2000,C=.3,class_weight='balanced')),'MLP':pipe(MLPClassifier(hidden_layer_sizes=(256,128),alpha=.01,max_iter=150,random_state=42))}; rows=[]; progress=Progress(3,"Emotion stages")
for tag,z in [('wavlm',x),('hybrid',h)]:
    best=cv_class(z,y,g,models,tag); rows.append((tag,best,pd.read_csv(OUT/f'{tag}_cv.csv').groupby('model').macro_f1.mean()[best]))
    progress.update(len(rows),f"Completed {tag} CV")
tag,best,_=max(rows,key=lambda r:r[2]); z=x if tag=='wavlm' else h; print(f"Final training: {tag} {best}",flush=True); model=models[best].fit(z,y); joblib.dump(dict(model=model,kind=tag,acoustic_columns=list(pd.read_csv(OUT/'emotion_acoustic.csv').columns)),MODELS/'emotion.joblib'); print(rows)

progress.update(3,"Model saved")
