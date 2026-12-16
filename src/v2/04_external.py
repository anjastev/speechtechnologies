from core import *
print("Starting 04_external",flush=True)

progress=Progress(3,"External evaluation"); p=D/'TESS/WavLM_base_plus'; x=np.load(p/'embeddings.npy'); m=pd.read_csv(p/'metadata.csv'); assert len(x)==len(m); bundle=joblib.load(MODELS/'emotion.joblib'); m['dataset']='TESS'; y=m.emotion.str.lower(); assert set(y)<=set(LABELS)
progress.update(1,"Loaded test data and model")
if bundle['kind']=='hybrid': x=np.column_stack([x,acoustic(m)[bundle['acoustic_columns']]])
progress.update(2,"Predicting")
pred=bundle['model'].predict(x); result=dict(macro_f1=f1_score(y,pred,average='macro'),accuracy=accuracy_score(y,pred)); pd.DataFrame([result]).to_csv(OUT/'tess.csv',index=False); print(result)

progress.update(3,"Metrics saved")
