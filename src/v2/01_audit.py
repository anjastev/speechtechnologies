from core import *
print("Starting 01_audit",flush=True)

progress=Progress(4,"Audit"); x,m=emotion(); progress.update(1,"Emotion loaded"); a,b,c=stress(); progress.update(2,"MAS loaded"); u,v,w=regression(); progress.update(3,"VerBIO loaded"); print('Emotion',x.shape,m.group.nunique()); print('MAS',len(a),len(b)); print('VerBIO',len(u),len(v)); assert np.isfinite(x).all(); m.to_csv(OUT/'emotion_manifest.csv',index=False); print('Basic audit passed; not a complete leakage audit.')

progress.update(4,"Audit saved")
