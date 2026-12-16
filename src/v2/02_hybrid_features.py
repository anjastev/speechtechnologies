from core import *
print("Starting 02_hybrid_features",flush=True)

progress=Progress(3,"Hybrid stages"); x,m=emotion(); progress.update(1,"Embeddings loaded; extracting audio features"); a=acoustic(m); progress.update(2,"Saving features"); a.to_csv(OUT/'emotion_acoustic.csv',index=False); np.save(OUT/'emotion_hybrid.npy',np.column_stack([x,a])); m.to_csv(OUT/'hybrid_manifest.csv',index=False)

progress.update(3,"Saved")
