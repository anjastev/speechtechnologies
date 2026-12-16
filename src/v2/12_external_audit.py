from advanced import *
p=Progress(2,'TESS audit'); path=D/'TESS/WavLM_base_plus'; x=np.load(path/'embeddings.npy'); m=pd.read_csv(path/'metadata.csv'); assert len(x)==len(m) and x.shape[1]==1536 and np.isfinite(x).all(); assert set(m.emotion.str.lower())<=set(LABELS); p.update(1); save(m.emotion.str.lower().value_counts().rename_axis('emotion').reset_index(name='count'),'tess_audit'); p.update(2)
