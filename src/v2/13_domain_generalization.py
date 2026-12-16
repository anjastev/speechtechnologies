from advanced import *
x,m=emo(); y=m.emotion.to_numpy(); ds=m.dataset.to_numpy(); models={'ssl':ep(0,128,mlp()),'hybrid':ep(.5,128,mlp())}; rows=[]; p=Progress(6,'Cross corpus')
for name,model in models.items():
    for target in np.unique(ds):
        tr=ds!=target; va=~tr; pred=clone(model).fit(x[tr],y[tr]).predict(x[va]); rows.append(dict(model=name,target=target,macro_f1=f1_score(y[va],pred,average='macro'))); p.update(len(rows))
path=D/'TESS/WavLM_base_plus'; z=np.load(path/'embeddings.npy'); t=pd.read_csv(path/'metadata.csv'); t['dataset']='TESS'; ac=acoustic(t); cols=pd.read_csv(OUT/'emotion_acoustic.csv').columns; assert set(cols)<=set(ac.columns); z=np.column_stack([z,ac[cols]])
for name,model in models.items():
    pred=model.fit(x,y).predict(z); rows.append(dict(model=name,target='TESS_exploratory',macro_f1=f1_score(t.emotion.str.lower(),pred,average='macro'))); p.update(len(rows))
save(pd.DataFrame(rows),'domain_generalization')
