from advanced import *
files=['emotion_optimization','weighted_fusion','emotion_ensemble','domain_generalization','mas_final','verbio_final']; p=Progress(len(files),'Summary'); parts=[]
for i,name in enumerate(files):
    df=pd.read_csv(A/f'{name}.csv'); df['experiment']=name; parts.append(df); p.update(i+1)
save(pd.concat(parts,ignore_index=True),'summary')
