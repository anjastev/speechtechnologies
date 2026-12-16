from deep import *
rows=[]
for f in sorted(B.glob('*.csv')):
    if f.stem!='summary':
        d=pd.read_csv(f); rows.append(dict(experiment=f.stem,**d.select_dtypes('number').drop(columns=['fold'],errors='ignore').mean().to_dict()))
emit(rows,'summary')
