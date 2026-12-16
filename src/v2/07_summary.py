from core import *
print("Starting 07_summary",flush=True)

progress=Progress(7,"Summary")
for k,name in enumerate( ['wavlm_cv','hybrid_cv','tess','mas_cv','mas_test','verbio_cv','verbio_test']):
    progress.update(k,f"Reading {name}")
    p=OUT/f'{name}.csv'; print('\n',name); df=pd.read_csv(p); print(df.groupby('model').mean(numeric_only=True) if 'fold' in df else df.to_string(index=False))

progress.update(7,"Summary complete")
