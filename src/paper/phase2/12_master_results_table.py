from phase2_utils import *
rows=[]
for f in sorted(OUT.glob('*_metrics.csv')):
    if f.name!='master_metrics.csv': rows.extend(read_csv(f))
write_csv('master_metrics.csv',rows,FIELDS)
review=OUT/'reviewed_results.csv'
if not review.exists(): write_csv(review,[],FIELDS+['comparison_group','unit','model','dataset','evidence_note'])
print('Candidate metrics:',len(rows),'Review template:',review)
