from phase2_utils import *
import matplotlib.pyplot as plt
from collections import defaultdict
folder=OUT/'figures'; folder.mkdir(exist_ok=True)
rows=read_csv(OUT/'reviewed_results.csv'); groups=defaultdict(list)
for r in rows:
    if r['review_status']=='VERIFIED' and all(r.get(k) for k in ['comparison_group','unit','model','dataset','protocol','evidence_note']): groups[(r['comparison_group'],r['metric'],r['unit'],r['dataset'],r['protocol'])].append(r)
for i,(key,items) in enumerate(groups.items(),1):
    if len(items)<2: continue
    plt.figure(figsize=(9,5)); plt.barh([r['model'] for r in items],[float(r['value']) for r in items]); plt.xlabel(key[1]+' ('+key[2]+')'); plt.title(key[0]+' | '+key[3]); plt.tight_layout(); plt.savefig(folder/f'comparison_{i:02}.png',dpi=200); plt.close()
print('Only verified comparable results plotted. Groups:',len(groups))
