from phase2_utils import *
from collections import Counter
rows=read_csv(OUT/'master_metrics.csv'); inv=read_csv(OUT/'results_inventory.csv'); verified=[r for r in read_csv(OUT/'reviewed_results.csv') if r['review_status']=='VERIFIED']
lines=['# Phase 2 – Experimental Results Analysis','',f'- Source files: {len(inv)}',f'- Numeric candidates: {len(rows)}',f'- Manually verified rows: {len(verified)}','','## Candidate counts by section']
lines += [f'- {k}: {v}' for k,v in Counter(r['section'] for r in rows).items()]
lines += ['','## Source availability']+[f'- {k}: {v}' for k,v in Counter(r['status'] for r in inv).items()]
lines += ['','## Status','Manual review required: verify metric definitions, units, splits, model selection, duplicates and text evidence before reporting results. No automatic best-model claim.']
(OUT/'phase2_summary.md').write_text('\n'.join(lines),encoding='utf-8'); print('Summary saved')
