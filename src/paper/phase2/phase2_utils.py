from pathlib import Path
import csv, json, re, hashlib, math
ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'reports/paper/phase2'
OUT.mkdir(parents=True, exist_ok=True)
LIMIT = 2 * 1024 * 1024
METRIC = re.compile(r'accuracy|f1|precision|recall|auc|mae|rmse|r2|r_squared|pearson|spearman|ccc|uar|wa\b|ua\b', re.I)
FIELDS = ['section','source','row','metric','value','context','protocol','review_status']
def write_csv(name, rows, fields):
    with (OUT/name).open('w', encoding='utf-8-sig', newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore'); w.writeheader(); w.writerows(rows)
def read_csv(path):
    with path.open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))
def section(path):
    s=path.lower()
    for token, label in [('iemocap','iemocap'),('workstress3d','workstress3d'),('tess','tess'),('mas/','mas'),('verbio','verbio'),('wavlm','wavlm'),('wav2vec2','wav2vec2'),('ravdess','ravdess'),('crema-d','cremad'),('cremad','cremad')]:
        if token in s: return label
    return 'combined_acoustic' if 'combined' in s or 'algorithm_comparison' in s else 'unassigned'
def inventory():
    paths=set()
    old=ROOT/'reports/paper/phase1/results_availability.csv'
    if old.exists(): paths.update(r['file'] for r in read_csv(old))
    for base in ['reports','data/processed','models','jsons']:
        for f in (ROOT/base).rglob('*'):
            if not f.is_file() or f.suffix.lower() not in {'.csv','.json','.txt','.md'}: continue
            rel=f.relative_to(ROOT).as_posix()
            if rel.startswith('reports/paper/'): continue
            if re.search(r'metric|result|comparison|report|summary|metadata|correlation|evaluation|ablation|tuning',f.name,re.I): paths.add(rel)
    rows=[]
    for rel in sorted(paths):
        f=ROOT/rel
        status='missing' if not f.is_file() else 'oversize' if f.stat().st_size>LIMIT else 'empty' if not f.stat().st_size else 'ready'
        rows.append(dict(source=rel,section=section(rel),status=status,size_bytes=f.stat().st_size if f.is_file() else 0))
    write_csv('results_inventory.csv',rows,['source','section','status','size_bytes']); print('Inventory:',len(rows))
def analyze(name):
    rows=[]; issues=[]; excerpts=[]
    for item in read_csv(OUT/'results_inventory.csv'):
        if item['section']!=name: continue
        rel=item['source']; f=ROOT/rel
        if item['status']!='ready': issues.append({'source':rel,'issue':item['status']}); continue
        print(name,rel,flush=True)
        def add(key,value,loc,ctx):
            if not METRIC.search(str(key)) or isinstance(value,bool): return
            try: val=float(value)
            except (ValueError,TypeError): return
            if not math.isfinite(val): return
            rows.append(dict(section=name,source=rel,row=loc,metric=key,value=val,context=json.dumps(ctx,ensure_ascii=False),protocol='UNVERIFIED',review_status='CANDIDATE'))
        try:
            if f.suffix.lower()=='.csv':
                for i,r in enumerate(read_csv(f),2):
                    ctx={k:v for k,v in r.items() if k and not METRIC.search(k)}
                    for k,v in r.items():
                        if k: add(k,v,i,ctx)
            elif f.suffix.lower()=='.json':
                def walk(obj,loc,ctx):
                    if isinstance(obj,dict):
                        local={**ctx,**{k:v for k,v in obj.items() if isinstance(v,(str,int,float)) and not METRIC.search(k)}}
                        for k,v in obj.items():
                            add(k,v,loc+'/'+k,local)
                            if isinstance(v,(dict,list)): walk(v,loc+'/'+k,local)
                    elif isinstance(obj,list):
                        for i,v in enumerate(obj): walk(v,loc+'/'+str(i),ctx)
                walk(json.loads(f.read_text(encoding='utf-8-sig')),'',{})
            else:
                lines=f.read_text(encoding='utf-8-sig',errors='replace').splitlines()
                for i,line in enumerate(lines,1):
                    if METRIC.search(line): excerpts.append({'source':rel,'line':i,'text':line})
        except Exception as e: issues.append({'source':rel,'issue':str(e)})
    write_csv(name+'_metrics.csv',rows,FIELDS); write_csv(name+'_issues.csv',issues,['source','issue']); write_csv(name+'_text_evidence.csv',excerpts,['source','line','text']); print(name,len(rows),'numeric candidates',len(excerpts),'text lines')
