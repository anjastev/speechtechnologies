from phase2_utils import *
rows=[]
for f in sorted((ROOT/'src').rglob('*.py')):
    rel=f.relative_to(ROOT).as_posix()
    if rel.startswith('src/paper/'): continue
    for i,line in enumerate(f.read_text(encoding='utf-8',errors='replace').splitlines(),1):
        if re.search(r'GroupKFold|GroupShuffleSplit|train_test_split|GridSearchCV|StandardScaler|early_stopping|SelectKBest|\.fit\(|cross_val|test_size',line): rows.append(dict(source=rel,line=i,code=line.strip(),status='REVIEW_REQUIRED'))
write_csv('protocol_evidence.csv',rows,['source','line','code','status']); print('Protocol evidence lines:',len(rows))
