import pathlib,zipfile,pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=pathlib.Path.cwd(); out=root; r=out/'reports/paper/phase8'; f=r/'figures'; t=r/'tables'; f.mkdir(parents=True,exist_ok=True); t.mkdir(exist_ok=True)
def read(z,n):
 with zipfile.ZipFile(root/z) as a: return pd.read_csv(a.open(next(x for x in a.namelist() if x.endswith('/'+n))))
d=read('phase5_final.zip','project_metrics.csv'); c=read('phase6_final.zip','mas_reconstructed_confusion.csv'); b=read('phase6_final.zip','verbio_baseline.csv'); l=read('phase5_final.zip','literature_metrics.csv'); contrasts=read('phase6_final.zip','derived_contrasts.csv')
plt.rcParams.update({'font.size':10,'figure.dpi':120,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
manifest=[]
def save(fig,name,caption):
 fig.tight_layout(); fig.savefig(f/(name+'.png'),dpi=300,bbox_inches='tight'); fig.savefig(f/(name+'.svg'),bbox_inches='tight'); plt.close(fig); manifest.append((name,caption))
def bars(name,labels,values,ylabel,caption,err=None,limits=None):
 fig,ax=plt.subplots(figsize=(6.5,3.5)); ax.bar(range(len(labels)),values,yerr=err,capsize=3); ax.set_xticks(range(len(labels)),labels,rotation=20 if len(labels)>3 else 0,ha='right' if len(labels)>3 else 'center'); ax.set_ylabel(ylabel); ax.axhline(0,lw=.7); ax.grid(axis='y',alpha=.2); ax.set_axisbelow(True)
 if limits: ax.set_ylim(*limits)
 save(fig,name,caption)
def group(g,m='macro_f1'): return d[(d.comparison_group==g)&(d.metric==m)]
def series(g,model,metric='macro_f1',section=None):
 x=group(g,metric); x=x[x.model==model]; x=x if section is None else x[x.section==section]; assert len(x)==1,(g,model,metric); return x.value.iloc[0]
for name,g in [('wavlm_classifiers','WavLM classifiers'),('wavlm_pooling','WavLM pooling'),('embedding_comparison','Embedding comparison'),('mas_cv','MAS CV'),('mas_ablation','MAS ablation')]:
 x=group(g); sd=group(g,'macro_f1_std').set_index('model').value; bars(name,x.model.str.replace('_',' ').tolist(),x.value*100,'CV macro F1 (%)',g+'. Error bars are reported fold SD, not confidence intervals; no significance claim.',x.model.map(sd)*100,(0,100))
fig,ax=plt.subplots(figsize=(6,3.5)); labels=['RAVDESS','CREMA-D']; x=np.arange(2); a=[series('Acoustic algorithm comparison','Logistic_Regression',section=s) for s in ['ravdess','cremad']]; w=[series('Wav2Vec2 classifiers','Wav2Vec2 Logistic_Regression',section=s) for s in ['ravdess','cremad']]; ax.bar(x-.18,np.array(a)*100,.36,label='Acoustic LR'); ax.bar(x+.18,np.array(w)*100,.36,label='Wav2Vec2 LR'); ax.set_xticks(x,labels); ax.set_ylim(0,100); ax.set_ylabel('Test macro F1 (%)'); ax.legend(); save(fig,'acoustic_vs_ssl','Descriptive comparison; identical test membership not established.')
x=d[(d.section=='tess')&(d.metric=='macro_f1')&(d.comparison_group!='TESS balancing')]; bars('tess_external',x.model.str.replace('_',' ').tolist(),x.value*100,'External macro F1 (%)','TESS external evaluation; repeated use and two speakers limit generalization.',limits=(0,100))
x=group('MAS test'); bars('mas_test',x.model.tolist(),x.value*100,'Test macro F1 (%)','Retrospective test ranking, not model selection.',limits=(0,100))
fig,axs=plt.subplots(1,3,figsize=(8,3));
for ax,(_,row) in zip(axs,c.iterrows()):
 mat=np.array([[row.TN,row.FP],[row.FN,row.TP]]); ax.imshow(mat,vmin=0,vmax=62,cmap='Blues'); ax.set_xticks([0,1],['No stress','Stress'],rotation=25); ax.set_yticks([0,1],['No stress','Stress']); ax.set_title(row.model,fontsize=9); ax.set_xlabel('Predicted');
 for i in range(2):
  for j in range(2): ax.text(j,i,str(mat[i,j]),ha='center',va='center',color='white' if mat[i,j]>35 else 'black')
axs[0].set_ylabel('Actual'); save(fig,'mas_confusion','Reconstructed from aggregate metrics, not individual predictions; 127 windows.')
for metric in ['RMSE','R2']:
 bars('verbio_'+metric.lower(),['Train mean','Linear regression','Random forest'],b[metric],metric,'VerBIO held-out participant split; analytical constant baseline from Phase 6, approximate.')
x=group('VAD correlations','spearman_r'); fig,ax=plt.subplots(figsize=(6,3.5)); ax.bar(np.arange(3)-.18,x.value.iloc[:3],.36,label='MAS'); ax.bar(np.arange(3)+.18,x.value.iloc[3:],.36,label='VerBIO'); ax.set_xticks(range(3),['Valence','Arousal','Dominance']); ax.set_ylabel('Spearman rho'); ax.set_ylim(-.5,.1); ax.legend(); save(fig,'iemocap_vad','Exploratory correlations of transferred predictions; no stress ground truth.')
for name,frame in [('all_project_metrics',d),('literature_context',l),('derived_contrasts',contrasts),('mas_confusion',c),('verbio_baseline',b)]: frame.to_csv(t/(name+'.csv'),index=False)
head=d[((d.comparison_group.isin(['WavLM classifiers','Combined Wav2Vec2 test','MAS test','VerBIO test','VAD correlations','Wav2Vec2 external'])) & (d.metric.isin(['macro_f1','stress_recall','MAE','RMSE','R2','spearman_r'])))]; head.to_csv(t/'paper_results.csv',index=False)
(r/'figure_captions.md').write_text('# Figure captions\n\n'+'\n\n'.join(f'**Figure {i}. {n}.** {cap}' for i,(n,cap) in enumerate(manifest,1)))
(r/'supervisor_report.md').write_text('''# Experimental results and literature comparison — supervisor report

## Scope
Speech emotion recognition (SER) with acoustic and frozen pretrained features; audio-only binary and continuous perceived-stress estimation; exploratory transfer to IEMOCAP. No new training was performed in Phase 8.

## Main findings
- RAVDESS LR macro F1: acoustic 41.75%, Wav2Vec2 47.42%; CREMA-D: 52.25% and 60.21%. Identical test membership is unconfirmed.
- Combined WavLM MLP CV macro F1 68.94% (fold SD 2.76 percentage points); combined Wav2Vec2 LR held-out macro F1 59.36%. These are different protocols, not a direct ranking.
- TESS external Wav2Vec2 LR macro F1 38.60%; repeated external evaluation and two speakers limit inference.
- MAS RF held-out macro F1 63.84%, stress recall 80.65%, reconstructed specificity 49.23%. LR leads CV macro F1 (60.20%); RF test ranking is retrospective.
- VerBIO RF MAE 0.11980, RMSE 0.14447, R² −0.14681. Approximate train-mean baseline RMSE 0.14547; improvement is small.
- IEMOCAP MAS arousal Spearman rho −0.37509; no independent stress labels, so this is exploratory.

## Literature comparison
P24 reports WavLM mean and mean+std UA 69.44% and 72.56% on IEMOCAP; our corresponding MLP CV macro F1 values are 68.58% and 68.94%. Direction agrees, but metrics and corpora differ. P09 reports multimodal MAS F1 85%; our audio-only window-based macro F1 is not directly comparable. P35 reports StressDat R² 0.72 and CCC 0.83, contextual only because the corpus and target differ. Literature values are carried forward from Phase 5, not newly verified here.

## Limitations and next steps
No independent rerun, paired significance test or verified identical folds. Source-video grouping does not prove speaker independence. MLP early stopping may not be grouped. Continuous targets are observer ratings, not physiological stress. IEMOCAP predictions are not labels. The literature review is scoped and some bibliographic details remain incomplete. Proposed paper: Comparative Speech Emotion Recognition and Audio-Only Stress Estimation Across Multiple Corpora. Confirm scope and conference format with supervisor before submission.

## Evidence
See tables/all_project_metrics.csv for original report paths and row references, tables/literature_context.csv for publication links, and figure_captions.md for interpretation constraints.
''')
(r/'README.md').write_text('Phase 8: PNG (300 dpi) and SVG figures, CSV tables and English supervisor report. Inputs: Phase 5 project_metrics/literature_metrics and Phase 6 reconstructed confusion, contrasts and baseline; Phase 7 scope. No new experiments. Figure selection is editorial; all underlying Phase 5 metrics are retained. No PDF or conference template assumed.\n')
