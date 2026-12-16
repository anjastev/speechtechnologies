from pathlib import Path
import sys, json, time, tempfile, importlib.util
import numpy as np
import pandas as pd
import torch
import librosa
import soundfile as sf
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'src/v2')); sys.path.insert(0,str(ROOT/'src'))
from deep import Net
from core import stress, regression, LABELS
from common_features import extract_common_features
W=ROOT/'models/v2/final'
class Engine:
    def __init__(self,progress):
        from transformers import AutoFeatureExtractor,WavLMModel
        self.models={}; torch.set_num_threads(4)
        self.labels=json.loads((W/'manifest.json').read_text())['labels']; assert self.labels==LABELS
        self.threshold=float(json.loads((W/'mas_threshold.json').read_text())['threshold'])
        self.cols={'emotion':pd.read_csv(ROOT/'reports/v2/emotion_acoustic.csv',nrows=0).columns.tolist(),'mas':stress()[2],'verbio':regression()[2]}
        for task,kinds in {'emotion':['mlp','residual','mlp'],'mas':['mlp','residual'],'verbio':['gru']}.items():
            self.models[task]=[]
            for i,kind in enumerate(kinds):
                ck=torch.load(W/f'{task}_{i}.pt',map_location='cpu',weights_only=False); d=1536+len(self.cols[task]); net=Net(d,6 if task=='emotion' else 2 if task=='mas' else 1,kind); net.load_state_dict(ck['state']); net.eval(); self.models[task].append((net,ck['stats']))
        self.extractors={}
        for task,rel in [('mas','mas/phase4/02_extract_mas_window_features.py'),('verbio','verbio/10_extract_verbio_window_features.py')]:
            spec=importlib.util.spec_from_file_location('gui_'+task,ROOT/'src'/rel); mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); self.extractors[task]=mod.extract_features
        progress(5,'Loading WavLM (first launch may download weights)'); self.processor=AutoFeatureExtractor.from_pretrained('microsoft/wavlm-base-plus'); self.ssl=WavLMModel.from_pretrained('microsoft/wavlm-base-plus').eval()
    def embedding(self,a):
        with torch.inference_mode():
            h=self.ssl(**self.processor(a,sampling_rate=16000,return_tensors='pt')).last_hidden_state[0]; return torch.cat([h.mean(0),h.std(0,unbiased=False)]).numpy()
    def predict(self,task,x):
        out=[]
        for net,(med,mean,sd) in self.models[task]:
            z=np.clip((np.where(np.isfinite(x),x,med)-mean)/sd,-10,10).astype('float32')
            with torch.inference_mode():
                p=net(torch.from_numpy(z)); out.append(p.clamp(0,1).numpy() if task=='verbio' else p.softmax(1).numpy())
        return np.mean(out,axis=0)[0]
    def analyze(self,path,progress,cancel):
        start=time.perf_counter(); a,_=librosa.load(path,sr=16000,mono=True); duration=len(a)/16000
        if not 1<=duration<=120: raise ValueError('Audio must be 1–120 seconds.')
        if not np.isfinite(a).all() or np.sqrt(np.mean(a*a))<1e-4: raise ValueError('Silent or invalid audio.')
        rows=[]; emotions=[]; seq=[]; n=int(np.ceil(duration/5))
        for i in range(n):
            if cancel.is_set(): raise InterruptedError('Cancelled')
            w=a[i*80000:(i+1)*80000]; t=time.perf_counter(); row={'start_sec':i*5,'end_sec':min(duration,(i+1)*5),'emotion':'','emotion_score':None,'stress_probability':None,'stress_label':'','stress_level':None}
            if len(w)>=16000 and np.sqrt(np.mean(w*w))>=1e-4:
                e=self.embedding(w)
                with tempfile.TemporaryDirectory() as tmp:
                    f=Path(tmp)/'window.wav'; sf.write(f,w,16000,subtype='FLOAT'); ac=extract_common_features(f)
                p=self.predict('emotion',np.r_[e,[ac[c] for c in self.cols['emotion']]][None,:]); emotions.append(p); row.update(emotion=self.labels[int(p.argmax())],emotion_score=float(p.max()))
                for label,v in zip(self.labels,p): row['p_'+label]=float(v)
                if len(w)==80000:
                    ac=self.extractors['mas'](w); x=np.r_[e,[ac[c] for c in self.cols['mas']]]; q=float(self.predict('mas',x[None,:])[1]); row.update(stress_probability=q,stress_label='stress' if q>=self.threshold else 'no_stress')
                    ac=self.extractors['verbio'](w); seq.append(np.r_[e,[ac[c] for c in self.cols['verbio']]]); seq=seq[-5:]; padded=[seq[0]]*(5-len(seq))+seq; row['stress_level']=float(self.predict('verbio',np.array(padded)[None,:,:])[0])
                else: seq=[]
            else: seq=[]
            row['window_ms']=round((time.perf_counter()-t)*1000,2); rows.append(row); progress(10+90*(i+1)/n,f'Window {i+1}/{n}')
        return rows, np.mean(emotions,axis=0).tolist() if emotions else None, time.perf_counter()-start
