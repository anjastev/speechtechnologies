import tkinter as tk
from tkinter import ttk,filedialog,messagebox
from pathlib import Path
import threading,queue,tempfile,csv,datetime,json,time
import numpy as np
from engine import Engine,ROOT
class App:
    def __init__(self,root):
        self.root=root; root.title('Speech Analysis V2 | Research prototype'); root.geometry('1050x760'); self.q=queue.Queue(); self.cancel=threading.Event(); self.engine=None; self.rows=[]; self.busy=False; self.history=ROOT/'reports/v2/gui/history.jsonl'; self.history.parent.mkdir(parents=True,exist_ok=True)
        frame=ttk.Frame(root,padding=18); frame.pack(fill='both',expand=True); ttk.Label(frame,text='Speech Analysis V2',font=('Segoe UI',23,'bold')).pack(anchor='w'); ttk.Label(frame,text='Research prototype • not a medical or psychological diagnosis • scores are not calibrated confidence').pack(anchor='w',pady=6)
        bar=ttk.Frame(frame); bar.pack(fill='x',pady=8); self.buttons=[]
        for label,fn in [('Open audio',self.open),('Record 10 s',self.record),('Export CSV',self.export),('History',self.show_history)]:
            b=ttk.Button(bar,text=label,command=fn); b.pack(side='left',padx=4); self.buttons.append(b)
        ttk.Button(bar,text='Cancel',command=self.cancel.set).pack(side='left'); self.save_history=tk.BooleanVar(value=False); ttk.Checkbutton(bar,text='Save analysis history',variable=self.save_history).pack(side='left',padx=8)
        self.status=tk.StringVar(value='Ready'); ttk.Label(frame,textvariable=self.status).pack(anchor='w'); self.progress=ttk.Progressbar(frame,maximum=100); self.progress.pack(fill='x',pady=5); self.summary=tk.StringVar(value='Choose a recording to begin.'); ttk.Label(frame,textvariable=self.summary,wraplength=980,font=('Segoe UI',11)).pack(anchor='w',pady=8)
        self.canvas=tk.Canvas(frame,height=170,bg='white'); self.canvas.pack(fill='x'); cols=('time','emotion','score','stress','prob','level','ms'); self.table=ttk.Treeview(frame,columns=cols,show='headings',height=9)
        for c in cols: self.table.heading(c,text=c); self.table.column(c,width=125,anchor='center')
        self.table.pack(fill='both',expand=True); root.after(100,self.poll); root.protocol('WM_DELETE_WINDOW',self.close)
    def close(self):
        self.cancel.set(); self.root.destroy()
    def open(self):
        p=filedialog.askopenfilename(filetypes=[('Audio','*.wav *.mp3 *.flac *.ogg *.m4a'),('All','*.*')]);
        if p: self.start(p,False)
    def record(self): self.start(None,True)
    def start(self,path,record):
        if self.busy:return
        self.busy=True; self.cancel.clear(); self.rows=[]; self.table.delete(*self.table.get_children()); self.canvas.delete('all'); self.summary.set('Analyzing…'); self.progress['value']=0
        for b in self.buttons:b.state(['disabled'])
        def work():
            try:
                with tempfile.TemporaryDirectory() as tmp:
                    p=path
                    if record:
                        import sounddevice as sd, soundfile as sf
                        self.q.put(('progress',0,'Recording 10 seconds…')); audio=sd.rec(160000,samplerate=16000,channels=1,dtype='float32');
                        for _ in range(100):
                            if self.cancel.wait(.1): sd.stop(); raise InterruptedError('Cancelled')
                        sd.wait(); p=str(Path(tmp)/'mic.wav'); sf.write(p,audio,16000)
                    if self.cancel.is_set():raise InterruptedError('Cancelled')
                    if self.engine is None:self.engine=Engine(lambda v,s:self.q.put(('progress',v,s)))
                    result=self.engine.analyze(p,lambda v,s:self.q.put(('progress',v,s)),self.cancel); self.q.put(('done',result))
            except Exception as e:self.q.put(('error',str(e)))
        threading.Thread(target=work,daemon=True).start()
    def poll(self):
        try:
            while True:
                m=self.q.get_nowait()
                if m[0]=='progress':self.progress['value']=m[1]; self.status.set(f'{m[1]:.0f}% | {m[2]}')
                else:
                    self.busy=False
                    for b in self.buttons:b.state(['!disabled'])
                    if m[0]=='error':self.status.set(m[1]); self.summary.set('No result'); messagebox.showwarning('Analysis',m[1]); continue
                    self.rows,p,elapsed=m[1]; self.status.set(f'100% | Analysis {elapsed:.2f} s (excludes initial model load)'); self.progress['value']=100
                    self.summary.set('Mean window emotion scores: '+(' | '.join(f'{k}: {v:.1%}' for k,v in zip(self.engine.labels,p)) if p else 'No usable speech window'))
                    for r in self.rows:
                        fmt=lambda v:'—' if v is None else f'{v:.3f}'; self.table.insert('', 'end',values=(f"{r['start_sec']:.1f}–{r['end_sec']:.1f}",r['emotion'],fmt(r['emotion_score']),r['stress_label'],fmt(r['stress_probability']),fmt(r['stress_level']),r['window_ms']))
                    self.plot()
                    if self.save_history.get():
                        with self.history.open('a',encoding='utf-8') as f:f.write(json.dumps({'time':datetime.datetime.now().isoformat(),'rows':self.rows,'seconds':elapsed})+'\n')
        except queue.Empty:pass
        self.root.after(100,self.poll)
    def plot(self):
        c=self.canvas;c.delete('all'); w=max(c.winfo_width(),400); c.create_text(10,10,anchor='nw',text='Estimated stress level (GRU5), 0–1; gaps = unavailable'); c.create_line(40,30,40,145, w-20,145); prev=None; end=max(r['end_sec'] for r in self.rows)
        for r in self.rows:
            v=r['stress_level']; x=40+(w-60)*r['end_sec']/end
            if v is None:prev=None;continue
            y=145-115*v;c.create_oval(x-3,y-3,x+3,y+3,fill='#2563eb',outline='');
            if prev:c.create_line(*prev,x,y,fill='#2563eb',width=2)
            prev=(x,y)
        c.create_text(25,30,text='1');c.create_text(25,145,text='0');c.create_text(w-25,158,text=f'{end:.1f}s')
    def export(self):
        if not self.rows:messagebox.showinfo('Export','Analyze audio first.');return
        p=filedialog.asksaveasfilename(defaultextension='.csv',filetypes=[('CSV','*.csv')]);
        if p:
            with open(p,'w',newline='',encoding='utf-8-sig') as f:
                writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in self.rows for k in r)));writer.writeheader();writer.writerows(self.rows)
    def show_history(self):
        win=tk.Toplevel(self.root);win.title('Local history'); t=tk.Text(win,width=100,height=24);t.pack();t.insert('end',self.history.read_text(encoding='utf-8') if self.history.exists() else 'No saved history');t.config(state='disabled')
if __name__=='__main__':
    root=tk.Tk();App(root);root.mainloop()
