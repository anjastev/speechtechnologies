"""V2 research dashboard. Model inference remains in engine.py unchanged."""
from pathlib import Path
import csv
import datetime as dt
import json
import queue
import tempfile
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

ROOT = Path(__file__).resolve().parents[3]
C = dict(bg='#F3F5F9', white='#FFFFFF', ink='#18243A', muted='#66758C',
         line='#DFE5ED', navy='#142238', side='#1E304A', sidetext='#C1CCDC',
         purple='#6D52D5', purple_light='#F1EDFF', teal='#087E89',
         teal_light='#E5F5F4', orange='#B96516', orange_light='#FFF1E2',
         red='#B63B4A', green='#16816B', grid='#E8EDF3')
FONT = 'Segoe UI'
LABELS = ['angry', 'disgust', 'fearful', 'happy', 'neutral', 'sad']
COLORS = ['#CE576C', '#9F76CB', '#D49B45', '#388F79', '#7D91AA', '#5277C8']


def mean(values):
    valid = [float(v) for v in values if v is not None]
    return sum(valid) / len(valid) if valid else None


def fmt_percent(value):
    return '—' if value is None else f'{value:.1%}'


def fmt_score(value):
    return '—' if value is None else f'{value:.3f}'


def summarize(rows, scores, labels):
    """Descriptive summaries only; not additional model predictions."""
    pairs = list(zip(labels, scores)) if scores is not None else []
    top = max(pairs, key=lambda pair: pair[1]) if pairs else None
    valid_mas = [r for r in rows if r['stress_probability'] is not None]
    valid_gru = [r for r in rows if r['stress_level'] is not None]
    return dict(top=top, pairs=pairs,
                mas=mean(r['stress_probability'] for r in valid_mas),
                mas_count=len(valid_mas),
                stress_count=sum(r['stress_label'] == 'stress' for r in valid_mas),
                gru=mean(r['stress_level'] for r in valid_gru),
                gru_count=len(valid_gru),
                emotion_count=sum(r['emotion_score'] is not None for r in rows))


class App:
    def __init__(self, root):
        self.root = root
        root.title('Speech Analysis V2 | Research dashboard')
        width = min(1360, max(960, root.winfo_screenwidth() - 90))
        height = min(880, max(660, root.winfo_screenheight() - 110))
        root.geometry(f'{width}x{height}')
        root.minsize(940, 640)
        root.configure(bg=C['bg'])
        self.q = queue.Queue()
        self.cancel = threading.Event()
        self.engine = None
        self.rows = []
        self.scores = None
        self.labels = LABELS[:]
        self.busy = False
        self.history = ROOT / 'reports/v2/gui/history.jsonl'
        self.save_history = tk.BooleanVar(value=False)
        self.status = tk.StringVar(value='Ready')
        self.progress_value = tk.DoubleVar(value=0)
        self.progress_text = tk.StringVar(value='0%')
        self.source = tk.StringVar(value='No audio selected')
        self.detail = tk.StringVar(value='Select a file or record your voice.')
        self.configure_styles()
        self.build()
        self.refresh_results()
        root.after(100, self.poll)
        root.protocol('WM_DELETE_WINDOW', self.close)

    def configure_styles(self):
        s = ttk.Style(self.root)
        s.theme_use('clam')
        s.configure('Dashboard.Treeview', background=C['white'], fieldbackground=C['white'],
                    foreground=C['ink'], rowheight=29, font=(FONT, 10), borderwidth=0)
        s.configure('Dashboard.Treeview.Heading', background='#EAF0F7', foreground=C['muted'],
                    font=(FONT, 9, 'bold'), padding=(6, 9), relief='flat', borderwidth=0)
        s.map('Dashboard.Treeview', background=[('selected', '#E1DCFA')],
              foreground=[('selected', C['ink'])])
        s.map('Dashboard.Treeview.Heading', background=[('active', '#EAF0F7')])
        s.configure('Side.Horizontal.TProgressbar', troughcolor='#34465F',
                    background='#A795FC', bordercolor='#34465F', lightcolor='#A795FC',
                    darkcolor='#A795FC', thickness=7)
        s.configure('Vertical.TScrollbar', arrowsize=12)
        s.configure('Horizontal.TScrollbar', arrowsize=12)

    def label(self, parent, text='', size=10, color=None, bold=False, bg=None, **kw):
        return tk.Label(parent, text=text, font=(FONT, size, 'bold' if bold else 'normal'),
                        fg=color or C['ink'], bg=bg or parent.cget('bg'), **kw)

    def button(self, parent, text, command, bg, fg, active, **kw):
        return tk.Button(parent, text=text, command=command, bg=bg, fg=fg,
                         activebackground=active, activeforeground=fg,
                         disabledforeground='#8F9CB2', font=(FONT, 10, 'bold'),
                         bd=0, relief='flat', highlightthickness=0, padx=14,
                         pady=10, cursor='hand2', anchor='w', **kw)

    def panel(self, parent, **kw):
        return tk.Frame(parent, bg=C['white'], highlightbackground=C['line'],
                        highlightthickness=1, bd=0, **kw)

    def build(self):
        root = self.root
        root.grid_columnconfigure(1, weight=1)
        root.grid_rowconfigure(0, weight=1)
        side = tk.Frame(root, bg=C['navy'], width=242)
        side.grid(row=0, column=0, sticky='ns'); side.grid_propagate(False)
        side.grid_columnconfigure(0, weight=1); side.grid_rowconfigure(2, weight=1)
        brand = tk.Frame(side, bg=C['navy'], padx=19, pady=13)
        brand.grid(row=0, column=0, sticky='ew')
        self.label(brand, 'SPEECH ANALYSIS', 10, '#B5A6FF', True).pack(anchor='w')
        self.label(brand, 'Research\nDashboard', 22, C['white'], True, justify='left').pack(anchor='w', pady=(5, 0))
        self.label(brand, 'Version 2  /  WavLM', 10, C['sidetext']).pack(anchor='w', pady=(7, 0))
        control = tk.Frame(side, bg=C['navy'], padx=17)
        control.grid(row=1, column=0, sticky='ew')
        self.label(control, 'AUDIO INPUT', 9, C['sidetext'], True).pack(anchor='w', pady=(0, 8))
        self.open_btn = self.button(control, 'Open audio file', self.open, C['purple'], C['white'], '#5944B9')
        self.open_btn.pack(fill='x', pady=(0, 8))
        self.record_btn = self.button(control, 'Record microphone · 10 s', self.record, C['side'], C['white'], '#2D4464')
        self.record_btn.pack(fill='x')
        src = tk.Frame(control, bg=C['side'], padx=12, pady=8)
        src.pack(fill='x', pady=(13, 0))
        self.label(src, 'CURRENT SOURCE', 8, C['sidetext'], True).pack(anchor='w')
        self.label(src, size=10, color=C['white'], bold=True, textvariable=self.source, wraplength=180, justify='left').pack(anchor='w', pady=(5, 0))
        self.label(src, '1–120 s  •  mono / 16 kHz', 8, C['sidetext']).pack(anchor='w', pady=(5, 0))
        self.label(control, 'ANALYSIS STATUS', 9, C['sidetext'], True).pack(anchor='w', pady=(13, 6))
        status_row = tk.Frame(control, bg=C['navy']); status_row.pack(fill='x')
        self.status_label = self.label(status_row, size=10, color=C['white'], bold=True, textvariable=self.status, wraplength=140, justify='left')
        self.status_label.pack(side='left', anchor='w')
        self.label(status_row, size=10, color='#B5A6FF', bold=True, textvariable=self.progress_text).pack(side='right')
        ttk.Progressbar(control, style='Side.Horizontal.TProgressbar', variable=self.progress_value, maximum=100).pack(fill='x', pady=8)
        self.cancel_btn = self.button(control, 'Cancel analysis', self.request_cancel, C['side'], C['white'], '#2D4464', state='disabled')
        self.cancel_btn.pack(fill='x')
        lower = tk.Frame(side, bg=C['navy'], padx=17, pady=12)
        lower.grid(row=3, column=0, sticky='sew')
        tk.Frame(lower, bg='#34465F', height=1).pack(fill='x', pady=(0, 13))
        self.label(lower, 'RESULTS & PRIVACY', 9, C['sidetext'], True).pack(anchor='w', pady=(0, 8))
        self.export_btn = self.button(lower, 'Export results · CSV', self.export, C['side'], C['white'], '#2D4464', state='disabled')
        self.export_btn.pack(fill='x', pady=(0, 6))
        self.history_btn = self.button(lower, 'View local history', self.show_history, C['side'], C['white'], '#2D4464')
        self.history_btn.pack(fill='x', pady=(0, 6))
        self.save_check = tk.Checkbutton(lower, text='Save analysis history', variable=self.save_history,
                        font=(FONT, 9), bg=C['navy'], fg=C['sidetext'], activebackground=C['navy'],
                        activeforeground=C['white'], selectcolor=C['side'], highlightthickness=0, anchor='w')
        self.save_check.pack(fill='x')
        self.label(lower, 'History is optional. Recorded audio is\nnot retained by this application.', 8, C['sidetext'], justify='left').pack(anchor='w', pady=(5, 0))

        main = tk.Frame(root, bg=C['bg'], padx=19, pady=14)
        main.grid(row=0, column=1, sticky='nsew')
        main.grid_columnconfigure(0, weight=1); main.grid_rowconfigure(3, weight=1)
        header = tk.Frame(main, bg=C['bg']); header.grid(row=0, column=0, sticky='ew', pady=(0, 10))
        self.label(header, 'Speech analysis overview', 23, bold=True).pack(anchor='w')
        self.label(header, 'Emotion recognition  /  binary stress  /  temporal stress regression', 10, C['muted']).pack(anchor='w', pady=(2, 0))
        self.label(header, size=10, color=C['teal'], textvariable=self.detail, justify='left', anchor='w', wraplength=720).pack(fill='x', pady=(5, 0))
        cards = tk.Frame(main, bg=C['bg']); cards.grid(row=1, column=0, sticky='ew', pady=(0, 10))
        for i in range(3): cards.grid_columnconfigure(i, weight=1, uniform='card')
        self.kpi = {}
        for i, (key, title, model, color, light) in enumerate([
            ('emotion', 'DOMINANT EMOTION', 'CREMA-D + RAVDESS', C['purple'], C['purple_light']),
            ('mas', 'MEAN STRESS PROBABILITY', 'MAS · ensemble', C['teal'], C['teal_light']),
            ('gru', 'MEAN STRESS SCORE', 'VerBIO · GRU5', C['orange'], C['orange_light'])]):
            card = self.panel(cards, padx=12, pady=10)
            card.grid(row=0, column=i, sticky='nsew', padx=(0, 8 if i < 2 else 0))
            self.label(card, title, 9, color, True).pack(anchor='w')
            value = self.label(card, '—', 24, bold=True); value.pack(anchor='w', pady=(3, 0))
            meta = self.label(card, 'Awaiting analysis', 9, C['muted'], anchor='w', justify='left'); meta.pack(fill='x')
            tag = self.label(card, model, 8, color, True, bg=light, padx=6, pady=3); tag.pack(anchor='w', pady=(7, 0))
            card.bind('<Configure>', lambda e, m=meta: m.config(wraplength=max(80, e.width-26)))
            self.kpi[key] = (value, meta)
        charts = tk.Frame(main, bg=C['bg']); charts.grid(row=2, column=0, sticky='ew', pady=(0, 10))
        charts.grid_columnconfigure(0, weight=1, uniform='chart'); charts.grid_columnconfigure(1, weight=1, uniform='chart')
        emotion_panel = self.panel(charts, padx=12, pady=10)
        emotion_panel.grid(row=0, column=0, sticky='nsew', padx=(0, 8))
        self.label(emotion_panel, 'Emotion distribution', 13, bold=True).pack(anchor='w')
        self.label(emotion_panel, 'Mean model scores · six emotion classes', 9, C['muted']).pack(anchor='w', pady=(2, 0))
        self.emotion_canvas = tk.Canvas(emotion_panel, bg=C['white'], height=157, width=1, bd=0, highlightthickness=0)
        self.emotion_canvas.pack(fill='x', pady=(5, 0)); self.emotion_canvas.bind('<Configure>', lambda e: self.draw_emotions())
        stress_panel = self.panel(charts, padx=12, pady=10)
        stress_panel.grid(row=0, column=1, sticky='nsew')
        self.label(stress_panel, 'Stress over time', 13, bold=True).pack(anchor='w')
        legend = tk.Frame(stress_panel, bg=C['white']); legend.pack(fill='x', pady=(2, 0))
        self.label(legend, '● MAS probability', 9, C['teal']).pack(side='left', padx=(0, 12))
        self.label(legend, '● VerBIO score', 9, C['orange']).pack(side='left')
        self.stress_canvas = tk.Canvas(stress_panel, bg=C['white'], height=157, width=1, bd=0, highlightthickness=0)
        self.stress_canvas.pack(fill='x', pady=(5, 0)); self.stress_canvas.bind('<Configure>', lambda e: self.draw_stress())
        results = self.panel(main, padx=11, pady=10); results.grid(row=3, column=0, sticky='nsew')
        results.grid_columnconfigure(0, weight=1); results.grid_rowconfigure(1, weight=1)
        result_header = tk.Frame(results, bg=C['white']); result_header.grid(row=0, column=0, columnspan=2, sticky='ew', pady=(0, 8))
        self.label(result_header, 'Window-by-window results', 13, bold=True).pack(side='left')
        self.window_label = self.label(result_header, 'No results', 9, C['muted']); self.window_label.pack(side='right')
        self.columns = ('time', 'emotion', 'score', 'stress', 'prob', 'level', 'ms')
        self.table = ttk.Treeview(results, columns=self.columns, show='headings', height=4, style='Dashboard.Treeview')
        names = ('Time (s)', 'Emotion', 'Emotion score', 'MAS label', 'MAS P(stress)', 'VerBIO score', 'Time (ms)')
        for c, name, wid in zip(self.columns, names, [83, 86, 105, 90, 105, 100, 84]):
            self.table.heading(c, text=name); self.table.column(c, width=wid, minwidth=70, anchor='center', stretch=True)
        self.table.tag_configure('even', background='#F5F8FC'); self.table.tag_configure('odd', background=C['white'])
        self.table.grid(row=1, column=0, sticky='nsew')
        v = ttk.Scrollbar(results, orient='vertical', command=self.table.yview); v.grid(row=1, column=1, sticky='ns')
        h = ttk.Scrollbar(results, orient='horizontal', command=self.table.xview); h.grid(row=2, column=0, sticky='ew')
        self.table.configure(yscrollcommand=v.set, xscrollcommand=h.set)
        footer = self.label(main, 'Research prototype • scores are not calibrated confidence or a diagnosis • stress uses complete 5 s windows.', 9, C['muted'], wraplength=680, justify='left', anchor='w')
        footer.grid(row=4, column=0, sticky='ew', pady=(7, 0))
        main.bind('<Configure>', lambda e: footer.config(wraplength=max(100, e.width-40)))

    def open(self):
        p = filedialog.askopenfilename(parent=self.root, title='Select audio', filetypes=[('Audio files', '*.wav *.mp3 *.flac *.ogg *.m4a'), ('All files', '*.*')])
        if p: self.start(p, False)

    def record(self):
        self.start(None, True)

    def set_progress(self, value, text):
        value = min(100, max(0, float(value)))
        self.progress_value.set(value); self.progress_text.set(f'{value:.0f}%'); self.status.set(text)

    def set_busy(self, busy):
        self.busy = busy
        for b in (self.open_btn, self.record_btn, self.history_btn, self.save_check):
            b.config(state='disabled' if busy else 'normal')
        self.export_btn.config(state='normal' if self.rows and not busy else 'disabled')
        self.cancel_btn.config(state='normal' if busy else 'disabled')

    def request_cancel(self):
        self.cancel.set(); self.status.set('Cancelling…'); self.cancel_btn.config(state='disabled')

    def start(self, path, record):
        if self.busy: return
        self.cancel.clear(); self.rows = []; self.scores = None; self.set_busy(True)
        self.source.set('Microphone recording' if record else Path(path).name)
        self.detail.set('Preparing audio and models…')
        self.set_progress(0, 'Recording…' if record else 'Preparing…'); self.refresh_results()
        save = self.save_history.get()
        def work():
            try:
                with tempfile.TemporaryDirectory() as tmp:
                    p = path
                    if record:
                        import sounddevice as sd
                        import soundfile as sf
                        self.q.put(('progress', 0, 'Recording 10 s…'))
                        try:
                            audio = sd.rec(160000, samplerate=16000, channels=1, dtype='float32')
                            for i in range(100):
                                if self.cancel.wait(.1): raise InterruptedError('Cancelled')
                                if (i + 1) % 10 == 0:
                                    self.q.put(('progress', (i+1)/10, f'Recording {int((i+1)/10)}/10 s'))
                            sd.wait()
                        finally:
                            sd.stop()
                        p = str(Path(tmp)/'mic.wav'); sf.write(p, audio, 16000)
                    if self.cancel.is_set(): raise InterruptedError('Cancelled')
                    if self.engine is None:
                        self.q.put(('progress', 10 if record else 0, 'Loading dependencies…'))
                        from engine import Engine
                        # The engine's original percentages are mapped to 10–100 after recording.
                        def load_progress(v, s):
                            self.q.put(('progress', 10 + .9*v if record else v, s))
                        self.engine = Engine(load_progress)
                    if self.cancel.is_set(): raise InterruptedError('Cancelled')
                    def analysis_progress(v, s): self.q.put(('progress', 10+.9*v if record else v, s))
                    result = self.engine.analyze(p, analysis_progress, self.cancel)
                    if self.cancel.is_set(): raise InterruptedError('Cancelled')
                    self.q.put(('done', result, save))
            except InterruptedError:
                self.q.put(('cancelled',))
            except Exception as e:
                self.q.put(('error', f'{type(e).__name__}: {e}'))
        threading.Thread(target=work, daemon=True).start()

    def poll(self):
        try:
            while True:
                m = self.q.get_nowait(); kind = m[0]
                if kind == 'progress':
                    if not self.cancel.is_set(): self.set_progress(m[1], m[2])
                elif kind == 'done':
                    self.rows, self.scores, elapsed = m[1]
                    self.labels = list(self.engine.labels)
                    self.set_busy(False); self.set_progress(100, 'Completed')
                    self.detail.set(f'Analysis complete  •  {elapsed:.2f} s processing time (excludes initial model load)')
                    self.refresh_results()
                    if m[2]:
                        try:
                            self.history.parent.mkdir(parents=True, exist_ok=True)
                            with self.history.open('a', encoding='utf-8') as f:
                                f.write(json.dumps({'time': dt.datetime.now().isoformat(), 'rows': self.rows, 'seconds': elapsed})+'\n')
                        except OSError as e: messagebox.showwarning('History not saved', str(e), parent=self.root)
                elif kind == 'cancelled':
                    self.set_busy(False); self.set_progress(0, 'Cancelled'); self.detail.set('Analysis cancelled. Select another audio file or record again.')
                elif kind == 'error':
                    self.set_busy(False); self.set_progress(0, 'Analysis failed'); self.detail.set('No result. Check the error and try again.')
                    messagebox.showwarning('Analysis error', m[1], parent=self.root)
        except queue.Empty:
            pass
        finally:
            self.root.after(100, self.poll)

    def refresh_results(self):
        s = summarize(self.rows, self.scores, self.labels)
        top = s['top']
        self.kpi['emotion'][0].config(text=top[0].capitalize() if top else '—')
        self.kpi['emotion'][1].config(text=f'{top[1]:.1%} mean score · {s["emotion_count"]} windows' if top else 'No usable emotion result')
        self.kpi['mas'][0].config(text=fmt_percent(s['mas']))
        self.kpi['mas'][1].config(text=f'{s["stress_count"]}/{s["mas_count"]} stress-labeled windows' if s['mas_count'] else 'No complete usable 5 s windows')
        self.kpi['gru'][0].config(text=fmt_score(s['gru']))
        self.kpi['gru'][1].config(text=f'0–1 scale · {s["gru_count"]} windows' if s['gru_count'] else 'No complete usable 5 s windows')
        self.table.delete(*self.table.get_children())
        for i, r in enumerate(self.rows):
            self.table.insert('', 'end', values=(f"{r['start_sec']:.1f}–{r['end_sec']:.1f}", r['emotion'].capitalize() if r['emotion'] else '—', fmt_percent(r['emotion_score']), {'no_stress':'No stress', 'stress':'Stress'}.get(r['stress_label'], '—'), fmt_percent(r['stress_probability']), fmt_score(r['stress_level']), f"{r['window_ms']:.1f}"), tags=('even' if i % 2 == 0 else 'odd',))
        self.window_label.config(text=f'{len(self.rows)} windows · {self.rows[-1]["end_sec"]:.1f} s audio' if self.rows else 'No results')
        self.draw_emotions(); self.draw_stress()

    def draw_emotions(self):
        c = self.emotion_canvas; c.delete('all'); w = c.winfo_width(); h = c.winfo_height()
        if w < 20 or h < 20: return
        values = dict(zip(self.labels, self.scores)) if self.scores is not None else {}
        start = 65; end = max(start+15, w-51); step = (h-7)/6
        for i, label in enumerate(self.labels):
            y = 5+(i+.5)*step; v = values.get(label)
            c.create_text(0, y, anchor='w', text=label.capitalize(), fill=C['ink'], font=(FONT,9))
            c.create_rectangle(start,y-5,end,y+5,fill='#EDF0F5',outline='')
            if v is not None:
                col = COLORS[LABELS.index(label)] if label in LABELS else C['purple']
                c.create_rectangle(start,y-5,start+(end-start)*max(0,min(1,v)),y+5,fill=col,outline='')
            c.create_text(w-2,y,anchor='e',text=fmt_percent(v),fill=C['ink'] if v is not None else C['muted'],font=(FONT,9,'bold'))

    def draw_stress(self):
        c = self.stress_canvas; c.delete('all'); w=c.winfo_width(); h=c.winfo_height()
        if w < 50 or h < 50: return
        left, right, top, bottom=31,w-15,10,h-25
        for value in (0, .25, .5, .75, 1):
            y=bottom-(bottom-top)*value
            c.create_line(left,y,right,y,fill=C['grid'])
            c.create_text(left-5,y,anchor='e',text=f'{value:g}',font=(FONT,8),fill=C['muted'])
        end = max((r['end_sec'] for r in self.rows),default=0)
        if not end or all(r['stress_probability'] is None and r['stress_level'] is None for r in self.rows):
            c.create_rectangle(left+6,top+20,right-6,bottom-20,fill=C['white'],outline='')
            c.create_text((left+right)/2,(top+bottom)/2,text='No stress windows yet' if not self.rows else 'No complete usable 5 s windows',fill=C['muted'],font=(FONT,10),width=max(50,right-left-15))
        if not end: return
        ticks=min(4,max(1,int(end/5)))
        for i in range(ticks+1):
            t=end*i/ticks; x=left+(right-left)*t/end
            c.create_text(x,bottom+12,text=f'{t:g}s',fill=C['muted'],font=(FONT,8))
        for key,color in [('stress_probability',C['teal']),('stress_level',C['orange'])]:
            prev=None
            for r in self.rows:
                v=r[key]
                if v is None: prev=None; continue
                x=left+(right-left)*r['end_sec']/end; y=bottom-(bottom-top)*max(0,min(1,v))
                if prev: c.create_line(*prev,x,y,fill=color,width=2)
                c.create_oval(x-3,y-3,x+3,y+3,fill=color,outline=C['white']); prev=(x,y)

    def export(self):
        if not self.rows: return
        p=filedialog.asksaveasfilename(parent=self.root, title='Export window results', defaultextension='.csv', filetypes=[('CSV','*.csv')], initialfile='speech_analysis_v2.csv')
        if not p: return
        try:
            with open(p,'w',newline='',encoding='utf-8-sig') as f:
                writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in self.rows for k in r)))
                writer.writeheader(); writer.writerows(self.rows)
            self.detail.set(f'CSV exported  •  {Path(p).name}')
        except OSError as e: messagebox.showerror('Export failed',str(e),parent=self.root)

    def show_history(self):
        win=tk.Toplevel(self.root); win.title('Local analysis history'); win.geometry('820x500'); win.configure(bg=C['bg'])
        outer=tk.Frame(win,bg=C['bg'],padx=18,pady=16); outer.pack(fill='both',expand=True)
        self.label(outer,'Saved analysis history',20,bold=True).pack(anchor='w')
        self.label(outer,'Only analyses saved with the history checkbox enabled appear here.',10,C['muted']).pack(anchor='w',pady=(4,12))
        body=tk.Frame(outer,bg=C['white']); body.pack(fill='both',expand=True)
        scroll=ttk.Scrollbar(body); scroll.pack(side='right',fill='y')
        t=tk.Text(body,bg=C['white'],fg=C['ink'],font=(FONT,10),wrap='word',padx=12,pady=12,relief='flat',yscrollcommand=scroll.set); t.pack(fill='both',expand=True)
        scroll.config(command=t.yview)
        try:
            lines=self.history.read_text(encoding='utf-8').splitlines() if self.history.exists() else []
            if not lines: t.insert('end','No saved analyses yet.')
            for line in reversed(lines):
                try:
                    record=json.loads(line); rows=record['rows']; scores=[mean(r.get('p_'+k) for r in rows) for k in LABELS]
                    s=summarize(rows,scores if all(v is not None for v in scores) else None,LABELS)
                    top=s['top']; label=top[0].capitalize() if top else 'Unavailable'
                    t.insert('end',f"{record.get('time','')}  |  {len(rows)} windows\nEmotion: {label}   •   MAS: {fmt_percent(s['mas'])}   •   VerBIO: {fmt_score(s['gru'])}\nProcessing: {record.get('seconds','—')} s\n\n")
                except (ValueError,KeyError,TypeError): t.insert('end','Unreadable history entry\n\n')
        except OSError as e: t.insert('end',str(e))
        t.config(state='disabled')

    def close(self):
        self.cancel.set(); self.root.destroy()


if __name__ == '__main__':
    root=tk.Tk(); App(root); root.mainloop()
