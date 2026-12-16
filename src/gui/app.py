import sys
import json
import threading
from pathlib import Path

import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np
import sounddevice as sd
from scipy.io.wavfile import write
import joblib


# ============================================================
# PROJECT PATHS AND IMPORTS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

# Make project root available for imports when running:
# python src/gui/app.py
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.gui.audio_features import extract_audio_features
from src.gui.emotion_inference import EmotionInference


# ============================================================
# CONFIGURATION
# ============================================================

SAMPLE_RATE = 16000
RECORD_SECONDS = 7
MIN_AUDIO_SECONDS = 5

AUDIO_DIR = ROOT / "data" / "processed" / "GUI"
AUDIO_DIR.mkdir(parents=True, exist_ok=True)

MAS_MODEL_PATH = (
    ROOT / "models" / "mas" / "phase7" / "random_forest.joblib"
)

MAS_METADATA_PATH = (
    ROOT / "models" / "mas" / "phase7"
    / "random_forest_metadata.json"
)

VERBIO_MODEL_PATH = (
    ROOT / "models" / "verbio" / "regression"
    / "randomforestregressor.joblib"
)


# ============================================================
# COLORS
# ============================================================

BG = "#F4F5F9"
CARD_BG = "#FFFFFF"
PURPLE = "#7655D9"
PURPLE_LIGHT = "#EEE9FC"
GREEN = "#239B72"
GREEN_LIGHT = "#E6F5EF"
ORANGE = "#E58A35"
ORANGE_LIGHT = "#FFF1E3"
DARK = "#25263A"
MUTED = "#77798B"
BORDER = "#E7E7EF"
RED = "#D9534F"


# ============================================================
# MAIN APPLICATION
# ============================================================

class SpeechAnalysisApp:

    def __init__(self, root):

        self.root = root
        self.root.title("Speech Analysis System")
        self.root.geometry("1100x820")
        self.root.minsize(950, 720)
        self.root.configure(bg=BG)

        self.audio_path = None
        self.is_recording = False
        self.is_analyzing = False

        # Models are loaded only when needed.
        self.mas_model = None
        self.mas_metadata = None
        self.verbio_bundle = None
        self.emotion_engine = None

        self.setup_styles()
        self.build_interface()

    # ========================================================
    # STYLES
    # ========================================================

    def setup_styles(self):

        style = ttk.Style()

        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

        style.configure(
            "Custom.Horizontal.TProgressbar",
            troughcolor="#E8E6F0",
            background=PURPLE,
            bordercolor="#E8E6F0",
            lightcolor=PURPLE,
            darkcolor=PURPLE
        )

    # ========================================================
    # GUI LAYOUT
    # ========================================================

    def build_interface(self):

        # Main container
        main = tk.Frame(
            self.root,
            bg=BG,
            padx=35,
            pady=25
        )
        main.pack(fill="both", expand=True)

        # Header
        header = tk.Frame(main, bg=BG)
        header.pack(fill="x", pady=(0, 20))

        tk.Label(
            header,
            text="Speech Analysis System",
            font=("Segoe UI", 25, "bold"),
            bg=BG,
            fg=DARK
        ).pack(anchor="w")

        tk.Label(
            header,
            text=(
                "Multimodal speech analysis using "
                "emotion and stress recognition models"
            ),
            font=("Segoe UI", 11),
            bg=BG,
            fg=MUTED
        ).pack(anchor="w", pady=(5, 0))

        # Audio section
        self.build_audio_section(main)

        # Analysis button
        self.analyze_button = tk.Button(
            main,
            text="START SPEECH ANALYSIS",
            font=("Segoe UI", 11, "bold"),
            bg=PURPLE,
            fg="white",
            activebackground="#6241C5",
            activeforeground="white",
            relief="flat",
            bd=0,
            cursor="hand2",
            height=2,
            command=self.start_analysis
        )
        self.analyze_button.pack(fill="x", pady=(15, 15))

        # Progress bar
        self.progress = ttk.Progressbar(
            main,
            mode="indeterminate",
            style="Custom.Horizontal.TProgressbar"
        )
        self.progress.pack(fill="x", pady=(0, 10))

        # Status
        self.status_label = tk.Label(
            main,
            text="Ready. Record or upload an audio file.",
            font=("Segoe UI", 10),
            bg=BG,
            fg=MUTED
        )
        self.status_label.pack(anchor="w", pady=(0, 15))

        # Results heading
        tk.Label(
            main,
            text="Analysis Results",
            font=("Segoe UI", 17, "bold"),
            bg=BG,
            fg=DARK
        ).pack(anchor="w", pady=(0, 12))

        # Result cards
        results_frame = tk.Frame(main, bg=BG)
        results_frame.pack(fill="both", expand=True)

        results_frame.columnconfigure(0, weight=1)
        results_frame.columnconfigure(1, weight=1)
        results_frame.columnconfigure(2, weight=1)

        self.emotion_result = self.create_result_card(
            results_frame,
            column=0,
            title="EMOTION RECOGNITION",
            subtitle="WavLM + MLP",
            color=PURPLE,
            light_color=PURPLE_LIGHT,
            initial_text="Waiting for analysis..."
        )

        self.mas_result = self.create_result_card(
            results_frame,
            column=1,
            title="STRESS RECOGNITION",
            subtitle="MAS - Classification",
            color=GREEN,
            light_color=GREEN_LIGHT,
            initial_text="Waiting for analysis..."
        )

        self.verbio_result = self.create_result_card(
            results_frame,
            column=2,
            title="STRESS RECOGNITION",
            subtitle="VerBIO - Regression",
            color=ORANGE,
            light_color=ORANGE_LIGHT,
            initial_text="Waiting for analysis..."
        )

        # Footer
        tk.Label(
            main,
            text="Speech Technologies Project",
            font=("Segoe UI", 9),
            bg=BG,
            fg=MUTED
        ).pack(anchor="center", pady=(15, 0))

    # ========================================================
    # AUDIO SECTION
    # ========================================================

    def build_audio_section(self, parent):

        section = tk.Frame(
            parent,
            bg=CARD_BG,
            highlightbackground=BORDER,
            highlightthickness=1,
            padx=20,
            pady=18
        )
        section.pack(fill="x")

        tk.Label(
            section,
            text="Audio Input",
            font=("Segoe UI", 14, "bold"),
            bg=CARD_BG,
            fg=DARK
        ).pack(anchor="w")

        tk.Label(
            section,
            text="Record a new sample or upload an existing WAV file.",
            font=("Segoe UI", 10),
            bg=CARD_BG,
            fg=MUTED
        ).pack(anchor="w", pady=(4, 15))

        buttons = tk.Frame(section, bg=CARD_BG)
        buttons.pack(fill="x")

        self.record_button = tk.Button(
            buttons,
            text=f"●  RECORD ({RECORD_SECONDS} SEC)",
            font=("Segoe UI", 10, "bold"),
            bg=PURPLE_LIGHT,
            fg=PURPLE,
            activebackground="#DDD3F8",
            relief="flat",
            bd=0,
            cursor="hand2",
            padx=15,
            pady=11,
            command=self.record_audio
        )
        self.record_button.pack(side="left", padx=(0, 10))

        upload_button = tk.Button(
            buttons,
            text="↑  UPLOAD WAV",
            font=("Segoe UI", 10, "bold"),
            bg="#F0F0F5",
            fg=DARK,
            activebackground="#E3E3EB",
            relief="flat",
            bd=0,
            cursor="hand2",
            padx=15,
            pady=11,
            command=self.upload_audio
        )
        upload_button.pack(side="left")

        self.audio_file_label = tk.Label(
            section,
            text="No audio selected",
            font=("Segoe UI", 9),
            bg=CARD_BG,
            fg=MUTED
        )
        self.audio_file_label.pack(anchor="w", pady=(15, 0))

    # ========================================================
    # RESULT CARDS
    # ========================================================

    def create_result_card(
        self,
        parent,
        column,
        title,
        subtitle,
        color,
        light_color,
        initial_text
    ):

        card = tk.Frame(
            parent,
            bg=CARD_BG,
            highlightbackground=BORDER,
            highlightthickness=1,
            padx=15,
            pady=15
        )

        card.grid(
            row=0,
            column=column,
            sticky="nsew",
            padx=6
        )

        tk.Frame(
            card,
            bg=color,
            height=5
        ).pack(fill="x", pady=(0, 12))

        tk.Label(
            card,
            text=title,
            font=("Segoe UI", 10, "bold"),
            bg=CARD_BG,
            fg=color
        ).pack(anchor="w")

        tk.Label(
            card,
            text=subtitle,
            font=("Segoe UI", 9),
            bg=CARD_BG,
            fg=MUTED
        ).pack(anchor="w", pady=(4, 12))

        result_label = tk.Label(
            card,
            text=initial_text,
            font=("Segoe UI", 9),
            bg=light_color,
            fg=MUTED,
            justify="left",
            anchor="nw",
            wraplength=280,
            padx=10,
            pady=12
        )

        result_label.pack(
            fill="both",
            expand=True
        )

        return result_label

    # ========================================================
    # AUDIO RECORDING
    # ========================================================

    def record_audio(self):

        if self.is_recording or self.is_analyzing:
            return

        self.is_recording = True

        self.record_button.config(state="disabled")
        self.analyze_button.config(state="disabled")

        self.status_label.config(
            text=f"Recording for {RECORD_SECONDS} seconds...",
            fg=PURPLE
        )

        threading.Thread(
            target=self.recording_worker,
            daemon=True
        ).start()

    def recording_worker(self):

        try:

            recording = sd.rec(
                int(RECORD_SECONDS * SAMPLE_RATE),
                samplerate=SAMPLE_RATE,
                channels=1,
                dtype="int16"
            )

            sd.wait()

            output_path = AUDIO_DIR / "gui_recording.wav"

            write(
                str(output_path),
                SAMPLE_RATE,
                recording
            )

            self.root.after(
                0,
                lambda: self.recording_finished(output_path)
            )

        except Exception as error:

            error_message = str(error)

            self.root.after(
                0,
                lambda: self.recording_failed(error_message)
            )

    def recording_finished(self, output_path):

        self.audio_path = Path(output_path)
        self.is_recording = False

        self.audio_file_label.config(
            text=f"Selected: {self.audio_path.name}",
            fg=GREEN
        )

        self.status_label.config(
            text="Recording completed successfully.",
            fg=GREEN
        )

        self.record_button.config(state="normal")
        self.analyze_button.config(state="normal")

    def recording_failed(self, error):

        self.is_recording = False

        self.record_button.config(state="normal")
        self.analyze_button.config(state="normal")

        self.status_label.config(
            text="Recording failed.",
            fg=RED
        )

        messagebox.showerror(
            "Recording Error",
            error
        )

    # ========================================================
    # AUDIO UPLOAD
    # ========================================================

    def upload_audio(self):

        if self.is_analyzing or self.is_recording:
            return

        selected_file = filedialog.askopenfilename(
            title="Select audio file",
            filetypes=[
                ("WAV audio files", "*.wav"),
                ("All files", "*.*")
            ]
        )

        if not selected_file:
            return

        self.audio_path = Path(selected_file)

        self.audio_file_label.config(
            text=f"Selected: {self.audio_path.name}",
            fg=GREEN
        )

        self.status_label.config(
            text="Audio file loaded successfully.",
            fg=GREEN
        )

        self.analyze_button.config(state="normal")

    # ========================================================
    # MODEL LOADING
    # ========================================================

    def load_models(self):

        if self.mas_model is None:

            if not MAS_MODEL_PATH.exists():
                raise FileNotFoundError(
                    f"MAS model not found:\n{MAS_MODEL_PATH}"
                )

            if not MAS_METADATA_PATH.exists():
                raise FileNotFoundError(
                    f"MAS metadata not found:\n{MAS_METADATA_PATH}"
                )

            with open(
                MAS_METADATA_PATH,
                "r",
                encoding="utf-8"
            ) as file:
                self.mas_metadata = json.load(file)

            self.mas_model = joblib.load(MAS_MODEL_PATH)

        if self.verbio_bundle is None:

            if not VERBIO_MODEL_PATH.exists():
                raise FileNotFoundError(
                    f"VerBIO model not found:\n{VERBIO_MODEL_PATH}"
                )

            self.verbio_bundle = joblib.load(
                VERBIO_MODEL_PATH
            )

        if self.emotion_engine is None:
            self.emotion_engine = EmotionInference()

        mas_columns = self.mas_metadata["feature_columns"]
        verbio_columns = self.verbio_bundle["feature_columns"]

        if list(mas_columns) != list(verbio_columns):
            raise ValueError(
                "MAS and VerBIO feature columns do not match."
            )

    # ========================================================
    # START ANALYSIS
    # ========================================================

    def start_analysis(self):

        if self.is_analyzing or self.is_recording:
            return

        if self.audio_path is None:
            messagebox.showwarning(
                "Audio Required",
                "Please record or upload an audio file first."
            )
            return

        if not self.audio_path.exists():
            messagebox.showerror(
                "File Not Found",
                "The selected audio file no longer exists."
            )
            return

        self.is_analyzing = True

        self.analyze_button.config(state="disabled")
        self.record_button.config(state="disabled")

        self.status_label.config(
            text="Analyzing speech... Please wait.",
            fg=PURPLE
        )

        self.emotion_result.config(
            text="Processing...",
            fg=MUTED
        )

        self.mas_result.config(
            text="Processing...",
            fg=MUTED
        )

        self.verbio_result.config(
            text="Processing...",
            fg=MUTED
        )

        self.progress.start(10)

        audio_path = self.audio_path

        threading.Thread(
            target=self.run_analysis,
            args=(audio_path,),
            daemon=True
        ).start()

    # ========================================================
    # RUN ALL THREE MODELS
    # ========================================================

    def run_analysis(self, audio_path):

        try:

            # 1. Load models
            self.load_models()

            # 2. Extract shared acoustic features
            mas_columns = self.mas_metadata["feature_columns"]

            features = extract_audio_features(
                str(audio_path),
                mas_columns
            )

            if features.empty:
                raise ValueError(
                    "No complete 5-second audio windows were found."
                )

            if not np.isfinite(features.to_numpy()).all():
                raise ValueError(
                    "Audio features contain invalid numerical values."
                )

            # 3. MAS stress classification
            mas_predictions = self.mas_model.predict(
                features
            )

            mas_probabilities = self.mas_model.predict_proba(
                features
            )

            mas_classes = list(self.mas_model.classes_)

            mas_results = []

            for index, prediction in enumerate(mas_predictions):

                probabilities = mas_probabilities[index]

                probability_lines = []

                for class_name, probability in zip(
                    mas_classes,
                    probabilities
                ):

                    probability_lines.append(
                        f"{class_name}: {probability * 100:.1f}%"
                    )

                mas_results.append({
                    "prediction": str(prediction),
                    "probabilities": probability_lines
                })

            # 4. VerBIO regression
            verbio_model = self.verbio_bundle["model"]

            verbio_columns = self.verbio_bundle["feature_columns"]

            verbio_features = features.loc[
                :,
                verbio_columns
            ]

            verbio_predictions = verbio_model.predict(
                verbio_features
            )

            verbio_mean = float(
                np.mean(verbio_predictions)
            )

            # 5. Emotion recognition
            emotion_result = self.emotion_engine.predict(
                str(audio_path)
            )

            # 6. Return results to GUI
            result = {
                "emotion": emotion_result,
                "mas": mas_results,
                "verbio": verbio_mean,
                "verbio_windows": [
                    float(value)
                    for value in verbio_predictions
                ],
                "windows": len(features)
            }

            self.root.after(
                0,
                lambda: self.analysis_finished(result)
            )

        except Exception as error:

            error_message = str(error)

            self.root.after(
                0,
                lambda: self.analysis_failed(error_message)
            )

    # ========================================================
    # DISPLAY RESULTS
    # ========================================================

    def analysis_finished(self, result):

        self.progress.stop()
        self.is_analyzing = False

        # ----------------------------------------
        # Emotion Recognition
        # ----------------------------------------

        emotion = result["emotion"]

        emotion_name = emotion["emotion"]

        emotion_probabilities = emotion["probabilities"]

        emotion_lines = [
            f"{name}: {probability * 100:.2f}%"
            for name, probability in emotion_probabilities.items()
        ]

        emotion_text = (
            f"Predicted emotion:\n"
            f"{emotion_name.upper()}\n\n"
            + "\n".join(emotion_lines)
        )

        self.emotion_result.config(
            text=emotion_text,
            fg=PURPLE
        )

        # ----------------------------------------
        # MAS Stress Recognition
        # ----------------------------------------

        mas_lines = []

        for index, item in enumerate(result["mas"]):

            mas_lines.append(
                f"Window {index + 1}: {item['prediction']}"
            )

            mas_lines.extend(
                item["probabilities"]
            )

            mas_lines.append("")

        mas_text = (
            f"Classification results\n"
            f"Windows: {result['windows']}\n\n"
            + "\n".join(mas_lines)
        )

        self.mas_result.config(
            text=mas_text,
            fg=GREEN
        )

        # ----------------------------------------
        # VerBIO Stress Regression
        # ----------------------------------------

        verbio_lines = [
            f"Window {index + 1}: {value:.4f}"
            for index, value in enumerate(
                result["verbio_windows"]
            )
        ]

        verbio_text = (
            f"Average fused_mean:\n"
            f"{result['verbio']:.4f}\n\n"
            f"Windows analyzed: {result['windows']}\n\n"
            + "\n".join(verbio_lines)
        )

        self.verbio_result.config(
            text=verbio_text,
            fg=ORANGE
        )

        # ----------------------------------------
        # Status
        # ----------------------------------------

        self.status_label.config(
            text="Analysis completed successfully.",
            fg=GREEN
        )

        self.analyze_button.config(state="normal")
        self.record_button.config(state="normal")

    # ========================================================
    # ERROR HANDLING
    # ========================================================

    def analysis_failed(self, error):

        self.progress.stop()
        self.is_analyzing = False

        self.analyze_button.config(state="normal")
        self.record_button.config(state="normal")

        self.status_label.config(
            text="Analysis failed. Check the error message.",
            fg=RED
        )

        messagebox.showerror(
            "Analysis Error",
            error
        )


# ============================================================
# APPLICATION ENTRY POINT
# ============================================================

if __name__ == "__main__":

    root = tk.Tk()

    app = SpeechAnalysisApp(root)

    root.mainloop()