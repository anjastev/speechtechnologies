
import sys
import queue
import threading
import subprocess

import tkinter as tk
from tkinter import ttk
from pathlib import Path


# --------------------------------------------------
# PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[3]

ANALYSIS_SCRIPT = (
    ROOT / "src" / "mas" / "phase6"
    / "06_combined_microphone_test.py"
)


# --------------------------------------------------
# COLORS
# --------------------------------------------------

BACKGROUND = "#F4F6FA"
CARD_BACKGROUND = "#FFFFFF"
PRIMARY = "#6C63FF"
TEXT_COLOR = "#25263A"
SECONDARY = "#77798C"


# --------------------------------------------------
# APPLICATION
# --------------------------------------------------

class SpeechAnalysisApp:

    def __init__(self, root):

        self.root = root
        self.root.title("Speech Emotion & Stress Analysis")
        self.root.geometry("850x700")
        self.root.minsize(700, 600)
        self.root.configure(bg=BACKGROUND)

        self.output_queue = queue.Queue()
        self.is_running = False

        self.create_interface()

        self.root.after(100, self.process_output)

    # --------------------------------------------------
    # INTERFACE
    # --------------------------------------------------

    def create_interface(self):

        # Main container
        main = tk.Frame(
            self.root,
            bg=BACKGROUND,
            padx=30,
            pady=25
        )
        main.pack(fill="both", expand=True)

        # Title
        title = tk.Label(
            main,
            text="Speech Analysis System",
            font=("Segoe UI", 23, "bold"),
            bg=BACKGROUND,
            fg=TEXT_COLOR
        )
        title.pack(anchor="w")

        subtitle = tk.Label(
            main,
            text="Emotion Recognition and Stress Detection",
            font=("Segoe UI", 11),
            bg=BACKGROUND,
            fg=SECONDARY
        )
        subtitle.pack(anchor="w", pady=(3, 20))

        # Model cards
        cards_frame = tk.Frame(main, bg=BACKGROUND)
        cards_frame.pack(fill="x", pady=(0, 20))

        self.create_model_card(
            cards_frame,
            "RAVDESS",
            "8 emotion classes",
            0
        )

        self.create_model_card(
            cards_frame,
            "CREMA-D",
            "6 emotion classes",
            1
        )

        self.create_model_card(
            cards_frame,
            "MAS",
            "Stress / No Stress",
            2
        )

        # Recording button
        self.record_button = tk.Button(
            main,
            text="Start Recording",
            font=("Segoe UI", 12, "bold"),
            bg=PRIMARY,
            fg="white",
            activebackground="#574FE0",
            activeforeground="white",
            relief="flat",
            cursor="hand2",
            padx=20,
            pady=12,
            command=self.start_analysis
        )
        self.record_button.pack(fill="x", pady=(0, 12))

        # Status
        self.status_label = tk.Label(
            main,
            text="Ready to record",
            font=("Segoe UI", 10),
            bg=BACKGROUND,
            fg=SECONDARY
        )
        self.status_label.pack(anchor="w", pady=(0, 12))

        # Results title
        results_title = tk.Label(
            main,
            text="Analysis Results",
            font=("Segoe UI", 14, "bold"),
            bg=BACKGROUND,
            fg=TEXT_COLOR
        )
        results_title.pack(anchor="w", pady=(0, 8))

        # Results output
        output_frame = tk.Frame(main, bg=CARD_BACKGROUND)
        output_frame.pack(fill="both", expand=True)

        scrollbar = ttk.Scrollbar(output_frame)
        scrollbar.pack(side="right", fill="y")

        self.output = tk.Text(
            output_frame,
            font=("Consolas", 10),
            bg=CARD_BACKGROUND,
            fg=TEXT_COLOR,
            relief="flat",
            padx=15,
            pady=15,
            wrap="word",
            yscrollcommand=scrollbar.set
        )
        self.output.pack(fill="both", expand=True)

        scrollbar.config(command=self.output.yview)

        self.output.insert(
            "end",
            "The results of the three models will appear here.\n\n"
            "1. RAVDESS - Emotion Recognition\n"
            "2. CREMA-D - Emotion Recognition\n"
            "3. MAS - Stress Detection\n"
        )

        self.output.config(state="disabled")

    # --------------------------------------------------
    # MODEL CARDS
    # --------------------------------------------------

    def create_model_card(self, parent, name, description, column):

        card = tk.Frame(
            parent,
            bg=CARD_BACKGROUND,
            padx=15,
            pady=15,
            highlightbackground="#E4E5EF",
            highlightthickness=1
        )

        card.grid(
            row=0,
            column=column,
            sticky="nsew",
            padx=5
        )

        parent.grid_columnconfigure(column, weight=1)

        tk.Label(
            card,
            text=name,
            font=("Segoe UI", 13, "bold"),
            bg=CARD_BACKGROUND,
            fg=PRIMARY
        ).pack(anchor="w")

        tk.Label(
            card,
            text=description,
            font=("Segoe UI", 9),
            bg=CARD_BACKGROUND,
            fg=SECONDARY
        ).pack(anchor="w", pady=(5, 0))

    # --------------------------------------------------
    # START ANALYSIS
    # --------------------------------------------------

    def start_analysis(self):

        if self.is_running:
            return

        if not ANALYSIS_SCRIPT.exists():
            self.status_label.config(
                text="Error: Analysis script not found",
                fg="red"
            )
            return

        self.is_running = True

        self.record_button.config(
            state="disabled",
            text="Recording and analyzing..."
        )

        self.status_label.config(
            text="Recording for 7 seconds...",
            fg=PRIMARY
        )

        self.output.config(state="normal")
        self.output.delete("1.0", "end")
        self.output.insert(
            "end",
            "Starting speech analysis...\n\n"
        )
        self.output.config(state="disabled")

        thread = threading.Thread(
            target=self.run_analysis,
            daemon=True
        )

        thread.start()

    # --------------------------------------------------
    # RUN EXISTING ANALYSIS SCRIPT
    # --------------------------------------------------

    def run_analysis(self):

        try:

            process = subprocess.Popen(
                [sys.executable, str(ANALYSIS_SCRIPT)],
                cwd=str(ROOT),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1
            )

            for line in process.stdout:
                self.output_queue.put(("line", line))

            return_code = process.wait()

            self.output_queue.put(
                ("finished", return_code)
            )

        except Exception as error:

            self.output_queue.put(
                ("error", str(error))
            )

    # --------------------------------------------------
    # DISPLAY OUTPUT
    # --------------------------------------------------

    def process_output(self):

        try:

            while True:

                message_type, content = (
                    self.output_queue.get_nowait()
                )

                if message_type == "line":

                    self.output.config(state="normal")
                    self.output.insert("end", content)
                    self.output.see("end")
                    self.output.config(state="disabled")

                elif message_type == "finished":

                    self.is_running = False

                    self.record_button.config(
                        state="normal",
                        text="Start Recording"
                    )

                    if content == 0:

                        self.status_label.config(
                            text="Analysis completed successfully",
                            fg="green"
                        )

                    else:

                        self.status_label.config(
                            text=f"Analysis failed (exit code {content})",
                            fg="red"
                        )

                elif message_type == "error":

                    self.is_running = False

                    self.record_button.config(
                        state="normal",
                        text="Start Recording"
                    )

                    self.status_label.config(
                        text="An error occurred",
                        fg="red"
                    )

                    self.output.config(state="normal")
                    self.output.insert(
                        "end",
                        f"\nERROR: {content}\n"
                    )
                    self.output.config(state="disabled")

        except queue.Empty:
            pass

        self.root.after(100, self.process_output)


# --------------------------------------------------
# MAIN
# --------------------------------------------------

if __name__ == "__main__":

    root = tk.Tk()

    app = SpeechAnalysisApp(root)

    root.mainloop()
