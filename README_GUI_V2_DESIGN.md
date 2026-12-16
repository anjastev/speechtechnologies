# Speech Analysis V2 — Dashboard refresh

This is a UI-only update of the existing GUI V2. It includes the original engine.py byte-for-byte; no checkpoints, model parameters, inference features, training scripts, or datasets are changed. No retraining.

## Installation (Windows / PowerShell)

1. Close the existing GUI.
2. Keep a backup of your current `src/v2/gui_v2` folder.
3. Extract this ZIP into the existing project root (the folder containing `src`, `data`, `models`, and `reports`). Allow replacement of `src/v2/gui_v2/app.py`. The identical `engine.py` is included for convenience.
4. Activate your existing virtual environment and run:

    python -u src/v2/gui_v2/app.py

No additional GUI packages are needed. Uses tkinter/ttk and the dependencies already required by V2. Microphone recording requires sounddevice and soundfile. First analysis may download WavLM if not cached.

## Dashboard
- Left: audio file, 10-second recording, current file, progress, cancellation, optional history and CSV export.
- Top: leading emotion (mean of usable per-window scores); mean MAS stress probability and count of stress-labeled windows; mean VerBIO GRU5 score.
- Middle: six emotion scores and a time plot showing both MAS probabilities and VerBIO scores. Gaps indicate missing stress windows.
- Bottom: per-window model outputs and processing time, with scrollbars.

Opening or recording audio starts analysis automatically, as in the original V2. Record progress is shown separately from the window-based analysis. Model loading can take time. The app remains responsive; cancellation is checked during recording, after model loading, and between inference windows.

The original V2 input limits and inference rules still apply: 1–120 seconds; emotions on usable segments up to 5 s; stress only on usable full 5 s windows. The energy screen is not a speech detector. The summaries are descriptions of model outputs, not a new recording-level classifier. Scores are not calibrated confidence or a clinical diagnosis. History is opt-in. No raw microphone recording is retained by the application. CSV exports original per-window data (not rounded display values). Analysis time excludes model loading and recording.

## Validation

Source compiled and summary logic checked on synthetic data, including missing stress windows. The inference engine is unchanged. Actual Windows rendering, the microphone, and locally trained checkpoints require testing on your computer. Use the existing GUI_V2_Test_Plan.xlsx; the core behaviors remain the same.
