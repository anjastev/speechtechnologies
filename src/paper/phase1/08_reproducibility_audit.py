
from pathlib import Path
from importlib import metadata
import platform
import subprocess
import sys
import json
import os
import ast
import re
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "reports/paper/phase1"
OUT.mkdir(parents=True, exist_ok=True)

PACKAGES = [
    "numpy", "pandas", "scipy", "scikit-learn",
    "librosa", "soundfile", "torch", "torchaudio",
    "transformers", "joblib", "matplotlib",
    "seaborn", "xgboost", "opensmile"
]

environment = {
    "python": sys.version,
    "platform": platform.platform(),
    "processor": platform.processor(),
    "logical_cpu_count": os.cpu_count(),
    "packages": {}
}

for package in PACKAGES:
    try:
        environment["packages"][package] = (
            metadata.version(package)
        )
    except metadata.PackageNotFoundError:
        environment["packages"][package] = "NOT_INSTALLED"

try:
    environment["git_commit"] = subprocess.check_output(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        text=True,
        stderr=subprocess.DEVNULL
    ).strip()
except Exception:
    environment["git_commit"] = "NOT_AVAILABLE"

with open(OUT / "environment.json",
          "w", encoding="utf-8") as f:
    json.dump(environment, f, indent=2)

try:
    freeze = subprocess.check_output(
        [sys.executable, "-m", "pip", "freeze"],
        text=True
    )

    # Avoid storing direct package URLs or credentials.
    freeze_lines = [
        line for line in freeze.splitlines()
        if "://" not in line and " @ " not in line
    ]

    (OUT / "requirements_snapshot.txt").write_text(
        "\n".join(freeze_lines) + "\n",
        encoding="utf-8"
    )

except Exception as e:
    print("pip freeze failed:", e)

results = []

for path in sorted((ROOT / "src").rglob("*.py")):

    relative = path.relative_to(ROOT)

    if relative.parts[:2] == ("src", "paper"):
        continue

    try:
        code = path.read_text(
            encoding="utf-8-sig", errors="replace"
        )

        try:
            ast.parse(code)
            syntax_status = "OK"
        except SyntaxError as e:
            syntax_status = f"ERROR: {e}"

        results.append({
            "script": relative.as_posix(),
            "syntax_status": syntax_status,
            "random_state": bool(
                re.search(r"random_state\s*=", code)
            ),
            "seed": bool(
                re.search(
                    r"(manual_seed|random\.seed|"
                    r"np\.random\.seed|set_seed)\s*\(",
                    code
                )
            ),
            "group_aware_cv": any(x in code for x in [
                "GroupKFold",
                "StratifiedGroupKFold",
                "GroupShuffleSplit",
                "LeaveOneGroupOut"
            ]),
            "uses_pipeline": "Pipeline(" in code,
            "hardcoded_windows_path": bool(
                re.search(r"[A-Za-z]:[\\/]", code)
            ),
            "model_saving": any(x in code for x in [
                "joblib.dump",
                "torch.save",
                "pickle.dump",
                "save_pretrained"
            ])
        })

    except Exception as e:
        results.append({
            "script": relative.as_posix(),
            "syntax_status": f"READ_ERROR: {e}"
        })

df = pd.DataFrame(results)

df.to_csv(
    OUT / "reproducibility_audit.csv",
    index=False,
    encoding="utf-8-sig"
)

print("=" * 70)
print("REPRODUCIBILITY AUDIT")
print("=" * 70)

print(json.dumps(environment, indent=2))
print("\nScripts inspected:", len(df))

if not df.empty:
    print("\nSYNTAX STATUS")
    print(df["syntax_status"].value_counts().to_string())

print("\nSaved to:", OUT)
