"""
run_all.py - reproduces the entire Phase 1 pipeline end to end.

  0. download_data.py     (only if ../data/raw is missing)
  1. feature_extraction.py -> data/processed/<dataset>_features.csv.gz
  2. feature_selection.py  -> results/<dataset>/sweep_long.pkl (+ per-split CSV)
  3. pareto_analysis.py    -> figures/*.png, results/<dataset>/*.csv, picks.json
  4. comparison.py         -> results/comparison_with_paper.csv, report_numbers.json
  5. make_workflow_diagram.py -> figures/fig0_workflow_diagram.png

Usage:  python3 run_all.py            (about 15-25 min on one CPU core)
"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "..", "data", "raw")


def run(script):
    print(f"\n{'=' * 64}\nRunning {script}\n{'=' * 64}", flush=True)
    r = subprocess.run([sys.executable, os.path.join(HERE, script)])
    if r.returncode != 0:
        sys.exit(f"{script} failed (exit code {r.returncode})")


if __name__ == "__main__":
    if not (os.path.isdir(os.path.join(RAW, "WHARF", "Data")) and
            any("MHEALTH" in f or f.endswith(".log") for _, _, fs in os.walk(RAW) for f in fs)):
        run("download_data.py")
    for s in ["feature_extraction.py", "feature_selection.py", "pareto_analysis.py",
              "comparison.py", "make_workflow_diagram.py"]:
        run(s)
    print("\nAll steps finished. See ../results and ../figures.")
