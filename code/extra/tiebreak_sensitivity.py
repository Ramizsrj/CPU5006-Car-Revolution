"""
Sensitivity check: how much did the ORIGINAL PRISM (prism_v1.py) results move between runs?

AI-use declaration: written with help from Claude (Anthropic), an AI assistant,
as allowed by the CPU5006 brief.

Why this exists (plain English):
prism_v1.py chose between attribute values that score exactly the same by the
order of a Python set. Python shuffles that order each time it starts (hash
randomisation), so the old PRISM could learn slightly different rules on each run.
This script re-runs the same 10-fold cross-validation (seed 42) under 30 fixed
hash seeds (100 to 129) and saves the spread of the key results to
results/tiebreak_sensitivity.csv. (The main prism.py now sorts values, so it
gives the same answer every time.)

Run from this folder:  python tiebreak_sensitivity.py   (about 2 minutes)
"""
import os
import subprocess
import sys
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))          # code/extra
CODE_FOLDER = os.path.dirname(HERE)                         # code
REPO = os.path.dirname(CODE_FOLDER)                         # project root
DATA_FILE = os.path.join(REPO, "data", "car.data")
OUTPUT_FILE = os.path.join(REPO, "results", "tiebreak_sensitivity.csv")

# This small program is run 30 times, each in a fresh Python with a different
# hash seed. It does one full 10-fold cross-validation and prints 8 numbers.
WORKER = r'''
import sys
import numpy as np, pandas as pd
from prism_v1 import Prism, ATTRS        # original, unsorted tie-breaking
from expert_system import infer          # System A, for the paired comparison
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score, recall_score
from scipy.stats import wilcoxon
C = ["unacc", "acc", "good", "vgood"]
df = pd.read_csv(sys.argv[1], header=None, names=ATTRS + ["class"])
rows = df.to_dict("records"); y = df["class"].values
# per fold: expert F1, PRISM F1, expert accuracy, PRISM accuracy, PRISM vgood recall, PRISM rule count
fa, fb, aa, ab, vr, rc = [], [], [], [], [], []
for tr, te in StratifiedKFold(10, shuffle=True, random_state=42).split(df, y):
    m = Prism().fit([rows[i] for i in tr]); t = [rows[i] for i in te]; tt = [r["class"] for r in t]
    pb = m.predict(t); pa = [infer(r) for r in t]
    fa.append(f1_score(tt, pa, labels=C, average="macro", zero_division=0))
    fb.append(f1_score(tt, pb, labels=C, average="macro", zero_division=0))
    aa.append(accuracy_score(tt, pa)); ab.append(accuracy_score(tt, pb))
    vr.append(recall_score(tt, pb, labels=C, average=None, zero_division=0)[3]); rc.append(len(m.rules))
print(np.mean(ab), np.mean(fb), np.mean(vr), np.mean(rc),
      sum(a > b for a, b in zip(aa, ab)), sum(b > a for a, b in zip(fa, fb)),
      wilcoxon(aa, ab).pvalue, wilcoxon(fa, fb).pvalue)
'''


def run_once(seed):
    """Run the worker with one hash seed and return its 8 numbers."""
    env = dict(os.environ, PYTHONHASHSEED=str(seed))
    # prism_v1.py is in this folder; expert_system.py is one folder up.
    env["PYTHONPATH"] = os.pathsep.join([HERE, CODE_FOLDER])
    output = subprocess.run([sys.executable, "-c", WORKER, DATA_FILE], cwd=HERE, env=env,
                            capture_output=True, text=True, check=True).stdout.split()
    return [float(x) for x in output]


def main():
    results = []
    for seed in range(100, 130):
        v = run_once(seed)
        results.append({"hash_seed": seed, "prism_accuracy": v[0], "prism_macro_f1": v[1],
                        "prism_recall_vgood": v[2], "prism_mean_rules": v[3],
                        "folds_expert_higher_accuracy": int(v[4]), "folds_prism_higher_macro_f1": int(v[5]),
                        "wilcoxon_p_accuracy": v[6], "wilcoxon_p_macro_f1": v[7]})
    table = pd.DataFrame(results).round(4)
    table.to_csv(OUTPUT_FILE, index=False)
    print(table.describe().loc[["min", "max", "mean"]].T)
    print("runs with macro-F1 p < 0.05:", int((table.wilcoxon_p_macro_f1 < 0.05).sum()), "of", len(table))


if __name__ == "__main__":
    main()
