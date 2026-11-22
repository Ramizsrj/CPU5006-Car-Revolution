"""
Sensitivity check: how much do the PRISM results move between runs?

AI-use declaration: written with help from Claude (Anthropic), an AI assistant,
as allowed by the CPU5006 brief.

Why this exists (plain English):
prism.py chooses between attribute values that score exactly the same by the
order of a Python set. Python shuffles that order each time it starts (hash
randomisation), so PRISM can learn slightly different rules on each run.
This script re-runs the same 10-fold cross-validation (seed 42) under 30 fixed
hash seeds (100-129) and saves the spread of the key results.
Run from the code folder:  python3 tiebreak_sensitivity.py   (about 2 minutes)
"""
import os, subprocess, sys
import pandas as pd

WORKER = r'''
import numpy as np, pandas as pd
from prism_v1 import Prism, ATTRS  # original, unsorted tie-breaking
from expert_system import infer
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score, recall_score
from scipy.stats import wilcoxon
C = ["unacc", "acc", "good", "vgood"]
df = pd.read_csv("../data/car.data", header=None, names=ATTRS + ["class"])
rows = df.to_dict("records"); y = df["class"].values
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

HERE = os.path.dirname(os.path.abspath(__file__))
out = []
for seed in range(100, 130):
    env = dict(os.environ, PYTHONHASHSEED=str(seed))
    res = subprocess.run([sys.executable, "-c", WORKER], cwd=HERE, env=env,
                         capture_output=True, text=True, check=True).stdout.split()
    v = [float(x) for x in res]
    out.append({"hash_seed": seed, "prism_accuracy": v[0], "prism_macro_f1": v[1],
                "prism_recall_vgood": v[2], "prism_mean_rules": v[3],
                "folds_expert_higher_accuracy": int(v[4]), "folds_prism_higher_macro_f1": int(v[5]),
                "wilcoxon_p_accuracy": v[6], "wilcoxon_p_macro_f1": v[7]})
df = pd.DataFrame(out).round(4)
df.to_csv(os.path.join(HERE, "..", "results", "tiebreak_sensitivity.csv"), index=False)
print(df.describe().loc[["min", "max", "mean"]].T)
print("runs with macro-F1 p < 0.05:", int((df.wilcoxon_p_macro_f1 < 0.05).sum()), "of", len(df))
