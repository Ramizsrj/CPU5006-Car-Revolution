"""
Runs the experiment comparing System A (expert rules) and System B (PRISM).

AI-use declaration: written with help from Claude (Anthropic), an AI assistant,
as allowed by the CPU5006 brief.

Steps:
1. Load car.data (1,728 cars).
2. 10-fold stratified cross-validation (seed 42): PRISM learns on 9 folds and is
   tested on the 10th. The expert system needs no training but is tested on the
   same 10th fold, so both are judged on exactly the same cars.
3. Metrics: accuracy, macro-F1, per-class recall, rule count, average rule length.
4. Learning curve: how much training data PRISM needs before it beats the experts.
5. Saves tables (results/*.csv) and charts (results/*.png).
"""
import os
import statistics as st
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.metrics import accuracy_score, f1_score, recall_score, confusion_matrix

from expert_system import infer, RULES
from prism import Prism, ATTRS

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data", "car.data")
OUT = os.path.join(HERE, "..", "results")
os.makedirs(OUT, exist_ok=True)
CLASSES = ["unacc", "acc", "good", "vgood"]

df = pd.read_csv(DATA, header=None, names=ATTRS + ["class"])
rows = df.to_dict("records")
y = df["class"].values


def scores(true, pred):
    rec = recall_score(true, pred, labels=CLASSES, average=None, zero_division=0)
    return {"accuracy": accuracy_score(true, pred),
            "macro_f1": f1_score(true, pred, labels=CLASSES, average="macro", zero_division=0),
            **{f"recall_{c}": r for c, r in zip(CLASSES, rec)}}


# ---------- 10-fold cross-validation ----------
skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
fold_rows = []
all_true, all_a, all_b = [], [], []
rule_counts, rule_lengths = [], []
for k, (tr, te) in enumerate(skf.split(df, y), 1):
    train = [rows[i] for i in tr]
    test = [rows[i] for i in te]
    true = [r["class"] for r in test]
    pa = [infer(r) for r in test]
    model = Prism().fit(train)
    pb = model.predict(test)
    rule_counts.append(len(model.rules))
    rule_lengths.append(st.mean(len(c) for c, _ in model.rules))
    fold_rows.append({"fold": k, "system": "A Expert", **scores(true, pa)})
    fold_rows.append({"fold": k, "system": "B PRISM", **scores(true, pb)})
    all_true += true; all_a += pa; all_b += pb

folds = pd.DataFrame(fold_rows)
folds.to_csv(os.path.join(OUT, "cv_folds.csv"), index=False)
summary = folds.drop(columns="fold").groupby("system").agg(["mean", "std"]).round(4)
summary.to_csv(os.path.join(OUT, "cv_summary.csv"))

expert_cond = [len(c) for _, _, c, (f, _) in RULES]
size = pd.DataFrame([
    {"system": "A Expert", "rules": len(RULES), "class_rules": sum(1 for r in RULES if r[3][0] == "class"),
     "avg_conditions": round(st.mean(expert_cond), 2)},
    {"system": "B PRISM", "rules": round(st.mean(rule_counts), 1), "class_rules": round(st.mean(rule_counts), 1),
     "avg_conditions": round(st.mean(rule_lengths), 2)},
])
size.to_csv(os.path.join(OUT, "rule_size.csv"), index=False)

# Paired comparison on folds (Wilcoxon signed-rank)
from scipy.stats import wilcoxon
stats_rows = []
for m in ["accuracy", "macro_f1"]:
    a = folds[folds.system == "A Expert"][m].values
    b = folds[folds.system == "B PRISM"][m].values
    try:
        p = wilcoxon(a, b).pvalue
    except ValueError:
        p = float("nan")
    stats_rows.append({"metric": m, "A_mean": a.mean(), "B_mean": b.mean(), "wilcoxon_p": p})
pd.DataFrame(stats_rows).round(4).to_csv(os.path.join(OUT, "significance.csv"), index=False)

# Confusion matrices (pooled over all folds)
for name, pred in [("expert", all_a), ("prism", all_b)]:
    cm = confusion_matrix(all_true, pred, labels=CLASSES)
    pd.DataFrame(cm, index=[f"true_{c}" for c in CLASSES], columns=[f"pred_{c}" for c in CLASSES]) \
        .to_csv(os.path.join(OUT, f"confusion_{name}.csv"))

# ---------- Learning curve for PRISM ----------
expert_all = scores(list(y), [infer(r) for r in rows])
lc = []
for frac in [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
    sss = StratifiedShuffleSplit(n_splits=10, train_size=frac, random_state=42)
    accs, f1s = [], []
    for tr, te in sss.split(df, y):
        model = Prism().fit([rows[i] for i in tr])
        test = [rows[i] for i in te]
        s = scores([r["class"] for r in test], model.predict(test))
        accs.append(s["accuracy"]); f1s.append(s["macro_f1"])
    lc.append({"train_fraction": frac, "train_cars": int(frac * len(rows)),
               "prism_acc": st.mean(accs), "prism_macro_f1": st.mean(f1s)})
lc = pd.DataFrame(lc).round(4)
lc.to_csv(os.path.join(OUT, "learning_curve.csv"), index=False)

# ---------- Charts ----------
A, B = "#2a6f97", "#e07a5f"
mean = folds.groupby("system").mean(numeric_only=True)

fig, ax = plt.subplots(figsize=(7, 4))
labels = ["Accuracy", "Macro-F1"] + [f"Recall\n{c}" for c in CLASSES]
cols = ["accuracy", "macro_f1"] + [f"recall_{c}" for c in CLASSES]
x = range(len(cols))
sd = folds.groupby("system").std(numeric_only=True)
err_kw = dict(ecolor="#333333", capsize=3, elinewidth=0.8)
ax.bar([i - 0.2 for i in x], mean.loc["A Expert", cols], 0.4, yerr=sd.loc["A Expert", cols], error_kw=err_kw, label="System A: expert rules", color=A)
ax.bar([i + 0.2 for i in x], mean.loc["B PRISM", cols], 0.4, yerr=sd.loc["B PRISM", cols], error_kw=err_kw, label="System B: PRISM", color=B)
ax.set_xticks(list(x)); ax.set_xticklabels(labels, fontsize=9)
ax.set_ylim(0, 1.1); ax.set_ylabel("Score (mean of 10 folds, bars show ±1 SD)")
ax.spines[["top", "right"]].set_visible(False); ax.legend(frameon=False, fontsize=9)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig1_metrics.png"), dpi=200)

fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(lc.train_cars, lc.prism_macro_f1, "o-", color=B, label="PRISM macro-F1")
ax.plot(lc.train_cars, lc.prism_acc, "s--", color=B, alpha=0.6, label="PRISM accuracy")
ax.axhline(expert_all["macro_f1"], color=A, label="Expert macro-F1 (no training)")
ax.axhline(expert_all["accuracy"], color=A, ls="--", alpha=0.6, label="Expert accuracy")
ax.set_xlabel("Number of training cars given to PRISM"); ax.set_ylabel("Score on unseen cars")
ax.set_ylim(0, 1.02); ax.spines[["top", "right"]].set_visible(False); ax.legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig2_learning_curve.png"), dpi=200)

print(summary.T)
print(size)
print(pd.DataFrame(stats_rows).round(4))
print("Expert on all 1728:", {k: round(v, 4) for k, v in expert_all.items()})
print(lc)
for n in ["expert", "prism"]:
    print(n); print(pd.read_csv(os.path.join(OUT, f"confusion_{n}.csv"), index_col=0))
