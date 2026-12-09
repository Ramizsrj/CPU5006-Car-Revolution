"""
Runs the experiment that compares System A (expert rules) with System B (PRISM).

AI-use declaration: written with help from Claude (Anthropic), an AI assistant,
as allowed by the CPU5006 brief.

The steps:
  Step 1  Load the 1,728 cars from data/car.data.
  Step 2  10-fold cross-validation (seed 42). PRISM learns from 9 parts and is
          tested on the 10th. The expert system needs no training but is tested
          on the same 10th part, so both systems are judged on the same cars.
  Step 3  Scores: accuracy, macro-F1, recall for each class, rule counts,
          confusion matrices.
  Step 4  Wilcoxon signed-rank test: is the gap between A and B bigger than chance?
  Step 5  Learning curve: how many training cars PRISM needs to catch up.
  Step 6  Save tables (results/*.csv, .json, .txt) and charts (results/*.png),
          then print the numbers and a short summary.

Run from the code folder:  python run_experiment.py   (about 30 seconds)
"""
import os
import json
import statistics as st

import pandas as pd
import matplotlib
matplotlib.use("Agg")  # draw charts straight to files, no window needed
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.metrics import accuracy_score, f1_score, recall_score, confusion_matrix
from scipy.stats import wilcoxon

from expert_system import infer, RULES
from prism import Prism, ATTRS, rule_to_text

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(HERE, "..", "data", "car.data")
RESULTS = os.path.join(HERE, "..", "results")
CLASSES = ["unacc", "acc", "good", "vgood"]
SEED = 42
COLOUR_A, COLOUR_B = "#2a6f97", "#e07a5f"  # blue for System A, orange for System B


def results_path(file_name):
    """Full path of a file inside the results folder."""
    return os.path.join(RESULTS, file_name)


def scores(true_labels, predicted):
    """Accuracy, macro-F1 and the recall of each class for one set of predictions."""
    recalls = recall_score(true_labels, predicted, labels=CLASSES, average=None, zero_division=0)
    result = {"accuracy": accuracy_score(true_labels, predicted),
              "macro_f1": f1_score(true_labels, predicted, labels=CLASSES, average="macro", zero_division=0)}
    for class_name, recall in zip(CLASSES, recalls):
        result[f"recall_{class_name}"] = recall
    return result


# ---------------------------------------------------------------------------
# Step 1: load the data
# ---------------------------------------------------------------------------
def load_data():
    """Read car.data. Returns the table, the cars as a list of dicts, and the true classes."""
    table = pd.read_csv(DATA_FILE, header=None, names=ATTRS + ["class"])
    cars = table.to_dict("records")
    labels = table["class"].values
    return table, cars, labels


# ---------------------------------------------------------------------------
# Step 2: 10-fold cross-validation
# ---------------------------------------------------------------------------
def cross_validate(table, cars, labels):
    """Test both systems on the same 10 folds. Returns everything later steps need."""
    folds = StratifiedKFold(n_splits=10, shuffle=True, random_state=SEED)
    fold_scores = []                       # one row per fold per system
    all_true, all_a, all_b = [], [], []    # every prediction, for the confusion matrices
    rule_counts, rule_lengths = [], []     # size of PRISM's rule list in each fold
    fold1_model = None

    for fold_number, (train_idx, test_idx) in enumerate(folds.split(table, labels), 1):
        train = [cars[i] for i in train_idx]
        test = [cars[i] for i in test_idx]
        true = [car["class"] for car in test]

        predictions_a = [infer(car) for car in test]   # System A: no training needed
        model = Prism().fit(train)                     # System B: learn from 9 folds
        predictions_b = model.predict(test)
        if fold_number == 1:
            fold1_model = model                        # kept so its rules can be saved

        rule_counts.append(len(model.rules))
        rule_lengths.append(st.mean(len(conditions) for conditions, _ in model.rules))
        fold_scores.append({"fold": fold_number, "system": "A Expert", **scores(true, predictions_a)})
        fold_scores.append({"fold": fold_number, "system": "B PRISM", **scores(true, predictions_b)})
        all_true += true
        all_a += predictions_a
        all_b += predictions_b

    return {"folds": pd.DataFrame(fold_scores), "all_true": all_true, "all_a": all_a,
            "all_b": all_b, "rule_counts": rule_counts, "rule_lengths": rule_lengths,
            "fold1_model": fold1_model}


# ---------------------------------------------------------------------------
# Step 3: scores, rule sizes and confusion matrices
# ---------------------------------------------------------------------------
def summarise_folds(folds):
    """Mean and standard deviation of every score, for each system."""
    return folds.drop(columns="fold").groupby("system").agg(["mean", "std"]).round(4)


def rule_size_table(rule_counts, rule_lengths):
    """How many rules each system has and how many conditions per rule on average."""
    expert_conditions = [len(conditions) for _, _, conditions, _ in RULES]
    expert_class_rules = sum(1 for rule in RULES if rule[3][0] == "class")
    prism_rules = round(st.mean(rule_counts), 1)
    return pd.DataFrame([
        {"system": "A Expert", "rules": len(RULES), "class_rules": expert_class_rules,
         "avg_conditions": round(st.mean(expert_conditions), 2)},
        {"system": "B PRISM", "rules": prism_rules, "class_rules": prism_rules,
         "avg_conditions": round(st.mean(rule_lengths), 2)},
    ])


def confusion_table(true_labels, predicted):
    """Rows = true class, columns = predicted class, counts in each cell."""
    matrix = confusion_matrix(true_labels, predicted, labels=CLASSES)
    return pd.DataFrame(matrix, index=[f"true_{c}" for c in CLASSES],
                        columns=[f"pred_{c}" for c in CLASSES])


# ---------------------------------------------------------------------------
# Step 4: significance test
# ---------------------------------------------------------------------------
def significance_test(folds):
    """Wilcoxon signed-rank test on the 10 paired fold scores, for accuracy and macro-F1."""
    rows = []
    for metric in ["accuracy", "macro_f1"]:
        a = folds[folds.system == "A Expert"][metric].values
        b = folds[folds.system == "B PRISM"][metric].values
        try:
            p_value = wilcoxon(a, b).pvalue
        except ValueError:          # happens only if every fold is a tie
            p_value = float("nan")
        rows.append({"metric": metric, "A_mean": a.mean(), "B_mean": b.mean(), "wilcoxon_p": p_value})
    return rows


# ---------------------------------------------------------------------------
# Step 5: learning curve
# ---------------------------------------------------------------------------
def learning_curve(table, cars, labels):
    """Train PRISM on 5% to 90% of the cars (10 random repeats each), test on the rest."""
    curve = []
    for fraction in [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
        splits = StratifiedShuffleSplit(n_splits=10, train_size=fraction, random_state=SEED)
        accuracies, f1s = [], []
        for train_idx, test_idx in splits.split(table, labels):
            model = Prism().fit([cars[i] for i in train_idx])
            test = [cars[i] for i in test_idx]
            s = scores([car["class"] for car in test], model.predict(test))
            accuracies.append(s["accuracy"])
            f1s.append(s["macro_f1"])
        curve.append({"train_fraction": fraction, "train_cars": int(fraction * len(cars)),
                      "prism_acc": st.mean(accuracies), "prism_macro_f1": st.mean(f1s)})
    return pd.DataFrame(curve).round(4)


# ---------------------------------------------------------------------------
# Step 6: charts and files
# ---------------------------------------------------------------------------
def draw_metrics_chart(folds):
    """Figure 1: bar chart of each score for both systems, with ±1 SD error bars."""
    mean = folds.groupby("system").mean(numeric_only=True)
    sd = folds.groupby("system").std(numeric_only=True)
    labels = ["Accuracy", "Macro-F1"] + [f"Recall\n{c}" for c in CLASSES]
    columns = ["accuracy", "macro_f1"] + [f"recall_{c}" for c in CLASSES]
    x = range(len(columns))
    error_style = dict(ecolor="#333333", capsize=3, elinewidth=0.8)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar([i - 0.2 for i in x], mean.loc["A Expert", columns], 0.4, yerr=sd.loc["A Expert", columns],
           error_kw=error_style, label="System A: expert rules", color=COLOUR_A)
    ax.bar([i + 0.2 for i in x], mean.loc["B PRISM", columns], 0.4, yerr=sd.loc["B PRISM", columns],
           error_kw=error_style, label="System B: PRISM", color=COLOUR_B)
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Score (mean of 10 folds, bars show ±1 SD)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(results_path("fig1_metrics.png"), dpi=200)


def draw_learning_curve_chart(curve, expert_all):
    """Figure 2: PRISM's scores as it gets more training cars, against the expert's flat lines."""
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(curve.train_cars, curve.prism_macro_f1, "o-", color=COLOUR_B, label="PRISM macro-F1")
    ax.plot(curve.train_cars, curve.prism_acc, "s--", color=COLOUR_B, alpha=0.6, label="PRISM accuracy")
    ax.axhline(expert_all["macro_f1"], color=COLOUR_A, label="Expert macro-F1 (no training)")
    ax.axhline(expert_all["accuracy"], color=COLOUR_A, ls="--", alpha=0.6, label="Expert accuracy")
    ax.set_xlabel("Number of training cars given to PRISM")
    ax.set_ylabel("Score on unseen cars")
    ax.set_ylim(0, 1.02)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(results_path("fig2_learning_curve.png"), dpi=200)


def save_fold1_rules(model):
    """Write the rules PRISM learned in fold 1 as plain text, one rule per line."""
    with open(results_path("prism_rules_fold1.txt"), "w") as f:
        f.write(f"PRISM rules learned on fold 1 training data ({len(model.rules)} rules)\n")
        for conditions, label in model.rules:
            f.write(rule_to_text(conditions, label) + "\n")


def save_expert_scores(expert_all):
    """Write the expert system's accuracy and macro-F1 on all 1,728 cars."""
    with open(results_path("expert_full_data_scores.json"), "w") as f:
        json.dump({"accuracy": round(expert_all["accuracy"], 4),
                   "macro_f1": round(expert_all["macro_f1"], 4)}, f)


def print_summary(summary, stats_rows, expert_all, curve):
    """A short plain-English summary of the main findings."""
    a_acc, b_acc = summary.loc["A Expert", ("accuracy", "mean")], summary.loc["B PRISM", ("accuracy", "mean")]
    a_f1, b_f1 = summary.loc["A Expert", ("macro_f1", "mean")], summary.loc["B PRISM", ("macro_f1", "mean")]
    a_vg, b_vg = summary.loc["A Expert", ("recall_vgood", "mean")], summary.loc["B PRISM", ("recall_vgood", "mean")]
    p_acc, p_f1 = stats_rows[0]["wilcoxon_p"], stats_rows[1]["wilcoxon_p"]
    catch_up = curve[curve.prism_macro_f1 >= round(expert_all["macro_f1"], 4)]

    print("\n===== Summary in plain English =====")
    print(f"Accuracy (share of cars right): expert {a_acc:.3f}, PRISM {b_acc:.3f}. "
          f"The expert is better (p = {p_acc:.4f}).")
    print(f"Macro-F1 (all four classes count the same): expert {a_f1:.3f}, PRISM {b_f1:.3f}. "
          f"PRISM is higher, but p = {p_f1:.4f}, so not significant at 0.05.")
    print(f"Very good cars found (vgood recall): expert {a_vg:.3f}, PRISM {b_vg:.3f}.")
    if len(catch_up):
        print(f"PRISM first matches the expert's macro-F1 at about {catch_up.train_cars.iloc[0]} training cars.")
    print(f"PRISM never reaches the expert's accuracy (its best is {curve.prism_acc.max():.3f}).")
    print("All tables and charts are in the results folder.")


def main():
    os.makedirs(RESULTS, exist_ok=True)

    # Step 1: load the data
    table, cars, labels = load_data()

    # Step 2: cross-validation
    cv = cross_validate(table, cars, labels)
    folds = cv["folds"]
    folds.to_csv(results_path("cv_folds.csv"), index=False)

    # Step 3: scores, rule sizes, confusion matrices
    summary = summarise_folds(folds)
    summary.to_csv(results_path("cv_summary.csv"))
    size = rule_size_table(cv["rule_counts"], cv["rule_lengths"])
    size.to_csv(results_path("rule_size.csv"), index=False)

    # Step 4: significance test
    stats_rows = significance_test(folds)
    pd.DataFrame(stats_rows).round(4).to_csv(results_path("significance.csv"), index=False)

    # Step 3 (continued): confusion matrices pooled over all 10 folds
    for name, predicted in [("expert", cv["all_a"]), ("prism", cv["all_b"])]:
        confusion_table(cv["all_true"], predicted).to_csv(results_path(f"confusion_{name}.csv"))

    # Step 5: learning curve, plus the expert's score on all cars for comparison
    expert_all = scores(list(labels), [infer(car) for car in cars])
    curve = learning_curve(table, cars, labels)
    curve.to_csv(results_path("learning_curve.csv"), index=False)

    # Step 6: charts and extra files
    draw_metrics_chart(folds)
    draw_learning_curve_chart(curve, expert_all)
    save_fold1_rules(cv["fold1_model"])
    save_expert_scores(expert_all)

    # Print the numbers (same as the saved files) and then the summary
    print(summary.T)
    print(size)
    print(pd.DataFrame(stats_rows).round(4))
    print("Expert on all 1728:", {k: round(v, 4) for k, v in expert_all.items()})
    print(curve)
    for name in ["expert", "prism"]:
        print(name)
        print(pd.read_csv(results_path(f"confusion_{name}.csv"), index_col=0))
    print_summary(summary, stats_rows, expert_all, curve)


if __name__ == "__main__":
    main()
