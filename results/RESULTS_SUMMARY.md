# Results summary v2 (FINAL, repeatable) – 10-fold stratified CV, seed 42, 1,728 cars

PRISM ties are now broken by sorted value order (code/prism.py), so every run gives identical numbers (checked under PYTHONHASHSEED=1 and 999). The v1 (unsorted) results are kept in results_v1_unsorted/ and the 30-run spread of v1 is in results/tiebreak_sensitivity.csv.

| Metric (mean ± sd over 10 folds) | A Expert rules | B PRISM |
|---|---|---|
| Accuracy | 0.899 ± 0.024 | 0.846 ± 0.032 |
| Macro-F1 | 0.653 ± 0.065 | 0.718 ± 0.063 |
| Recall unacc | 0.969 ± 0.014 | 0.919 ± 0.031 |
| Recall acc | 0.836 ± 0.067 | 0.687 ± 0.081 |
| Recall good | 0.693 ± 0.178 | 0.538 ± 0.157 |
| Recall vgood | 0.186 ± 0.130 | 0.733 ± 0.157 |
| Number of rules | 17 (8 class rules, 9 intermediate) | 218.1 (mean per fold); 221 in fold 1 |
| Avg conditions per rule | 1.88 | 5.31 |

Expert on all 1,728 cars (reference lines in Figure 2): accuracy 0.899, macro-F1 0.657.

Wilcoxon signed-rank on 10 paired folds: accuracy p = 0.016 (A better); macro-F1 p = 0.065 (B higher, NOT significant at 0.05). Folds are not independent, so p-values are indicative only.

Fold counts: expert accuracy higher in 7 folds, 2 ties, PRISM higher in 1; PRISM macro-F1 higher in 8 of 10; PRISM vgood recall higher in all 10.

Pooled confusion matrices (rows true, cols predicted: unacc, acc, good, vgood)
Expert: unacc 1173/37/0/0; acc 35/321/28/0; good 0/21/48/0; vgood 0/13/40/12  (174 errors, 13 two or more levels out; vgood precision 12/12)
PRISM:  unacc 1112/71/17/10; acc 100/264/8/12; good 10/16/37/6; vgood 15/2/0/48  (267 errors, 66 two or more levels out; vgood precision 48/76)

Learning curve (PRISM, 10 repeats per size; macro-F1 / accuracy):
86 cars 0.383/0.657; 172 0.454/0.699; 345 0.536/0.759; 518 0.569/0.783; 691 0.603/0.817; 864 0.604/0.815; 1,036 0.659/0.839; 1,209 0.697/0.851; 1,382 0.686/0.850; 1,555 0.685/0.841.
PRISM first matches the expert's macro-F1 (0.657) at about 1,036 training cars (60%); it never reaches the expert's accuracy (best 0.851).

Example PRISM rule (fold 1, results/prism_rules_fold1.txt line 4): IF safety=high AND buying=low AND lug_boot=big AND persons=4 AND maint=high THEN vgood.
