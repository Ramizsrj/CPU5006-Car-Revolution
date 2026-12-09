"""
System B (ORIGINAL v1, kept for the sensitivity check only): PRISM rule induction (Cendrowska, 1987), a sequential covering algorithm.

AI-use declaration: this file was written with help from Claude (Anthropic), an AI
assistant, as allowed by the CPU5006 brief.

How it works (plain English):
- For each class (e.g. "vgood"), start with an empty rule "IF ... THEN vgood".
- Add the single condition (attribute = value) that makes the rule most accurate
  (highest share of covered cars that really are that class). Ties go to the
  condition that covers more cars.
- Keep adding conditions until the rule is 100% accurate on the training data
  or no attributes are left.
- Remove the cars that rule covers and repeat until that class has no cars left.
- The output is a plain list of IF-THEN rules: the system is still rule-based,
  but the rules were learned from data instead of written by an expert.

This is the FIRST version of prism.py. The only difference: when two conditions
score exactly the same, it picks whichever Python's set happens to list first
(the order changes every time Python starts), instead of sorted order. It is
kept unchanged so tiebreak_sensitivity.py can show how much that mattered.
"""
from collections import Counter

ATTRS = ["buying", "maint", "doors", "persons", "lug_boot", "safety"]


def _learn_rule(rows, target, attrs):
    conditions = {}
    covered = rows
    while True:
        pos = sum(1 for r in covered if r["class"] == target)
        if pos == len(covered) or len(conditions) == len(attrs):
            return conditions, covered
        best = None
        for a in attrs:
            if a in conditions:
                continue
            for v in {r[a] for r in covered}:  # unsorted: tie order depends on Python's hash seed
                sub = [r for r in covered if r[a] == v]
                p = sum(1 for r in sub if r["class"] == target)
                if p == 0:
                    continue
                score = (p / len(sub), p)
                if best is None or score > best[0]:
                    best = (score, a, v, sub)
        if best is None:
            return conditions, covered
        _, a, v, sub = best
        conditions[a] = v
        covered = sub


class Prism:
    def __init__(self, attrs=ATTRS, class_order=None):
        self.attrs = attrs
        self.class_order = class_order
        self.rules = []  # list of (conditions, class)
        self.default = None

    def fit(self, rows):
        counts = Counter(r["class"] for r in rows)
        self.default = counts.most_common(1)[0][0]
        # Learn rules for rarer classes first so they are checked first
        order = self.class_order or [c for c, _ in sorted(counts.items(), key=lambda x: x[1])]
        self.rules = []
        for target in order:
            remaining = list(rows)
            while any(r["class"] == target for r in remaining):
                cond, covered = _learn_rule(remaining, target, self.attrs)
                if not cond:
                    break
                self.rules.append((cond, target))
                ids = {id(r) for r in covered if r["class"] == target}
                new_remaining = [r for r in remaining if not (id(r) in ids)]
                if len(new_remaining) == len(remaining):
                    break
                remaining = new_remaining
        return self

    def predict_one(self, car):
        for cond, cls in self.rules:
            if all(car[a] == v for a, v in cond.items()):
                return cls
        return self.default

    def predict(self, cars):
        return [self.predict_one(c) for c in cars]
