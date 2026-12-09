"""
System B: PRISM, which learns IF-THEN rules from examples (Cendrowska, 1987).

AI-use declaration: this file was written with help from Claude (Anthropic), an AI
assistant, as allowed by the CPU5006 brief.

How PRISM works, in simple steps:
1. Pick one class, e.g. "vgood". Start with an empty rule: IF (nothing) THEN vgood.
2. Try every possible condition (attribute = value). Keep the one where the
   highest share of the matching cars really are "vgood". If two are equally
   good, keep the one that matches more vgood cars.
3. Add that condition to the rule and repeat step 2 until the rule is 100%
   correct on the training cars, or there are no attributes left to add.
4. Save the rule. Remove the vgood cars it covers. Go back to step 1 for the
   same class until no vgood cars are left. Then do the next class.
5. Classes are learned rarest first. To predict, the rules are checked from top
   to bottom and the first rule that matches gives the answer. If none match,
   the most common class ("unacc") is used.

Ties are broken in a fixed order (attributes in the order below, values in
alphabetical order), so the same data always gives the same rules.

Run it on its own to see the first 5 rules learned from all 1,728 cars:
    python prism.py
"""
from collections import Counter

ATTRS = ["buying", "maint", "doors", "persons", "lug_boot", "safety"]


def count_class(cars, target):
    """How many of these cars have the target class."""
    return sum(1 for car in cars if car["class"] == target)


def learn_one_rule(cars, target, attributes):
    """Grow one rule for the target class. Returns (conditions, cars it covers)."""
    conditions = {}            # the IF part, e.g. {"safety": "high"}
    covered = cars             # cars that match the rule so far
    while True:
        # Stop when the rule is 100% correct or every attribute is already used.
        if count_class(covered, target) == len(covered) or len(conditions) == len(attributes):
            return conditions, covered

        best = None            # (score, attribute, value, matching cars)
        for attribute in attributes:
            if attribute in conditions:
                continue       # each attribute is used at most once per rule
            # Values in alphabetical order, so ties always break the same way.
            for value in sorted({car[attribute] for car in covered}):
                matching = [car for car in covered if car[attribute] == value]
                correct = count_class(matching, target)
                if correct == 0:
                    continue   # useless condition: no target cars at all
                # Score = (accuracy, coverage). Accuracy first, coverage breaks ties.
                score = (correct / len(matching), correct)
                # Strictly greater: on a full tie the first one found is kept.
                if best is None or score > best[0]:
                    best = (score, attribute, value, matching)

        if best is None:       # no condition helps, so stop here
            return conditions, covered
        score, attribute, value, matching = best
        conditions[attribute] = value   # add the best condition to the rule
        covered = matching


def rule_to_text(conditions, label):
    """Turn a rule into text like: IF safety=high AND buying=low THEN vgood."""
    parts = " AND ".join(f"{attribute}={value}" for attribute, value in conditions.items())
    return f"IF {parts} THEN {label}"


class Prism:
    """Learns a list of rules with fit() and uses them with predict()."""

    def __init__(self, attrs=ATTRS, class_order=None):
        self.attrs = attrs
        self.class_order = class_order  # None means: rarest class first
        self.rules = []                 # list of (conditions, class), checked top to bottom
        self.default = None             # answer when no rule matches

    def fit(self, cars):
        """Learn the rules from a list of training cars (each a dict with a "class")."""
        class_counts = Counter(car["class"] for car in cars)
        self.default = class_counts.most_common(1)[0][0]   # the most common class

        # Rarest class first, so its rules sit at the top of the list.
        if self.class_order:
            order = self.class_order
        else:
            order = [label for label, count in sorted(class_counts.items(), key=lambda item: item[1])]

        self.rules = []
        for target in order:
            remaining = list(cars)      # every class starts again from all the cars
            while count_class(remaining, target) > 0:
                conditions, covered = learn_one_rule(remaining, target, self.attrs)
                if not conditions:
                    break
                self.rules.append((conditions, target))
                # Remove the target cars this rule covers (other cars stay).
                done = {id(car) for car in covered if car["class"] == target}
                still_left = [car for car in remaining if id(car) not in done]
                if len(still_left) == len(remaining):
                    break               # safety stop: nothing was removed
                remaining = still_left
        return self

    def predict_one(self, car):
        """Return the class from the first rule that matches, or the default."""
        for conditions, label in self.rules:
            if all(car[attribute] == value for attribute, value in conditions.items()):
                return label
        return self.default

    def predict(self, cars):
        """Predict a list of cars."""
        return [self.predict_one(car) for car in cars]


if __name__ == "__main__":
    import os
    import csv

    data_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "car.data")
    with open(data_file) as f:
        all_cars = [dict(zip(ATTRS + ["class"], row)) for row in csv.reader(f) if row]

    model = Prism().fit(all_cars)
    print(f"PRISM learned {len(model.rules)} rules from {len(all_cars)} cars. The first 5 are:")
    for conditions, label in model.rules[:5]:
        print("  " + rule_to_text(conditions, label))
    print(f"If no rule matches, the answer is '{model.default}'.")
