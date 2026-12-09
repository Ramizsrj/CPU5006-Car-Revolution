"""
System A: an expert system made of 17 hand-written IF-THEN rules.

AI-use declaration: this file was written with help from Claude (Anthropic), an AI
assistant, as allowed by the CPU5006 brief. The rules were written from domain
reasoning about what makes a car acceptable, NOT tuned on the test results.

How forward chaining works here, in simple steps:
1. Start with the facts we know about the car, e.g. safety = low.
2. Go through the rules, strongest (highest priority) first. If all of a rule's
   IF parts are true, the rule "fires" and adds its THEN part as a new fact.
3. Keep going round until a full pass adds no new facts. A rule fires only once.
4. Several rules may suggest a class. The one with the highest priority wins.
5. Every rule that fired is remembered, so the answer can be explained.

Run it on its own to see three example cars explained:  python expert_system.py
"""

# ---------------------------------------------------------------------------
# THE RULES
# Each rule is written as: (name, priority, IF conditions, THEN conclusion)
#   - IF conditions: each fact must have one of the listed values.
#   - THEN conclusion: (fact, value) that the rule adds.
#   - Priority: a bigger number means a stronger rule.
# ---------------------------------------------------------------------------
RULES = [
    # Deal breakers: a buyer would turn these cars down straight away.
    ("R1 unsafe car is unacceptable", 100, {"safety": {"low"}}, ("class", "unacc")),
    ("R2 two-seater is unacceptable", 100, {"persons": {"2"}}, ("class", "unacc")),

    # Price: work out one overall price level from the buying price and the
    # maintenance (running) cost.
    ("R3 price very high", 50, {"buying": {"vhigh"}, "maint": {"vhigh", "high"}}, ("price", "very_high")),
    ("R4 price very high", 50, {"buying": {"high"}, "maint": {"vhigh"}}, ("price", "very_high")),
    ("R5 price low", 50, {"buying": {"low", "med"}, "maint": {"low", "med"}}, ("price", "low")),
    ("R6 price medium", 40, {"buying": {"high"}, "maint": {"high", "med", "low"}}, ("price", "medium")),
    ("R7 price medium", 40, {"buying": {"vhigh"}, "maint": {"med", "low"}}, ("price", "medium")),
    ("R8 price medium", 40, {"buying": {"low", "med"}, "maint": {"high", "vhigh"}}, ("price", "medium")),

    # Comfort: work out one comfort level from the boot size, seats and doors.
    ("R9 small boot means low comfort", 50, {"lug_boot": {"small"}}, ("comfort", "low")),
    ("R10 big boot and space for many", 50, {"lug_boot": {"big"}, "persons": {"more"}, "doors": {"3", "4", "5more"}}, ("comfort", "high")),
    ("R11 otherwise medium comfort", 10, {"lug_boot": {"med", "big"}}, ("comfort", "med")),

    # Final decision: use price, comfort and safety to choose the class.
    ("R12 very high price is unacceptable", 90, {"price": {"very_high"}}, ("class", "unacc")),
    ("R13 low comfort and only medium safety", 85, {"comfort": {"low"}, "safety": {"med"}}, ("class", "unacc")),
    ("R14 cheap, safe and comfortable", 70, {"price": {"low"}, "safety": {"high"}, "comfort": {"high"}}, ("class", "vgood")),
    ("R15 cheap, safe, medium comfort", 60, {"price": {"low"}, "safety": {"high"}, "comfort": {"med"}}, ("class", "good")),
    ("R16 cheap with medium safety", 55, {"price": {"low"}, "safety": {"med"}, "comfort": {"med", "high"}}, ("class", "good")),

    # Safety net: any car that got past the checks above is at least acceptable.
    ("R17 anything else passing the checks", 1, {"safety": {"med", "high"}}, ("class", "acc")),
]

DEFAULT_CLASS = "unacc"  # used only if no class rule fires at all


def get_priority(rule):
    """Return the priority number of a rule."""
    return rule[1]


def rule_matches(conditions, facts):
    """True if every IF part of the rule is true for these facts."""
    for fact_name, allowed_values in conditions.items():
        if facts.get(fact_name) not in allowed_values:
            return False
    return True


def pick_winner(class_suggestions):
    """Conflict resolution: the class suggested by the highest-priority rule wins.

    Each suggestion is (priority, class, rule name). max() compares priority
    first. Only R1 and R2 share a priority, and both say "unacc".
    """
    if not class_suggestions:
        return DEFAULT_CLASS, "default"
    priority, winning_class, winning_rule = max(class_suggestions)
    return winning_class, winning_rule


def run_rules(car, rules=RULES):
    """Forward chaining for one car.

    Returns: the final facts, the list of fired rule names (in order),
    and the class suggestions made by class rules.
    """
    facts = dict(car)          # working memory starts with the car's own details
    fired = []                 # names of rules that have fired (each fires once)
    class_suggestions = []     # (priority, class, rule name) from class rules
    strongest_first = sorted(rules, key=get_priority, reverse=True)

    something_new = True
    while something_new:       # keep going round until nothing new is added
        something_new = False
        for name, priority, conditions, (fact_name, value) in strongest_first:
            if name in fired:  # refraction: a rule never fires twice
                continue
            if rule_matches(conditions, facts):
                fired.append(name)
                if fact_name == "class":
                    class_suggestions.append((priority, value, name))
                elif fact_name not in facts:  # first answer for price/comfort wins
                    facts[fact_name] = value
                    something_new = True
    return facts, fired, class_suggestions


def infer(car, rules=RULES, trace=False):
    """Predict the class of one car (a dict such as {"safety": "low", ...}).

    With trace=True it also returns the fired rules and the deciding rule.
    """
    facts, fired, class_suggestions = run_rules(car, rules)
    label, deciding_rule = pick_winner(class_suggestions)
    if trace:
        return label, fired, deciding_rule
    return label


def explain(car, rules=RULES):
    """Return plain-English lines saying which rules fired and why."""
    facts, fired, class_suggestions = run_rules(car, rules)
    label, deciding_rule = pick_winner(class_suggestions)
    lines = []
    for name, priority, conditions, (fact_name, value) in rules:
        if name in fired:
            reasons = ", ".join(f"{k}={facts[k]}" for k in conditions)
            line = f"Rule {name.split()[0]} fired because {reasons}  ->  {fact_name}={value}"
            if fact_name != "class" and facts[fact_name] != value:
                line += f"  (ignored: {fact_name} was already {facts[fact_name]})"
            lines.append(line)
    lines.append(f"Answer: {label} (decided by {deciding_rule.split()[0]}, the strongest class rule that fired)")
    return lines


if __name__ == "__main__":
    example_cars = [
        {"buying": "low", "maint": "med", "doors": "4", "persons": "more", "lug_boot": "big", "safety": "high"},
        {"buying": "high", "maint": "high", "doors": "2", "persons": "4", "lug_boot": "med", "safety": "med"},
        {"buying": "med", "maint": "low", "doors": "4", "persons": "4", "lug_boot": "big", "safety": "low"},
    ]
    for number, car in enumerate(example_cars, 1):
        print(f"Car {number}: " + ", ".join(f"{k}={v}" for k, v in car.items()))
        for line in explain(car):
            print("  " + line)
        print()
