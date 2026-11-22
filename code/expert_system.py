"""
System A: hand-crafted expert rule base with a forward-chaining inference engine.

AI-use declaration: this file was written with help from Claude (Anthropic), an AI
assistant, as allowed by the CPU5006 brief. The rules were written from domain
reasoning about what makes a car acceptable, NOT tuned on the test results.

How it works (plain English):
- Working memory holds facts, e.g. ("safety", "low").
- Each rule says: IF these facts are true THEN add this new fact.
- The engine keeps firing rules until nothing new can be added (forward chaining).
- If two rules want to set the class, the rule with the higher priority wins
  (conflict resolution). Every fired rule is recorded so the answer can be explained.
"""

# Each rule: (name, priority, conditions, conclusion)
# conditions: dict of fact -> set of allowed values
RULES = [
    # --- Hard "deal breaker" rules: a buyer would reject the car outright ---
    ("R1 unsafe car is unacceptable", 100, {"safety": {"low"}}, ("class", "unacc")),
    ("R2 two-seater is unacceptable", 100, {"persons": {"2"}}, ("class", "unacc")),

    # --- Intermediate concept: PRICE (buying + maintenance) ---
    ("R3 price very high", 50, {"buying": {"vhigh"}, "maint": {"vhigh", "high"}}, ("price", "very_high")),
    ("R4 price very high", 50, {"buying": {"high"}, "maint": {"vhigh"}}, ("price", "very_high")),
    ("R5 price low", 50, {"buying": {"low", "med"}, "maint": {"low", "med"}}, ("price", "low")),
    ("R6 price medium", 40, {"buying": {"high"}, "maint": {"high", "med", "low"}}, ("price", "medium")),
    ("R7 price medium", 40, {"buying": {"vhigh"}, "maint": {"med", "low"}}, ("price", "medium")),
    ("R8 price medium", 40, {"buying": {"low", "med"}, "maint": {"high", "vhigh"}}, ("price", "medium")),

    # --- Intermediate concept: COMFORT (doors, persons, boot) ---
    ("R9 small boot means low comfort", 50, {"lug_boot": {"small"}}, ("comfort", "low")),
    ("R10 big boot and space for many", 50, {"lug_boot": {"big"}, "persons": {"more"}, "doors": {"3", "4", "5more"}}, ("comfort", "high")),
    ("R11 otherwise medium comfort", 10, {"lug_boot": {"med", "big"}}, ("comfort", "med")),

    # --- Final decision rules ---
    ("R12 very high price is unacceptable", 90, {"price": {"very_high"}}, ("class", "unacc")),
    ("R13 low comfort and only medium safety", 85, {"comfort": {"low"}, "safety": {"med"}}, ("class", "unacc")),
    ("R14 cheap, safe and comfortable", 70, {"price": {"low"}, "safety": {"high"}, "comfort": {"high"}}, ("class", "vgood")),
    ("R15 cheap, safe, medium comfort", 60, {"price": {"low"}, "safety": {"high"}, "comfort": {"med"}}, ("class", "good")),
    ("R16 cheap with medium safety", 55, {"price": {"low"}, "safety": {"med"}, "comfort": {"med", "high"}}, ("class", "good")),
    ("R17 anything else passing the checks", 1, {"safety": {"med", "high"}}, ("class", "acc")),
]

DEFAULT_CLASS = "unacc"  # used only if no class rule fires


def infer(car, rules=RULES, trace=False):
    """Forward-chain over the rules for one car (a dict of attribute -> value)."""
    memory = dict(car)
    fired = []
    class_candidates = []
    changed = True
    while changed:
        changed = False
        # Look at rules in priority order so strong rules settle facts first
        for name, prio, cond, (fact, value) in sorted(rules, key=lambda r: -r[1]):
            if name in fired:
                continue
            if all(memory.get(k) in allowed for k, allowed in cond.items()):
                fired.append(name)
                if fact == "class":
                    class_candidates.append((prio, value, name))
                elif fact not in memory:  # first conclusion for a concept wins
                    memory[fact] = value
                    changed = True
    if class_candidates:
        prio, value, name = max(class_candidates)  # conflict resolution: highest priority
    else:
        value, name = DEFAULT_CLASS, "default"
    if trace:
        return value, fired, name
    return value


if __name__ == "__main__":
    example = {"buying": "low", "maint": "med", "doors": "4", "persons": "more",
               "lug_boot": "big", "safety": "high"}
    label, fired, winner = infer(example, trace=True)
    print("Prediction:", label)
    print("Rules fired:", fired)
    print("Deciding rule:", winner)
