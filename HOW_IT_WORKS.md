# How it works

A plain-English guide to the code for CPU5006 Assessment S1.

## What the project does

The project compares two rule-based AI systems on the same job: deciding how acceptable a car is to a buyer. The data is the UCI Car Evaluation dataset (Bohanec, 1988), with 1,728 cars. Each car has six details:

| Detail | Meaning | Values |
|---|---|---|
| buying | buying price | vhigh, high, med, low |
| maint | maintenance (running) cost | vhigh, high, med, low |
| doors | number of doors | 2, 3, 4, 5more |
| persons | number of seats | 2, 4, more |
| lug_boot | boot size | small, med, big |
| safety | safety rating | low, med, high |

Each car has one of four classes (answers): unacc (unacceptable), acc (acceptable), good, vgood (very good).

- **System A** (`code/expert_system.py`) uses 17 rules written by hand, the way a human expert would.
- **System B** (`code/prism.py`) uses PRISM, which learns its own rules from example cars.

`code/run_experiment.py` tests both systems in the same fair way and saves the tables and charts in `results/`.

## How System A works

System A is an **expert system**: a program that makes decisions with IF-THEN rules written by a person. It uses **forward chaining**, which means: start from the facts you know and keep applying rules to work out new facts until nothing new appears.

The 17 rules come in four groups:

1. **Deal breakers** (R1, R2): low safety or only 2 seats means unacceptable.
2. **Price** (R3 to R8): combine buying price and running cost into one price level (low, medium or very high).
3. **Comfort** (R9 to R11): combine boot size, seats and doors into one comfort level (low, med or high).
4. **Final decision** (R12 to R17): use price, comfort and safety to pick the class.

Each rule has a **priority** (a number). Rules are tried strongest first. A rule can only fire once (this is called **refraction**). If several rules suggest a class, the one with the highest priority wins (this is called **conflict resolution**). For price and comfort, the first rule to give an answer wins.

### Worked example

The car: buying=low, maint=med, doors=4, persons=more, lug_boot=big, safety=high.

- R5 fires because buying=low and maint=med, so **price=low**.
- R10 fires because lug_boot=big, persons=more and doors=4, so **comfort=high**.
- R11 also matches (boot is big), but comfort is already set, so it is ignored.
- R14 fires because price=low, safety=high and comfort=high, so it suggests **vgood** (priority 70).
- R17 fires because safety=high, so it suggests **acc** (priority 1).
- R14 has the higher priority, so the answer is **vgood**.

Type `python expert_system.py` to see this explanation and two more cars.

## How System B (PRISM) learns a rule

PRISM (Cendrowska, 1987) is a **rule induction** method: it builds rules from examples instead of being told them. For each class it does this:

1. Start with an empty rule: IF (nothing) THEN the class.
2. Try every possible condition, such as safety=high. Pick the one where the biggest share of matching cars really have that class. If two are equal, pick the one that matches more of them. If still equal, pick the first in a fixed order (attribute order, then alphabetical value).
3. Add that condition and repeat until the rule is 100% right on the training cars.
4. Save the rule, remove the cars it covers, and start a new rule until none of that class are left.

Rarer classes are learned first. To predict, PRISM checks its rules from the top and uses the first one that matches. If none match, it answers the most common class (unacc).

### Tiny worked example

Five made-up cars, learning rules for "good":

| Car | safety | persons | class |
|---|---|---|---|
| 1 | high | more | good |
| 2 | high | 4 | good |
| 3 | high | 2 | bad |
| 4 | low | more | bad |
| 5 | low | 4 | bad |

- First condition: safety=high matches cars 1, 2, 3, and 2 of 3 are good (67%). Nothing beats that, so the rule is IF safety=high.
- It is not 100% yet (car 3 is bad). Next condition: persons=4 and persons=more both give 1 of 1 (100%). It is a tie, so the alphabetical order picks persons=4.
- Rule 1: **IF safety=high AND persons=4 THEN good**. Car 2 is now covered and removed.
- Repeat for car 1. Now safety=high and persons=more tie (1 of 2 each), and persons comes first in the attribute order, so Rule 2 is **IF persons=more AND safety=high THEN good**.

Type `python prism.py` to see the first 5 rules PRISM learns from all 1,728 cars.

## How the test works

**10-fold cross-validation** means the cars are split into 10 equal parts (each with the same mix of classes). Ten times over, PRISM learns from 9 parts and both systems are tested on the part that was left out. So every car is tested once, and never by a PRISM model that saw it during learning. The split uses a fixed seed (42), so it is the same every time.

What each score means:

- **Accuracy**: the share of cars given the right class.
- **Recall** for a class: of the cars that really are that class, the share the system found. For example, vgood recall is how many of the very good cars were spotted.
- **Macro-F1**: an average score over the four classes where each class counts the same, however rare it is. F1 combines recall with precision (of the cars the system called that class, the share that were right). This matters here because 70% of cars are unacc, so a system can get high accuracy while missing the rare classes.
- **Wilcoxon signed-rank test**: a check on whether the gap between the two systems across the 10 folds is bigger than chance. A p-value under 0.05 is the usual line for "significant".
- **Learning curve**: PRISM is trained on 5% up to 90% of the cars to see how much data it needs to catch up with the expert rules.

Main results: the expert rules have higher accuracy (0.899 against 0.846, p = 0.016). PRISM has higher macro-F1 (0.718 against 0.653) but the gap is not significant (p = 0.065). PRISM is much better at finding vgood cars (recall 0.733 against 0.186).

## How to run it on Windows

Install Python 3 from python.org first (tick "Add Python to PATH"). Then open Command Prompt in the project folder and type:

    pip install -r requirements.txt
    cd code
    python expert_system.py
    python run_experiment.py

`expert_system.py` explains three example cars. `run_experiment.py` takes about 30 seconds, prints the numbers and a short summary, and writes all tables and charts into `results/`.

Optional: `code/extra/` holds the first version of PRISM and a script that re-runs it 30 times (`cd extra` then `python tiebreak_sensitivity.py`, about 2 minutes). This backs up one paragraph in the paper.

## Questions your lecturer might ask

**Why are there two systems?**
To compare rules written by a person with rules learned from data, on exactly the same cars.

**What is forward chaining?**
Starting from the known facts and firing any rule whose IF part is true, adding its THEN part as a new fact, until nothing new can be added.

**What happens if two rules disagree?**
Each rule has a priority. The class from the highest-priority rule that fired wins. For example, R1 (unsafe car, priority 100) beats R17 (priority 1).

**Why does PRISM have so many more rules (about 218 against 17)?**
PRISM only knows the examples, so it needs many small, exact rules. A person can use ideas like "price" and "comfort" to say the same thing in fewer rules.

**Why is accuracy not enough?**
Most cars are unacc, so a system that is good on unacc gets high accuracy even if it misses the rare classes. Macro-F1 and per-class recall show how well each class is handled.

**Would you get the same results if you ran it again?**
Yes. The folds use seed 42 and PRISM breaks ties in sorted order, so every run gives the same numbers. The first version of PRISM did not sort, and the check in `code/extra/` shows how much that moved the results over 30 runs.
