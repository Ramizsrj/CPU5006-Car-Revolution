# CPU5006 Assessment S1: Expert rules vs PRISM on the Car Evaluation dataset

Two rule-based AI systems, tested on the same cars. For a plain-English guide, see [HOW_IT_WORKS.md](HOW_IT_WORKS.md).

- `code/expert_system.py`: System A, 17 hand-written rules with forward chaining, priority conflict resolution and an explanation of every answer.
- `code/prism.py`: System B, PRISM rule induction (Cendrowska, 1987).
- `code/run_experiment.py`: 10-fold cross-validation, scores, Wilcoxon test, learning curve, charts. Writes everything to `results/`.
- `code/extra/`: the first PRISM version and the 30-run tie-break check used in one paragraph of the paper (optional).

Data: `data/car.data` (UCI Car Evaluation, Bohanec 1988, CC BY 4.0).

## Run
    pip install -r requirements.txt
    cd code
    python expert_system.py      # explains three example cars
    python prism.py              # shows the first 5 rules PRISM learns
    python run_experiment.py     # full experiment, writes results/ (about 30 s)

Optional, from `code/extra`: `python tiebreak_sensitivity.py` (about 2 minutes).

## AI-use declaration
Code was written with help from Claude (Anthropic), as allowed by the module brief. AI use is also commented at the top of each file.
