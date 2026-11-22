# CPU5006 Assessment S1: Expert rules vs PRISM on the Car Evaluation dataset

Two rule-based AI systems:
- `expert_system.py` – System A: 17 hand-written production rules + forward-chaining inference engine with priority conflict resolution and an explanation trace.
- `prism.py` – System B: PRISM sequential covering rule induction (Cendrowska, 1987).
- `run_experiment.py` – 10-fold stratified cross-validation, metrics, Wilcoxon test, learning curve, charts.

Data: `data/car.data` (UCI Car Evaluation, Bohanec 1988, CC BY 4.0).

## Run
    pip install -r requirements.txt
    cd code
    python expert_system.py      # explains one example car
    python run_experiment.py     # full experiment, writes results/ (about 30 s)
    python tiebreak_sensitivity.py  # optional: spread of the original unsorted PRISM (prism_v1.py) over 30 runs

## AI-use declaration
Code was written with help from Claude (Anthropic), as allowed by the module brief. AI use is also commented at the top of each file.
