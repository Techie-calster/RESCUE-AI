"""
Train the Coordinator model.

    python -m src.rescue_ai.coordinator.train
    python -m src.rescue_ai.coordinator.train --train 12000 --seed 3

Pipeline (PDF section 15):
    1. simulate emergency states
    2. label each with the optimizer's decision
    3. train candidate model families, pick the best on validation data
    4. report final metrics on a held-out test set (never used for selection)
    5. save models/coordinator.joblib and models/coordinator_metrics.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .agent import DEFAULT_MODEL_PATH, CoordinatorAgent
from .evaluation import evaluate
from .model import FAMILIES, CoordinatorModel, TrainingSet
from .simulator import generate_states


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--train", type=int, default=8000, help="training scenarios")
    p.add_argument("--val", type=int, default=1500, help="validation scenarios")
    p.add_argument("--test", type=int, default=1500, help="held-out test scenarios")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--out", type=Path, default=DEFAULT_MODEL_PATH)
    args = p.parse_args(argv)

    # Disjoint seeds so the three sets never share a scenario.
    train_states = list(generate_states(args.train, seed=args.seed))
    val_states = list(generate_states(args.val, seed=args.seed + 1_000_003))
    test_states = list(generate_states(args.test, seed=args.seed + 2_000_029))

    print(f"Labelling {args.train} training scenarios with the optimizer...")
    data = TrainingSet.from_states(train_states)
    print(
        f"  incidents={len(data.X_incident)}  ambulance rows={len(data.X_ambulance)}  "
        f"hospital rows={len(data.X_hospital)}"
    )

    results, trained = {}, {}
    for family in FAMILIES:
        print(f"Training {family}...")
        model = CoordinatorModel.fit(data, family=family, seed=args.seed)
        val = evaluate(CoordinatorAgent(model=model), val_states)
        trained[family], results[family] = model, val
        print(
            f"  validation: mean regret {val['coordinator']['mean_regret']:.2f}, "
            f"priority acc {val['priority_accuracy']:.3f}, "
            f"hospital agree {val['hospital_agreement']:.3f}"
        )

    best = min(results, key=lambda f: results[f]["coordinator"]["mean_regret"])
    print(f"Selected: {best} (lowest validation regret)")
    model = trained[best]

    test = evaluate(CoordinatorAgent(model=model), test_states)
    model.meta["test_metrics"] = test
    model.meta["validation_metrics"] = results
    model.save(args.out)

    metrics_path = args.out.with_name("coordinator_metrics.json")
    metrics_path.write_text(json.dumps(
        {"selected_family": best, "validation": results, "test": test}, indent=2
    ))
    print(f"\nSaved model   -> {args.out}  ({args.out.stat().st_size / 1e6:.1f} MB)")
    print(f"Saved metrics -> {metrics_path}\n")
    print(json.dumps(test, indent=2))


if __name__ == "__main__":
    main()
