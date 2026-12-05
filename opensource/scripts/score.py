"""Score a completed run against the fixed-precision geometry policy (no model calls).

Usage:  python scripts/score.py <run-dir>
The run directory must contain plan.json plus completed episodes/ (from run_plan).
Produces <run-dir>-reeval-v1/ with summary.json, episodes.csv, per_task.csv.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent / "src"))
sys.path.insert(0, str(ROOT.parent / "scripts"))

from reevaluate_formal_fixed_precision import reevaluate


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", help="run directory path (relative to opensource/)")
    args = parser.parse_args()
    run = ROOT / args.run
    policy = ROOT / "protocol" / "geometry_reevaluation_policy_v2.json"
    output = ROOT / (args.run + "-reeval-v1")
    if output.exists():
        raise FileExistsError(str(output))
    result = reevaluate(run, policy, output)
    print({
        "episodes": result["episodes"],
        "changed": result["changed_episodes"],
        "arms": {k: {"raw_correct": v["raw_correct"],
                     "reevaluated_correct": v["reevaluated_correct"]}
                 for k, v in result["arms"].items()},
    })


if __name__ == "__main__":
    main()
