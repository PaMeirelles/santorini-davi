"""Results of a Keyd training run, one line per variant, with the 8.1.x Neptune-head controls.

Usage: python keyd_report.py RUN
"""
import json
import sys
from pathlib import Path

from keyd_weights import FROZEN
from policy_ablation_data import read_json

CONTROLS = (("Davi_8.1.1_Bis unweighted", "small"), ("Davi_8.1.3_Bis linear, Dec 5 ladder", "small-elo"))


def line(label, metrics, extra=""):
    last = metrics[-1]
    a = last["validation"]["all"]
    text = (f"{label}: epoch {last['epoch']}, validation policy CE {a['policy_ce']:.4f}, "
            f"policy accuracy {100 * a['policy_accuracy']:.2f}%, value loss {a['value_loss']:.4f}")
    if "own_weighting" in last["validation"]:
        best = min(metrics, key=lambda r: r["validation"]["own_weighting"]["combined_loss"])
        text += (f"; own-weighting policy CE {last['validation']['own_weighting']['policy_ce']:.4f}, best epoch "
                 f"{best['epoch']} at {best['validation']['own_weighting']['policy_ce']:.4f}")
    return text + extra


def main():
    run = Path(sys.argv[1]).resolve()
    recipe = read_json(run / "run-manifest.json")
    print(f"Keyd run {run.name}, ladder {Path(recipe['ladder']).parents[1].name}")
    for label, name in CONTROLS:
        print(line(label, read_json(FROZEN / "training" / name / "metrics.json")))
    for v in recipe["variants"]:
        path = run / v["name"] / "metrics.json"
        extra = f", effective sample {100 * v['effective_sample_fraction']:.0f}%"
        print(line(f"{v['engine']} {v['weighting']}", read_json(path), extra) if path.exists()
              else f"{v['engine']} {v['weighting']}: not trained yet{extra}")


if __name__ == "__main__":
    main()
