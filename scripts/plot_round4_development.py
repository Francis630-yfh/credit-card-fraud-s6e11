"""Plot measured algorithms on the same reused development split."""
from __future__ import annotations
import json
import os
from pathlib import Path

os.environ["MPLCONFIGDIR"] = "/tmp/fraud-mpl"
ROOT = Path(__file__).resolve().parents[1]


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    out = ROOT / "outputs/round4"
    frame = pd.read_csv(out / "development_comparison.csv")
    candidates = frame[frame.type == "standalone"].sort_values("roc_auc")
    recipe = json.loads((out / "final_recipe.json").read_text())
    baseline = .9464421633017676
    fig, ax = plt.subplots(figsize=(12, 9))
    ax.barh(candidates.name, candidates.roc_auc, color="#4d88ba")
    ax.axvline(baseline, color="#555555", linestyle="--", label=f"Old blend: {baseline:.6f}")
    selected = recipe["selection"]["roc_auc"]
    ax.axvline(selected, color="#be4b43", linestyle="--", label=f"Frozen new blend: {selected:.6f}")
    ax.set(xlim=(candidates.roc_auc.min() - .00008, selected + .00012),
           xlabel="ROC-AUC (zoomed axis)", title="Same reused development split: all 17 measured configurations\nPost-selection screening; not Public scores or independent tests")
    for position, value in enumerate(candidates.roc_auc):
        ax.text(value + .000006, position, f"{value:.6f}", va="center", fontsize=8)
    ax.legend(loc="lower right")
    fig.tight_layout()
    (out / "figures").mkdir(exist_ok=True)
    fig.savefig(out / "figures/02_development_algorithms.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
