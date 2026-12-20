"""Which trained runs and evaluation outputs of the paper are present.

    python -m es_pinns.check_runs [--runs RUNS_DIR] [--results RESULTS_DIR]

Prints one line per group of trained models and per evaluation notebook, with
the number of required and available items. Nothing is loaded or computed.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from es_pinns.config import REPO_ROOT, load_config

SEEDS = range(5)


def _checkpoint_exists(run_dir: Path, stem: str) -> bool:
    return (run_dir / f"{stem}_best.pt").exists() or (run_dir / f"{stem}.pt").exists()


def training_status(runs_root: Path) -> list[dict]:
    """Required versus available checkpoints, per group of paper runs."""
    from es_pinns.experiments.low_data import format_fraction
    from es_pinns.runs import checkpoint_stem

    groups = []

    def add(name, notebook, dirs_and_stems):
        dirs = [(d, stem) for d, stem in dirs_and_stems]
        found = sum(_checkpoint_exists(d, stem) for d, stem in dirs)
        groups.append(dict(item=name, source=notebook, required=len(dirs), available=found))

    def seeds(setup, method, seed_list=SEEDS):
        stem = checkpoint_stem(method)
        return [(runs_root / setup / method / f"seed{s}", stem) for s in seed_list]

    add("ES-PINN, IEEE 30-bus restore", "training/train_es_pinn", seeds("case30_restore", "es_pinn"))
    add("Neural baselines", "training/train_baseline",
        [x for m in ("vanilla_pinn", "xpinn", "pi_deeponet") for x in seeds("case30_restore", m)])
    add("Component ablations", "training/train_ablation",
        [x for v in ("soft_chain", "state_only_hard_chain", "no_residual")
         for x in seeds("case30_restore", f"ablation_{v}")])
    add("Cross-system ES-PINNs (Fig. 3)", "training/train_es_pinn",
        [x for setup in ("case9", "case14", "case30") for x in seeds(setup, "es_pinn", [0])])

    low = load_config("case30_low_data")
    root = runs_root / "case30_low_data"
    separate = [(root / "separate" / format_fraction(f) / f"seed{s}" / f"ft{ft}", "pinn_model")
                for f in low["fractions"] for s in SEEDS for ft in low["families"]]
    moe = [(root / "moe" / format_fraction(f) / f"seed{s}", "pinn_moe_model")
           for f in low["fractions"] for s in SEEDS]
    add("Low-data, separate ES-PINNs", "training/train_low_data", separate)
    add("Low-data, MoE ES-PINN", "training/train_low_data", moe)
    return groups


# notebook -> (paper item, output file that the notebook writes last)
EVALUATION_OUTPUTS = {
    "evaluation/benchmark": ("Table 1 RMSE, supplement tables",
                             "tables/benchmark/case30_restore_table_manifest.json"),
    "evaluation/highres_cct": ("Table 1 CCT MAE",
                               "tables/highres_cct/case30_restore_highres_physical_cct_paper.tex"),
    "evaluation/ablation": ("Table 1 ablation rows", "tables/ablation"),
    "evaluation/runtime": ("Table 2", "tables/runtime/runtime_table_case30.tex"),
    "evaluation/low_data": ("Table 3", "tables/low_data/moe_low_data_multiseed_table.tex"),
    "evaluation/boundary_sensitivity": ("Fig. 3 insets, sensitivity error",
                                        "tables/case30_restore_sensitivity/sensitivity_summary_by_system.csv"),
    "evaluation/beta_sensitivity": ("Supplement beta figure",
                                    "figures/fig_beta_sensitivity_three_systems.pdf"),
    "evaluation/dae_timestep": ("Supplement DAE table",
                                "tables/dae_timestep/tab_dae_timestep_convergence.tex"),
    "figures/make_figures": ("Fig. 2-4", "figures/fig_main_stability_cct.pdf"),
}


def evaluation_status(results_root: Path) -> list[dict]:
    rows = []
    for notebook, (item, output) in EVALUATION_OUTPUTS.items():
        path = results_root / output
        done = path.exists() and (path.is_file() or any(path.glob("*.tex")))
        rows.append(dict(item=item, source=notebook, required=1, available=int(done)))
    return rows


def _status(row) -> str:
    if row["available"] >= row["required"]:
        return "ready"
    if row["available"] == 0:
        return "pending" if row["required"] == 1 else "missing all"
    return f"{row['required'] - row['available']} missing"


def report(runs_root: Path, results_root: Path) -> str:
    lines = []
    for title, rows in (("Trained models", training_status(runs_root)),
                        ("Evaluation outputs", evaluation_status(results_root))):
        width = max(len(r["item"]) for r in rows)
        lines.append(f"{title}")
        lines.append(f"  {'item':<{width}}  {'have':>9}  {'status':<12} notebook (paper/)")
        for r in rows:
            have = f"{r['available']}/{r['required']}"
            lines.append(f"  {r['item']:<{width}}  {have:>9}  {_status(r):<12} {r['source']}")
        lines.append("")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=Path, default=REPO_ROOT / "runs")
    parser.add_argument("--results", type=Path, default=REPO_ROOT / "results")
    args = parser.parse_args(argv)
    print(report(args.runs, args.results))


if __name__ == "__main__":
    main()
