"""Paired donor comparisons for the five-donor tonsil benchmark."""
from pathlib import Path

import numpy as np
import pandas as pd

from src.eval.metrics import CANONICAL_ENT

REFERENCE = "ENT-ProtDiff"
METRICS = {
    "pearson_all188": "pearson", "spearman_all188": "spearman",
    "cell_pearson": "cell_pearson", "rmse": "rmse",
    "ref_acc": "acc", "ref_macro_f1": "macro_f1",
}


def canonical_pearson(per_protein: pd.DataFrame) -> float:
    """Select by name after ranking. CD8a is the alternate label for CD8."""
    names = per_protein["protein"].replace({"CD8a": "CD8"})
    selected = per_protein.loc[names.isin(CANONICAL_ENT), "pearson"]
    if len(selected) != 19 or names[names.isin(CANONICAL_ENT)].nunique() != 19:
        raise ValueError("Expected exactly one row for each of the 19 canonical markers")
    if not np.isfinite(selected).all():
        raise ValueError("Non-finite canonical Pearson coefficient")
    return float(selected.mean())


def donor_means(raw: pd.DataFrame) -> pd.DataFrame:
    if raw.duplicated(["donor", "model", "seed"]).any():
        raise ValueError("Duplicate donor/model/seed")
    for (_, model), part in raw.groupby(["donor", "model"]):
        expected = {42} if model == "Seurat v4" else {42, 123, 2024}
        if set(part.seed) != expected or part.n_test_cells.nunique() != 1:
            raise ValueError(f"Inconsistent seeds or test size for {model}")
    if not np.isfinite(raw[list(METRICS)]).all().all():
        raise ValueError("Missing seed-level metrics")
    # Legacy runs used row positions after sorting. Require a named-panel provenance.
    valid = raw.get("can19_status", pd.Series("", index=raw.index)).isin(
        ["computed_by_name", "recomputed_by_name"]
    )
    raw = raw.assign(pearson_can19=raw.pearson_can19.where(valid))
    grouped = raw.groupby(["donor", "model"])
    means = grouped[list(METRICS) + ["ref_weighted_f1"]].mean()
    means["n_test_cells"] = grouped.n_test_cells.first()
    means["n_seeds"] = grouped.size()
    # Never present a partial set of seeds as a complete panel estimate.
    means["pearson_can19"] = grouped.pearson_can19.agg(lambda x: x.mean(skipna=False))
    return means.reset_index()


def summarize(means: pd.DataFrame) -> pd.DataFrame:
    ref = means[means.model == REFERENCE].set_index("donor", verify_integrity=True)
    if len(ref) != 5:
        raise ValueError("Expected 5 reference donors")
    rows = []
    for model, group in means.groupby("model", sort=False):
        sub = group.set_index("donor", verify_integrity=True).sort_index()
        if not sub.index.equals(ref.sort_index().index) or not (sub.n_test_cells == ref.sort_index().n_test_cells).all():
            raise ValueError(f"Unmatched test donors or cell counts for {model}")
        row = {"model": model, "n_donors": len(sub)}
        for key, label in METRICS.items():
            values = sub[key]
            if not np.isfinite(values).all():
                raise ValueError(f"Missing {key} for {model}")
            row[key + "_mean"] = values.mean()
            row[key + "_sd"] = values.std(ddof=1)
            ours = ref.loc[sub.index, key]
            wins = (ours < values if key == "rmse" else ours > values).sum()
            row["ent_win_rate_" + label] = "—" if model == REFERENCE else f"{wins}/{len(sub)}"
        if "pearson_can19" in sub:
            panel = sub.pearson_can19
            row["pearson_can19_n_donors"] = panel.count()
            row["pearson_can19_mean"] = panel.mean(skipna=False)
            row["pearson_can19_sd"] = panel.std(skipna=False, ddof=1)
        rows.append(row)
    return pd.DataFrame(rows).sort_values("pearson_all188_mean", ascending=False)


def write_tables(raw: pd.DataFrame, folder: Path) -> pd.DataFrame:
    means = donor_means(raw)
    summary = summarize(means)
    extra = folder / "multidonor_5_mcd_totalvi.csv"
    if extra.exists():
        full = pd.concat([means, pd.read_csv(extra)], ignore_index=True)
        if full.model.nunique() == 6 and len(full) == 30:
            summarize(full).to_csv(folder / "multidonor_6model_summary.csv", index=False)
    means.to_csv(folder / "multidonor_per_donor_means.csv", index=False)
    summary.to_csv(folder / "multidonor_5x3_summary.csv", index=False)
    return summary
