"""Unified scoreboard evaluator for parallel teammate methods.

Usage (two supported submission formats inside --dir):
  Mode A (Embeddings - recommended):
    Provide `2024_embeddings.csv` (all players <= 2024) and `2025_embeddings.csv`
    (all players <= 2025) with columns: nfl_id, z0, z1, ...
    (Each fold's embeddings must be learned ONLY from cohorts < fold_year.)
    This script automatically fits the exact same Ridge(penalty=1.0) on past
    cohorts, evaluates `Ours`, `B2 + Ours`, `B3 + Ours`, runs a same-role
    identity-swap sanity check, and exports top-3 historical movement comps.

  Mode B (Direct Predictions):
    Provide `2024_preds.csv` (37 DL in 2024) and `2025_preds.csv` (44 DL in 2025)
    with columns: nfl_id, pred_Q

Example:
  .venv/bin/python src/eval_submission.py --dir data/topic_review/30/methods/tcn_v1 --name TCN_v1
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from data_utils import (
    PHYS_2D_COLS,
    RESULTS,
    build_feature_table,
    build_targets_as_of,
    fit_predict_ridge,
    load_dl_data,
    paired_bootstrap_mae_diff,
    pairwise_acc,
    spearman_rho,
)

PENALTY = 1.0
SEED = 3001


def score_predictions(eval_ok: pd.DataFrame, pred_col: str) -> dict:
    opt = eval_ok[eval_ok["skipped_agility"]]
    mae_all = float(np.mean(np.abs(eval_ok[pred_col] - eval_ok["Q"])))
    mae_opt = float(np.mean(np.abs(opt[pred_col] - opt["Q"]))) if len(opt) else np.nan
    r_all = spearman_rho(eval_ok[pred_col].to_numpy(), eval_ok["Q"].to_numpy())
    pw, _ = pairwise_acc(eval_ok, pred_col, "Q", min_gap=2.0)
    return dict(mae_all=mae_all, mae_opt=mae_opt, rho=r_all, pw_acc=pw)


def swap_sanity_mae(eval_ok: pd.DataFrame, pred_col: str) -> float:
    """Average MAE when every player is swapped with every other same-role player."""
    errs = []
    for _, grp in eval_ok.dropna(subset=["eval_role"]).groupby("eval_role"):
        preds = grp[pred_col].to_numpy(float)
        trues = grp["Q"].to_numpy(float)
        n = len(grp)
        if n < 2:
            continue
        for i in range(n):
            other = np.delete(preds, i)
            errs.append(float(np.mean(np.abs(other - trues[i]))))
    return float(np.mean(errs)) if errs else float("nan")


def export_movement_comps(
    emb_df: pd.DataFrame,
    feats: pd.DataFrame,
    past_targets: pd.DataFrame,
    year: int,
    zcols: list[str],
    out_path: Path,
) -> None:
    """Find top-3 closest historical same-role players in standardized embedding space."""
    tr_ids = feats.index[feats["draft_year"].lt(year)].intersection(
        past_targets.index[past_targets["elig_Q"].fillna(False)]
    )
    te_ids = feats.index[feats["draft_year"].eq(year)]
    Z_tr = emb_df.loc[tr_ids, zcols].astype(float)
    mu, sd = Z_tr.mean(), Z_tr.std(ddof=0).replace(0, 1.0)
    Z_tr_s = (Z_tr - mu) / sd
    Z_te_s = (emb_df.loc[te_ids, zcols].astype(float) - mu) / sd

    rows = []
    for pid in te_ids:
        role = feats.at[pid, "eval_role"]
        cand = tr_ids[feats.loc[tr_ids, "eval_role"].eq(role)] if pd.notna(role) else tr_ids
        if len(cand) < 3:
            cand = tr_ids
        dists = np.linalg.norm(Z_tr_s.loc[cand].to_numpy() - Z_te_s.loc[pid].to_numpy(), axis=1)
        order = np.argsort(dists)[:3]
        for rank, idx in enumerate(order, start=1):
            ref_id = int(cand[idx])
            rows.append(
                dict(
                    year=year,
                    nfl_id=int(pid),
                    display_name=feats.at[pid, "display_name"],
                    role=role,
                    rank=rank,
                    comp_id=ref_id,
                    comp_name=feats.at[ref_id, "display_name"],
                    comp_Q=float(past_targets.at[ref_id, "Q"]),
                    dist=float(dists[idx]),
                )
            )
    pd.DataFrame(rows).to_csv(out_path, index=False, float_format="%.4f")


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate a teammate method on the v3.0 scoreboard.")
    ap.add_argument("--dir", required=True, type=Path, help="Folder with 2024/2025 CSVs.")
    ap.add_argument("--name", default=None, help="Display name on the scoreboard.")
    args = ap.parse_args()

    sub_dir = args.dir
    name = args.name or sub_dir.name
    emb_mode = (sub_dir / "2024_embeddings.csv").exists() and (sub_dir / "2025_embeddings.csv").exists()
    pred_mode = (sub_dir / "2024_preds.csv").exists() and (sub_dir / "2025_preds.csv").exists()
    if not (emb_mode or pred_mode):
        raise FileNotFoundError(
            f"Expected either {{2024,2025}}_embeddings.csv or {{2024,2025}}_preds.csv in {sub_dir}"
        )

    board, plays = load_dl_data()
    feats = build_feature_table(board)
    base_metrics = pd.read_csv(RESULTS / "metrics.csv")

    rows = []
    boot_rows = []

    for year in (2024, 2025):
        past_targets = build_targets_as_of(plays[plays["draft_year"].lt(year)], year)
        eval_targets = build_targets_as_of(plays[plays["draft_year"].le(year)], year)
        tr_ids = feats.index[feats["draft_year"].lt(year)].intersection(
            past_targets.index[past_targets["elig_Q"].fillna(False)]
        )
        te_ids = feats.index[feats["draft_year"].eq(year)]
        y_tr = past_targets.loc[tr_ids, "Q"].to_numpy(float)

        eval_df = feats.loc[te_ids, ["display_name", "eval_role", "skipped_agility"]].join(
            eval_targets[["Q", "elig_Q", "n_Q"]]
        )
        # Recompute B1, B2, B3 predictions directly for paired bootstrap comparison
        eval_df["pred_B1"] = fit_predict_ridge(
            feats.loc[tr_ids, ["combine_weight", "ten_yd_split", "forty", "vertical", "broad_jump", "three_cone", "short_shuttle"]],
            feats.loc[te_ids, ["combine_weight", "ten_yd_split", "forty", "vertical", "broad_jump", "three_cone", "short_shuttle"]],
            y_tr,
            PENALTY,
        )
        eval_df["pred_B2"] = fit_predict_ridge(
            feats.loc[tr_ids, ["ngs_athleticism_score"]],
            feats.loc[te_ids, ["ngs_athleticism_score"]],
            y_tr,
            PENALTY,
        )
        eval_df["pred_B3"] = fit_predict_ridge(
            feats.loc[tr_ids, PHYS_2D_COLS], feats.loc[te_ids, PHYS_2D_COLS], y_tr, PENALTY
        )

        variants = []
        if emb_mode:
            emb = pd.read_csv(sub_dir / f"{year}_embeddings.csv").set_index("nfl_id")
            zcols = [c for c in emb.columns if c != "nfl_id"]
            missing_tr = set(tr_ids) - set(emb.index)
            missing_te = set(te_ids) - set(emb.index)
            if missing_tr or missing_te:
                raise ValueError(
                    f"{year}_embeddings.csv missing IDs: train={len(missing_tr)}, eval={len(missing_te)}"
                )
            assert np.isfinite(emb.loc[tr_ids.union(te_ids), zcols].to_numpy(float)).all()
            eval_df["pred_ours"] = fit_predict_ridge(
                emb.loc[tr_ids, zcols], emb.loc[te_ids, zcols], y_tr, PENALTY
            )
            emb_suff = emb[zcols].add_suffix("_emb")
            X_b2_tr = feats.loc[tr_ids, ["ngs_athleticism_score"]].join(emb_suff.loc[tr_ids])
            X_b2_te = feats.loc[te_ids, ["ngs_athleticism_score"]].join(emb_suff.loc[te_ids])
            eval_df["pred_B2_plus_ours"] = fit_predict_ridge(X_b2_tr, X_b2_te, y_tr, PENALTY)

            X_b3_tr = feats.loc[tr_ids, PHYS_2D_COLS].join(emb_suff.loc[tr_ids])
            X_b3_te = feats.loc[te_ids, PHYS_2D_COLS].join(emb_suff.loc[te_ids])
            eval_df["pred_B3_plus_ours"] = fit_predict_ridge(X_b3_tr, X_b3_te, y_tr, PENALTY)
            variants = [
                (name, "pred_ours"),
                (f"B2+{name}", "pred_B2_plus_ours"),
                (f"B3+{name}", "pred_B3_plus_ours"),
            ]
            export_movement_comps(
                emb, feats, past_targets, year, zcols, sub_dir / f"{year}_comps.csv"
            )
        else:
            pr = pd.read_csv(sub_dir / f"{year}_preds.csv").set_index("nfl_id")
            missing_te = set(te_ids) - set(pr.index)
            if missing_te:
                raise ValueError(f"{year}_preds.csv missing {len(missing_te)} eval DL IDs.")
            assert np.isfinite(pr.loc[te_ids, "pred_Q"].to_numpy(float)).all()
            eval_df["pred_ours"] = pr.loc[te_ids, "pred_Q"].astype(float)
            variants = [(name, "pred_ours")]

        eval_ok = eval_df[eval_df["elig_Q"].fillna(False)].copy()
        for label, col in variants:
            s = score_predictions(eval_ok, col)
            swap_mae = swap_sanity_mae(eval_ok, col)
            rows.append(dict(year=year, method=label, **s, swap_mae=swap_mae))

        # Bootstrap vs B1, B2, B3 for main prediction
        for idx, (bname, bcol) in enumerate([("B1_trad", "pred_B1"), ("B3_10hz_2d", "pred_B3")]):
            e_b = np.abs(eval_ok[bcol] - eval_ok["Q"]).to_numpy(float)
            e_n = np.abs(eval_ok["pred_ours"] - eval_ok["Q"]).to_numpy(float)
            g, lo, hi, imp, wrs = paired_bootstrap_mae_diff(e_b, e_n, seed=SEED + year * 10 + idx)
            boot_rows.append(
                dict(year=year, compare=f"{name} vs {bname}", mae_gain=g, ci_lo=lo, ci_hi=hi, improved=imp, worse=wrs)
            )

    res_df = pd.DataFrame(rows)
    res_df.to_csv(sub_dir / "scoreboard.csv", index=False, float_format="%.4f")

    # Display unified scoreboard alongside locked baselines
    ref_models = ["B1_trad", "B2_ngs_ath", "B3_10hz_2d", "B2_plus_B3"]
    ref = base_metrics[base_metrics["model"].isin(ref_models)][
        ["year", "model", "mae_all", "mae_opt_agil", "rho_all", "pw_acc"]
    ].rename(columns={"model": "method", "mae_opt_agil": "mae_opt", "rho_all": "rho"})

    combined = pd.concat([ref, res_df[["year", "method", "mae_all", "mae_opt", "rho", "pw_acc"]]])
    summary = (
        combined.groupby("method", sort=False)[["mae_all", "mae_opt", "rho", "pw_acc"]]
        .mean()
        .reset_index()
    )

    print(f"=== Scoreboard: {name} vs Locked Baselines (Per Year) ===")
    print(combined.sort_values(["year", "mae_all"]).round(3).to_string(index=False))
    print("\n=== 2-Year Average Scoreboard ===")
    print(summary.round(3).to_string(index=False))
    print("\n=== Identity-Swap Sanity Check (swap_mae should be WORSE than mae_all) ===")
    print(res_df[["year", "method", "mae_all", "swap_mae"]].round(3).to_string(index=False))
    print("\n=== Paired Bootstrap vs B1 & B3 (positive = lower MAE) ===")
    print(pd.DataFrame(boot_rows).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
