"""Run the locked 4-level DL Combine-to-NFL baseline ladder and leakage checks.

Exports lightweight summary CSVs to `results/` (tracked in Git) and
player-level tables to `data/topic_review/30/` (gitignored).
"""
import numpy as np
import pandas as pd

from data_utils import (
    LOCAL,
    PHYS_1D_SPEED_ONLY,
    PHYS_2D_COLS,
    RESULTS,
    TRAD_COLS,
    build_feature_table,
    build_targets_as_of,
    fit_predict_ridge,
    load_dl_data,
    paired_bootstrap_mae_diff,
    pairwise_acc,
    spearman_rho,
)

MODELS = [
    ("B0_mean", []),
    ("B1_trad", TRAD_COLS),
    ("B2_ngs_ath", ["ngs_athleticism_score"]),
    ("B3_10hz_1d_spd", PHYS_1D_SPEED_ONLY),
    ("B3_10hz_2d", PHYS_2D_COLS),
    ("B2_plus_B3", ["ngs_athleticism_score"] + PHYS_2D_COLS),
    ("Ref_ngs_fin", ["ngs_final_score"]),
    ("Ref_plus_B3", ["ngs_final_score"] + PHYS_2D_COLS),
]

PENALTY = 1.0
SEED = 3001


def export_drill_signals(feats: pd.DataFrame, plays: pd.DataFrame) -> pd.DataFrame:
    """Descriptive cross-cohort correlation of Hoop/Pass-Rush 2D features with Q and G."""
    t25 = build_targets_as_of(plays, 2025)
    df = feats.join(t25[["Q", "elig_Q", "G", "elig_G"]])
    ok = df[df["elig_Q"].fillna(False)].copy()
    rows = []
    for scope, sub in [
        ("2023", ok[ok["draft_year"].eq(2023)]),
        ("2024", ok[ok["draft_year"].eq(2024)]),
        ("2025", ok[ok["draft_year"].eq(2025)]),
        ("all", ok),
        ("EDGE", ok[ok["eval_role"].eq("EDGE")]),
        ("DT", ok[ok["eval_role"].eq("DT")]),
    ]:
        for col in ["hoop_max_a", "hoop_max_cent", "all_max_a", "rush_max_s"]:
            s = sub.dropna(subset=[col, "Q"])
            r_q = spearman_rho(s[col].to_numpy(), s["Q"].to_numpy()) if len(s) >= 5 else np.nan
            s_g = sub.dropna(subset=[col, "G"])
            r_g = spearman_rho(s_g[col].to_numpy(), s_g["G"].to_numpy()) if len(s_g) >= 5 else np.nan
            rows.append(dict(scope=scope, feature=col, n=len(s), rho_Q=r_q, rho_G=r_g))
    sig = pd.DataFrame(rows)
    sig.to_csv(RESULTS / "drill_signal.csv", index=False, float_format="%.4f")
    return sig


def run_leakage_test(feats: pd.DataFrame, plays: pd.DataFrame) -> None:
    """Verify corrupting evaluation-year outcomes changes 0 training/test predictions."""
    for year in (2024, 2025):
        t_clean = build_targets_as_of(plays[plays["draft_year"].lt(year)], year)
        p_corrupt = plays.copy()
        mask = p_corrupt["draft_year"].ge(year)
        p_corrupt.loc[mask, "time_to_pressure"] = np.nan
        p_corrupt.loc[mask, "recorded"] = 0
        p_corrupt.loc[mask, "player_get_off"] = 9.999
        t_corrupt = build_targets_as_of(p_corrupt[p_corrupt["draft_year"].lt(year)], year)
        tr_ids = feats.index[feats["draft_year"].lt(year)]
        te_ids = feats.index[feats["draft_year"].eq(year)]
        for tgt, ecol in [("Q", "elig_Q"), ("G", "elig_G")]:
            tr_ok = tr_ids.intersection(t_clean.index[t_clean[ecol].fillna(False)])
            y1 = t_clean.loc[tr_ok, tgt].to_numpy(float)
            y2 = t_corrupt.loc[tr_ok, tgt].to_numpy(float)
            np.testing.assert_allclose(y1, y2, atol=0.0, rtol=0.0)
            for _, cols in MODELS:
                p1 = fit_predict_ridge(feats.loc[tr_ok, cols], feats.loc[te_ids, cols], y1, PENALTY)
                p2 = fit_predict_ridge(feats.loc[tr_ok, cols], feats.loc[te_ids, cols], y2, PENALTY)
                np.testing.assert_allclose(p1, p2, atol=0.0, rtol=0.0)


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    LOCAL.mkdir(parents=True, exist_ok=True)

    board, plays = load_dl_data()
    feats = build_feature_table(board)

    # 1. Opt-out coverage summary
    cov_rows = []
    buckets = [
        ("2023", feats[feats["draft_year"].eq(2023)]),
        ("2024", feats[feats["draft_year"].eq(2024)]),
        ("2025", feats[feats["draft_year"].eq(2025)]),
        ("all", feats),
        ("R1_R2", feats[feats["draft_round"].le(2)]),
        ("R3_R7", feats[feats["draft_round"].ge(3)]),
        ("UDFA", feats[feats["draft_round"].isna()]),
    ]
    for label, sub in buckets:
        cov_rows.append(
            dict(
                group=label,
                total_dl=len(sub),
                has_40=int(sub["forty"].notna().sum()),
                pct_40=100.0 * sub["forty"].notna().mean(),
                has_3cone=int(sub["three_cone"].notna().sum()),
                pct_3cone=100.0 * sub["three_cone"].notna().mean(),
                has_shuttle=int(sub["short_shuttle"].notna().sum()),
                pct_shuttle=100.0 * sub["short_shuttle"].notna().mean(),
                skipped_agility=int(sub["skipped_agility"].sum()),
                pct_skip_agility=100.0 * sub["skipped_agility"].mean(),
                has_skill_drills=int(sub["n_core_drills"].gt(0).sum()),
                pct_skill_drills=100.0 * sub["n_core_drills"].gt(0).mean(),
                has_hoop=int(sub["hoop_max_a"].notna().sum()),
                pct_hoop=100.0 * sub["hoop_max_a"].notna().mean(),
            )
        )
    cov_df = pd.DataFrame(cov_rows)
    cov_df.to_csv(RESULTS / "optout_coverage.csv", index=False, float_format="%.1f")

    # 2. Descriptive cross-cohort signals & leakage check
    export_drill_signals(feats, plays)
    run_leakage_test(feats, plays)

    # 3. Strictly out-of-time evaluation
    metric_rows, comp_rows, case_frames = [], [], []

    for year in (2024, 2025):
        past_targets = build_targets_as_of(plays[plays["draft_year"].lt(year)], year)
        eval_targets = build_targets_as_of(plays[plays["draft_year"].le(year)], year)

        tr_pool = feats.index[feats["draft_year"].lt(year)]
        te_pool = feats.index[feats["draft_year"].eq(year)]

        pred_frame = feats.loc[
            te_pool,
            [
                "draft_year",
                "display_name",
                "eval_role",
                "edp",
                "draft_round",
                "draft_overall_pick",
                "combine_weight",
                "forty",
                "three_cone",
                "short_shuttle",
                "ngs_athleticism_score",
                "ngs_final_score",
                "hoop_max_a",
                "hoop_max_cent",
                "all_max_a",
                "skipped_40",
                "skipped_agility",
                "skipped_any_core",
            ],
        ].copy()

        for target, ecol, min_gap in [("Q", "elig_Q", 2.0), ("G", "elig_G", 25.0)]:
            tr_ids = tr_pool.intersection(past_targets.index[past_targets[ecol].fillna(False)])
            y_tr = past_targets.loc[tr_ids, target].to_numpy(float)

            for mname, cols in MODELS:
                pred_frame[f"{target}_{mname}"] = fit_predict_ridge(
                    feats.loc[tr_ids, cols], feats.loc[te_pool, cols], y_tr, PENALTY
                )

            eval_df = pred_frame.join(eval_targets[[target, ecol, f"n_{target}"]])
            eval_ok = eval_df[eval_df[ecol].fillna(False)].copy()
            priced_ok = eval_ok[eval_ok["edp"].notna()].copy()
            opt_agil = eval_ok[eval_ok["skipped_agility"]].copy()
            opt_any = eval_ok[eval_ok["skipped_any_core"]].copy()

            for mname, _ in MODELS:
                pcol = f"{target}_{mname}"
                mae_all = float(np.mean(np.abs(eval_ok[pcol] - eval_ok[target])))
                rho_all = spearman_rho(eval_ok[pcol].to_numpy(), eval_ok[target].to_numpy())
                pw_all, n_pairs = pairwise_acc(eval_ok, pcol, target, min_gap)
                mae_priced = float(np.mean(np.abs(priced_ok[pcol] - priced_ok[target])))
                rho_priced = spearman_rho(priced_ok[pcol].to_numpy(), priced_ok[target].to_numpy())
                mae_opt_agil = (
                    float(np.mean(np.abs(opt_agil[pcol] - opt_agil[target])))
                    if len(opt_agil)
                    else np.nan
                )
                mae_opt_any = (
                    float(np.mean(np.abs(opt_any[pcol] - opt_any[target])))
                    if len(opt_any)
                    else np.nan
                )
                metric_rows.append(
                    dict(
                        target=target,
                        year=year,
                        train_n=len(tr_ids),
                        eval_n=len(eval_ok),
                        priced_n=len(priced_ok),
                        opt_agil_n=len(opt_agil),
                        opt_any_n=len(opt_any),
                        model=mname,
                        mae_all=mae_all,
                        rho_all=rho_all,
                        pw_acc=pw_all,
                        pw_pairs=n_pairs,
                        mae_priced=mae_priced,
                        rho_priced=rho_priced,
                        mae_opt_agil=mae_opt_agil,
                        mae_opt_any=mae_opt_any,
                    )
                )

            pairs_to_test = [
                ("B0_mean", "B3_10hz_2d"),
                ("B1_trad", "B3_10hz_2d"),
                ("B3_10hz_1d_spd", "B3_10hz_2d"),
                ("B2_ngs_ath", "B2_plus_B3"),
                ("Ref_ngs_fin", "Ref_plus_B3"),
            ]
            for idx_p, (base_m, new_m) in enumerate(pairs_to_test):
                for sub_name, sub_df in [("all", eval_ok), ("opt_agil", opt_agil)]:
                    e_base = np.abs(sub_df[f"{target}_{base_m}"] - sub_df[target]).to_numpy(float)
                    e_new = np.abs(sub_df[f"{target}_{new_m}"] - sub_df[target]).to_numpy(float)
                    gain, lo, hi, n_imp, n_wrs = paired_bootstrap_mae_diff(
                        e_base, e_new, seed=SEED + year * 10 + idx_p
                    )
                    comp_rows.append(
                        dict(
                            target=target,
                            year=year,
                            subset=sub_name,
                            n=len(sub_df),
                            base=base_m,
                            new=new_m,
                            mae_gain=gain,
                            ci_lo=lo,
                            ci_hi=hi,
                            improved=n_imp,
                            worse=n_wrs,
                        )
                    )

        full_out = pred_frame.join(eval_targets)
        full_out.to_csv(LOCAL / f"{year}_predictions.csv")

        ok_q = full_out[full_out["elig_Q"].fillna(False)].copy()
        ok_q["gain_B3_vs_B1"] = (ok_q["Q_B1_trad"] - ok_q["Q"]).abs() - (
            ok_q["Q_B3_10hz_2d"] - ok_q["Q"]
        ).abs()
        keep_case_cols = [
            "draft_year",
            "display_name",
            "eval_role",
            "edp",
            "draft_overall_pick",
            "forty",
            "three_cone",
            "short_shuttle",
            "hoop_max_a",
            "n_Q",
            "Q",
            "Q_B1_trad",
            "Q_B2_ngs_ath",
            "Q_B3_10hz_2d",
            "Q_B2_plus_B3",
            "gain_B3_vs_B1",
        ]
        s = ok_q.sort_values("gain_B3_vs_B1", ascending=False)[keep_case_cols]
        case_frames.append(pd.concat([s.head(5), s.tail(3)]))

    metrics_df = pd.DataFrame(metric_rows)
    comp_df = pd.DataFrame(comp_rows)
    metrics_df[metrics_df["target"].eq("Q")].to_csv(
        RESULTS / "metrics.csv", index=False, float_format="%.4f"
    )
    metrics_df[metrics_df["target"].eq("G")].to_csv(
        RESULTS / "getoff_diagnostics.csv", index=False, float_format="%.4f"
    )
    comp_df.to_csv(RESULTS / "paired_bootstrap.csv", index=False, float_format="%.4f")
    pd.concat(case_frames).to_csv(RESULTS / "cases.csv", index=True, float_format="%.3f")

    print("=== Primary Target Q (Pressure Over Expected) ===")
    print(
        metrics_df[metrics_df["target"].eq("Q")][
            ["year", "train_n", "eval_n", "model", "mae_all", "rho_all", "pw_acc", "mae_opt_agil"]
        ]
        .round(3)
        .to_string(index=False)
    )
    print("\n[OK] Leakage test passed. Summary CSVs saved to results/ and local tables to data/topic_review/30/.")


if __name__ == "__main__":
    main()
