"""Self-contained data loader, 10 Hz 2D physics extractor, and leakage-free target builder.

All paths resolve relative to the repository root so `src/` has zero dependency
on archived exploration scripts.
"""
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

import duckdb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
LOCAL = DATA / "topic_review/30"

# Benjamin Robinson, Grinding the Mocks (2026-10-16), public release for BDB 2027
EDP_CACHE = DATA / "topic_review/24/edp.xlsx"
EDP_SOURCE = (
    "https://grindingthemocks.substack.com/api/v1/file/"
    "f462a372-f620-416d-ae4a-215cdab9a505.xlsx"
)
EDP_SHA256 = "bdebb37700fac2510a83a664d9956ea01f7b630093f365c3b722fe79c6ab7c92"

YEARS = (2023, 2024, 2025)
CORE_DRILLS = (
    "PASS_RUSH_DRILL",
    "RUN_THE_HOOP_DRILL",
    "FOUR_BAG_AGILITY_DRILL",
    "BODY_CONTROL_DRILL",
    "RUN_AND_CLUB_DRILL",
    "FRONT_START_WAVE_DRILL_AND_LATERAL_REACTION",
)
TRAD_COLS = [
    "combine_weight",
    "ten_yd_split",
    "forty",
    "vertical",
    "broad_jump",
    "three_cone",
    "short_shuttle",
]
PHYS_1D_SPEED_ONLY = ["rush_max_s", "all_max_s"]
PHYS_2D_COLS = ["all_max_s", "all_max_a", "all_max_cent", "hoop_max_a", "hoop_max_cent"]


def ensure_edp() -> Path:
    """Ensure the verified Grinding the Mocks EDP spreadsheet exists locally."""
    if not EDP_CACHE.exists():
        EDP_CACHE.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(EDP_SOURCE, timeout=45) as src:
            raw = src.read()
        if sha256(raw).hexdigest() != EDP_SHA256:
            raise ValueError("EDP download digest mismatch; check source file.")
        EDP_CACHE.write_bytes(raw)
    if sha256(EDP_CACHE.read_bytes()).hexdigest() != EDP_SHA256:
        raise ValueError("Cached EDP file digest mismatch.")
    return EDP_CACHE


def load_dl_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the 118 DL prospects and all identifiable regular-season DL pass-rush plays."""
    edp_path = ensure_edp()
    db = duckdb.connect()
    db.execute("set threads=4")
    db.read_csv(str(DATA / "players.csv"), na_values="NA").create_view("roster")
    db.read_csv(str(DATA / "combine_results.csv"), na_values="NA").create_view("combine")
    db.read_csv(str(DATA / "games.csv")).create_view("games")
    db.read_csv(
        str(DATA / "player_play.csv"), na_values=["NA", ""], dtype={"game_clock": "VARCHAR"}
    ).create_view("pp")
    db.execute(
        """
        CREATE TABLE market AS
        SELECT try_cast(nfl_id AS INT) AS nfl_id,
               draft_year::INT AS draft_year,
               position,
               edp,
               snapshot_note
        FROM read_xlsx(?)
        WHERE type = 'All'
        """,
        [str(edp_path)],
    )

    board = (
        db.sql(
            """
            SELECT r.nfl_id,
                   r.draft_year,
                   r.display_name,
                   c.combine_position AS pos,
                   c.ngs_final_score AS ngs,
                   pre.edp AS before_edp,
                   post.edp,
                   post.position AS market_pos,
                   r.draft_round,
                   r.draft_overall_pick
            FROM roster r
            JOIN combine c USING (nfl_id, draft_year)
            LEFT JOIN (
                SELECT * FROM market WHERE snapshot_note = '2 Weeks Pre-Combine'
            ) pre USING (nfl_id, draft_year)
            LEFT JOIN (
                SELECT * FROM market WHERE snapshot_note = '2 Weeks Post-Combine'
            ) post USING (nfl_id, draft_year)
            WHERE c.combine_position = 'DL'
            ORDER BY r.nfl_id
            """
        )
        .df()
        .set_index("nfl_id")
    )
    assert len(board) == 118 and board.index.is_unique

    plays = db.sql(
        """
        SELECT p.nfl_id,
               p.game_id,
               p.play_id,
               g.week,
               c.draft_year,
               g.season - c.draft_year AS year_offset,
               c.combine_position AS pos,
               p.lined_up_position AS spot,
               p.down,
               p.yards_to_go,
               p.player_get_off,
               p.time_to_pressure,
               p.quick_pressure,
               p.unblocked_pressure
        FROM pp p
        JOIN games g USING (game_id)
        JOIN combine c USING (nfl_id)
        WHERE c.combine_position = 'DL'
          AND g.season_type = 'REG'
          AND g.season - c.draft_year IN (0, 1)
          AND p.play_nullified_by_penalty = 'N'
          AND p.possession_team <> p.team_abbr
          AND p.pass_result IN ('C', 'I', 'IN', 'S', 'R')
          AND p.lined_up_position IN ('EDGE', 'INTERIOR_LINE')
          AND p.coverage_assignment = 'NO_ASSIGNMENT'
          AND p.blitzing = true
          AND p.unblocked_pressure IS NOT NULL
        ORDER BY p.nfl_id, g.season, p.game_id, p.play_id
        """
    ).df()
    assert not plays.duplicated(["nfl_id", "game_id", "play_id"]).any()
    plays["recorded"] = plays["time_to_pressure"].notna().astype(int)
    return board, plays


def extract_dl_drill_physics() -> pd.DataFrame:
    """Compute interpretable 2D kinematics from 6 core 10 Hz DL skill drills."""
    db = duckdb.connect()
    db.execute("set threads=4")
    drills_sql = ",".join(f"'{d}'" for d in CORE_DRILLS)
    q = f"""
    WITH raw AS (
        SELECT nfl_id, drill_name, event_id, time, s, a, dir,
               LAG(dir) OVER (PARTITION BY event_id ORDER BY time) AS prev_dir
        FROM read_csv_auto('{DATA / "combine_tracking.csv"}')
        WHERE entity_type = 'PLAYER'
          AND drill_type = 'SKILL_DRILLS_DL'
          AND drill_name IN ({drills_sql})
    ),
    step AS (
        SELECT *,
               CASE WHEN prev_dir IS NULL THEN 0.0
                    ELSE ABS(((dir - prev_dir + 540.0) % 360.0) - 180.0)
               END AS ddir
        FROM raw
    ),
    per_ev AS (
        SELECT nfl_id, drill_name, event_id,
               MAX(s) AS max_s,
               MAX(a) AS max_a,
               MAX(s * RADIANS(ddir) * 10.0) AS max_cent
        FROM step
        GROUP BY 1, 2, 3
    ),
    per_drill AS (
        SELECT nfl_id, drill_name,
               AVG(max_s) AS max_s,
               AVG(max_a) AS max_a,
               AVG(max_cent) AS max_cent
        FROM per_ev
        GROUP BY 1, 2
    )
    SELECT nfl_id,
           COUNT(DISTINCT drill_name) AS n_core_drills,
           AVG(max_s) AS all_max_s,
           AVG(max_a) AS all_max_a,
           AVG(max_cent) AS all_max_cent,
           AVG(CASE WHEN drill_name = 'RUN_THE_HOOP_DRILL' THEN max_s END) AS hoop_max_s,
           AVG(CASE WHEN drill_name = 'RUN_THE_HOOP_DRILL' THEN max_a END) AS hoop_max_a,
           AVG(CASE WHEN drill_name = 'RUN_THE_HOOP_DRILL' THEN max_cent END) AS hoop_max_cent,
           AVG(CASE WHEN drill_name = 'PASS_RUSH_DRILL' THEN max_s END) AS rush_max_s,
           AVG(CASE WHEN drill_name = 'PASS_RUSH_DRILL' THEN max_a END) AS rush_max_a
    FROM per_drill
    GROUP BY 1
    ORDER BY 1
    """
    return db.sql(q).df().set_index("nfl_id")


def build_feature_table(board: pd.DataFrame) -> pd.DataFrame:
    """Merge pre-draft combine table, opt-out flags, and 10 Hz 2D physics for all 118 DL."""
    comb = pd.read_csv(DATA / "combine_results.csv").set_index("nfl_id")
    keep = TRAD_COLS + [
        "combine_height",
        "arm_length",
        "bench_reps",
        "ngs_athleticism_score",
        "ngs_college_production_score",
        "ngs_final_score",
    ]
    feats = comb.loc[board.index, keep].astype(float)
    phys = extract_dl_drill_physics()
    df = board.join(feats).join(phys)
    df["n_core_drills"] = df["n_core_drills"].fillna(0).astype(int)
    df["skipped_40"] = df["forty"].isna()
    df["skipped_agility"] = df["three_cone"].isna() & df["short_shuttle"].isna()
    df["skipped_any_core"] = (
        df["forty"].isna() | df["three_cone"].isna() | df["short_shuttle"].isna()
    )
    df["eval_role"] = df["market_pos"].where(df["market_pos"].isin(["EDGE", "DT"]))
    return df


def with_context(frame: pd.DataFrame, key: str, as_of: int) -> pd.DataFrame:
    """Empirical-Bayes context adjustment (spot x down>=3 x yards_to_go>=7, prior=50).

    Strictly uses only past rookie cohorts (< as_of). Historical players are
    left out completely when computing their own expected reference.
    """
    assert as_of in (2024, 2025) and frame["draft_year"].le(as_of).all()
    g = frame.copy()
    g["role"] = g["spot"]
    g["set"] = g["down"].ge(3)
    g["situation"] = g["yards_to_go"].ge(7)
    cell = ["role", "set", "situation"]
    rookie = g[g["year_offset"].eq(0)]

    for y in (None, as_of):
        historical = y is None
        eligible = g["draft_year"].lt(as_of) if historical else g["draft_year"].eq(y)
        if not eligible.any():
            continue
        ref = rookie[rookie["draft_year"].lt(as_of)].assign(weight=1)
        cols_sum = [key, "weight"]

        def sums(cols):
            matched = g.loc[eligible, cols]
            grouped = ref.groupby(cols)[cols_sum].sum()
            values = matched.join(grouped, on=cols)[cols_sum].fillna(0)
            if historical:
                who = cols + ["nfl_id"]
                own = ref.groupby(who)[cols_sum].sum()
                values -= g.loc[eligible, who].join(own, on=who)[cols_sum].fillna(0)
            return values

        total = sums(["pos"])
        broad, narrow = sums(["role"]), sums(cell)
        fallback = total[key] / total["weight"]
        base = (broad[key] / broad["weight"].replace(0, np.nan)).fillna(fallback)
        avg = (narrow[key] + 50.0 * base) / (narrow["weight"] + 50.0)
        g.loc[eligible, "adj_" + key] = g.loc[eligible, key] - avg

    assert g["adj_" + key].notna().all()
    return g


def build_targets_as_of(plays: pd.DataFrame, year: int, cut: int = 50) -> pd.DataFrame:
    """Build strictly out-of-time context-adjusted rookie Q and G as of draft `year`."""
    r_sub = plays[plays["year_offset"].eq(0) & plays["draft_year"].le(year)].copy()
    r_adj = with_context(r_sub, "recorded", as_of=year)
    r_adj["q_play"] = 100.0 * r_adj["adj_recorded"]
    q_tbl = r_adj.groupby("nfl_id").agg(n_Q=("q_play", "size"), Q=("q_play", "mean"))
    q_tbl["elig_Q"] = q_tbl["n_Q"].ge(cut)

    g_sub = r_sub[r_sub["player_get_off"].notna()].copy()
    g_adj = with_context(g_sub, "player_get_off", as_of=year)
    g_adj["g_play"] = -1000.0 * g_adj["adj_player_get_off"]
    g_tbl = g_adj.groupby("nfl_id").agg(n_G=("g_play", "size"), G=("g_play", "mean"))
    g_tbl["elig_G"] = g_tbl["n_G"].ge(cut)

    return q_tbl.join(g_tbl, how="outer")


def spearman_rho(x: np.ndarray, y: np.ndarray) -> float:
    """Spearman rank correlation with midrank ties."""
    a = pd.Series(x, dtype=float).rank().to_numpy()
    b = pd.Series(y, dtype=float).rank().to_numpy()
    mask = np.isfinite(a) & np.isfinite(b)
    if mask.sum() < 3:
        return float("nan")
    a = a[mask] - a[mask].mean()
    b = b[mask] - b[mask].mean()
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float((a @ b) / denom) if denom > 0 else float("nan")


def fit_predict_ridge(
    X_tr: pd.DataFrame, X_te: pd.DataFrame, y_tr: np.ndarray, penalty: float = 1.0
) -> np.ndarray:
    """Standardized Ridge with training-only median fill and unpenalized intercept."""
    if X_tr.shape[1] == 0:
        return np.full(len(X_te), float(np.mean(y_tr)), dtype=float)
    med = X_tr.median().fillna(0.0)
    tr_fill = X_tr.fillna(med)
    mu = tr_fill.mean()
    sd = tr_fill.std(ddof=0)
    keep = sd > 1e-9
    if not keep.any():
        return np.full(len(X_te), float(np.mean(y_tr)), dtype=float)
    A = ((tr_fill.loc[:, keep] - mu[keep]) / sd[keep]).to_numpy(float)
    B = ((X_te.fillna(med).loc[:, keep] - mu[keep]) / sd[keep]).to_numpy(float)
    y_mean = float(np.mean(y_tr))
    n = len(y_tr)
    w = np.linalg.solve(A.T @ A + (n * penalty) * np.eye(A.shape[1]), A.T @ (y_tr - y_mean))
    return y_mean + B @ w


def pairwise_acc(df: pd.DataFrame, pred_col: str, true_col: str, min_gap: float) -> tuple[float, int]:
    """Same-role pairwise accuracy on pairs separated by >= min_gap on true outcome."""
    wins, total = 0.0, 0
    sub = df.dropna(subset=["eval_role", pred_col, true_col])
    for _, grp in sub.groupby("eval_role"):
        arr = grp[[pred_col, true_col]].to_numpy(float)
        for i in range(len(arr)):
            for j in range(i + 1, len(arr)):
                diff_t = arr[i, 1] - arr[j, 1]
                if abs(diff_t) < min_gap:
                    continue
                total += 1
                diff_p = arr[i, 0] - arr[j, 0]
                if diff_p * diff_t > 0:
                    wins += 1.0
                elif diff_p == 0:
                    wins += 0.5
    return (100.0 * wins / total if total > 0 else float("nan")), total


def paired_bootstrap_mae_diff(
    err_base: np.ndarray, err_new: np.ndarray, seed: int, draws: int = 10_000
) -> tuple[float, float, float, int, int]:
    """Return mean(err_base - err_new), 95% CI [lo, hi], n_improved, n_worse."""
    diff = err_base - err_new
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(draws, len(diff)))
    means = diff[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return float(diff.mean()), float(lo), float(hi), int((diff > 0).sum()), int((diff < 0).sum())
