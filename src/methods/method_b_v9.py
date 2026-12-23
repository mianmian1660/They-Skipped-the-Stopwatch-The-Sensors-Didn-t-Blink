"""Method B: fixed V9 phase + auxiliary networks. Run from the repo root."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import data_utils as data

SEEDS = (17, 37, 77, 101, 151, 211, 307, 401)
OUTPUT = data.LOCAL / "methods" / "method_b_v9"


def hoop_features():
    """Find the strongest sustained turn per attempt, then take player medians."""
    tracks = data.duckdb.execute("""
        SELECT nfl_id, event_id, time, s, dir
        FROM read_csv_auto(?, nullstr=['NA',''])
        WHERE entity_type='PLAYER' AND drill_type='SKILL_DRILLS_DL'
          AND drill_name='RUN_THE_HOOP_DRILL'
        ORDER BY time
    """, [str(data.DATA / "combine_tracking.csv")]).df()
    rows = []
    for (pid, _), event in tracks.groupby(["nfl_id", "event_id"]):
        dt = pd.to_datetime(event.time).diff().dt.total_seconds().to_numpy()
        v = event.s.to_numpy(float)
        angle = np.deg2rad(event.dir.to_numpy(float))
        candidates = []
        for i in range(6, len(v) - 6):
            window = v[i-6:i+7]
            if not np.isfinite(window).all() or window[4:9].min() < 2:
                continue
            if not (np.abs(dt[i-5:i+7] - 0.1) < 0.01).all():
                continue
            # Wrap heading differences across 360 degrees.
            turn = abs(np.angle(np.exp(1j * (angle[i+2] - angle[i-2])))) / 0.4
            if np.isfinite(turn):
                candidates.append((turn * window[4:9].mean(), i))
        if candidates:
            curve, i = max(candidates)
            entry = v[i-6:i-2].mean()
            middle = v[i-1:i+2].mean()
            exit_speed = v[i+3:i+7].mean()
            rows.append((pid, middle / max(entry, 1.), (exit_speed - middle) / 0.45, curve))
    if not rows:
        raise ValueError("No valid hoop windows")
    return pd.DataFrame(rows, columns=["nfl_id", "retention", "burst", "curve"]).groupby("nfl_id").median()


def fit(train, labels, test, branch):
    cols = list(data.PHYS_2D_COLS)
    if branch == "phase":
        cols += ["retention", "burst", "curve"]
    mean = train[cols].mean()
    std = train[cols].std().clip(lower=0.001)
    if not np.isfinite(mean).all() or not np.isfinite(std).all():
        raise ValueError("Missing training feature statistics")

    def encode(frame):
        z = ((frame[cols] - mean) / std).fillna(0).clip(-3, 3)
        return torch.tensor(z.to_numpy(), dtype=torch.float32)

    x = encode(train)
    scale = labels.Q.std()
    target = torch.tensor((labels.Q.to_numpy() - labels.Q.mean()) / scale, dtype=torch.float32)
    # Role is used only in the training loss, never as a prediction input.
    role = train.eval_role.fillna("?").to_numpy()
    q = labels.Q.to_numpy()
    pairs = (q[:, None] - q >= 2) & (role[:, None] == role) & (role[:, None] != "?")
    aux = labels.G.where(labels.elig_G.fillna(False))
    mask = aux.notna().to_numpy().copy()
    if not pairs.any() or (branch == "aux" and not mask.any()):
        raise ValueError("Missing training pairs or get-off supervision")
    g = torch.tensor(((aux - aux.mean()) / aux.std()).fillna(0).to_numpy(), dtype=torch.float32)
    preds = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Linear(len(cols), 12), nn.ReLU(), nn.Dropout(0.15),
            nn.Linear(12, 6), nn.ReLU(), nn.Linear(6, 1),
        )
        # Keep the main branch dropout sequence identical across ablations.
        with torch.random.fork_rng(devices=[]):
            head = nn.Linear(6, 1)
        opt = torch.optim.AdamW([*net.parameters(), *head.parameters()], lr=0.01, weight_decay=0.05)
        for _ in range(24):
            h = net[:-1](x)
            p = net[-1](h).flatten()
            rank = F.softplus((p[None, :] - p[:, None])[pairs]).mean()
            loss = F.smooth_l1_loss(p, target) + 0.35 * rank
            if branch == "aux":
                loss += 0.3 * F.smooth_l1_loss(head(h).flatten()[mask], g[mask])
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            preds.append(net.eval()(encode(test)).flatten().numpy() * scale + labels.Q.mean())
    return pd.Series(np.mean(preds, axis=0), index=test.index, name="pred_Q")


def main():
    torch.set_num_threads(1)
    board, plays = data.load_dl_data()
    features = data.build_feature_table(board).join(hoop_features())
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for year, n_train, n_test in [(2024, 18, 37), (2025, 40, 44)]:
        history = plays[plays.draft_year < year]
        labels = data.build_targets_as_of(history, year)
        labels = labels[labels.elig_Q.fillna(False)]
        train = features.loc[labels.index]
        test = features[features.draft_year == year]
        if (len(train), len(test)) != (n_train, n_test) or not features.index.is_unique:
            raise ValueError(f"Unexpected cohort for {year}")
        if not train.draft_year.lt(year).all() or history.nfl_id.isin(test.index).any():
            raise ValueError("Cohort leakage")
        parts = {k: fit(train, labels, test, k) for k in ("phase", "aux")}
        pred = (parts["phase"] + parts["aux"]) / 2
        if not np.isfinite(pred).all() or not pred.index.equals(test.index):
            raise ValueError("Invalid predictions")
        pred.rename("pred_Q").to_csv(OUTPUT / f"{year}_preds.csv", index_label="nfl_id")
        print(f"{year}: train={len(train)}, predictions={len(pred)}, hoop={test.curve.count()}")


if __name__ == "__main__":
    main()
