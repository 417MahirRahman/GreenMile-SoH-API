"""GreenMile SoH model comparison (report Sections 3.7 to 3.11, 5.2 to 5.5 and Appendix E).

Five models x seven feature sets, each tested on a NASA cell that was not used for training:
  dev       leave-one-battery-out on B0005, B0006, B0007 (used to choose the model)
  rotation  each of the four cells held out in turn (the main result, Table 5.4)
Neural models run with five seeds, Ridge once. That is 1,029 runs; results/runs.csv holds them all.

  python greenmile_evaluation.py tables                     print the report tables from results/runs.csv
  python greenmile_evaluation.py check  --data DIR          re-run every Ridge row and compare it with runs.csv
  python greenmile_evaluation.py wear   --data DIR          Ridge error inside and below the trained SoH range
  python greenmile_evaluation.py run    --data DIR --out F  re-run everything (CPU, slow)
  python greenmile_evaluation.py export --data DIR --out F  fit the deployed Ridge model and write its JSON file

DIR holds the NASA files B0005.mat, B0006.mat, B0007.mat and B0018.mat (see README.md).
"""
import argparse, json, os, random
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np, pandas as pd, scipy.io
import torch, torch.nn as nn
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

DEV = ["B0005", "B0006", "B0007"]
UNSEEN = "B0018"
CELLS = DEV + [UNSEEN]
SEEDS = range(5)
SEQ_LEN, HIDDEN, DROPOUT = 10, 64, 0.20
LR, MAX_EPOCHS, PATIENCE, WARMUP = 1e-3, 3000, 250, 100
VAL_FRACTION = 0.10
DEVICE = torch.device("cpu")
RUNS = Path(__file__).parent / "results" / "runs.csv"

CYCLE, CURRENT, DURATION = "discharge_cycle", "current_abs_mean_a", "discharge_duration_s"
ALL7 = [CYCLE, "voltage_mean_v", "voltage_min_v", CURRENT, "temperature_mean_c", "temperature_max_c", DURATION]
without = lambda *drop: [f for f in ALL7 if f not in drop]
FEATURE_SETS = {
    "all7": ALL7, "no_cycle": without(CYCLE), "no_duration": without(DURATION),
    "five": without(CYCLE, DURATION), "four": without(CYCLE, DURATION, CURRENT),
    "cycle_only": [CYCLE], "duration_only": [DURATION],
}
MODELS = ["Ridge", "GRU", "LSTM", "TCN", "MLP"]
SELECTED = "four"  # Ridge on these features is the deployed model


# ---------------------------------------------------------------- data
def cycle_type(cycle):
    value = cycle["type"][0]
    return str(value.flat[0] if isinstance(value, np.ndarray) else value)


def load_cell(path, name):
    """One row of features per discharge cycle. SoH = capacity / capacity of the first cycle (Eq. 2.1)."""
    rows = []
    for cycle in scipy.io.loadmat(path)[name]["cycle"][0, 0][0]:
        if cycle_type(cycle) != "discharge":
            continue
        data = cycle["data"][0, 0]
        cols = [np.asarray(data[k][0], float).squeeze() for k in ("Current_measured", "Voltage_measured", "Temperature_measured", "Time")]
        a = np.stack([c[:min(map(len, cols))] for c in cols])
        a = a[:, np.isfinite(a).all(axis=0)]
        a = a[:, np.argsort(a[3])]
        a = a[:, np.r_[True, np.diff(a[3]) > 0]]
        # Discharging samples only (current below -0.1 A), the same rule as the backend. Each NASA
        # recording goes on after the discharge stops, and that rest must not enter the features.
        current, voltage, temperature, time = a[:, a[0] < -0.1]
        rows.append({CYCLE: len(rows) + 1.0, "capacity_ah": np.trapezoid(np.abs(current), time) / 3600,
                     "voltage_mean_v": voltage.mean(), "voltage_min_v": voltage.min(), CURRENT: np.abs(current).mean(),
                     "temperature_mean_c": temperature.mean(), "temperature_max_c": temperature.max(), DURATION: time[-1] - time[0]})
    df = pd.DataFrame(rows)
    df["soh"] = df.capacity_ah / df.capacity_ah.iloc[0]
    return df


def load_cells(folder):
    return {name: load_cell(Path(folder) / f"{name}.mat", name) for name in CELLS}


# ---------------------------------------------------------------- models
class RNN(nn.Module):
    def __init__(s, f, kind):
        super().__init__(); s.r = (nn.LSTM if kind == "LSTM" else nn.GRU)(f, HIDDEN, batch_first=True)
        s.d = nn.Dropout(DROPOUT); s.fc = nn.Linear(HIDDEN, 1)
    def forward(s, x): o, _ = s.r(x); return s.fc(s.d(o[:, -1])).squeeze(-1)

class MLP(nn.Module):
    def __init__(s, f):
        super().__init__()
        s.n = nn.Sequential(nn.Flatten(), nn.Linear(SEQ_LEN * f, 128), nn.ReLU(), nn.Dropout(DROPOUT),
                            nn.Linear(128, 64), nn.ReLU(), nn.Dropout(DROPOUT), nn.Linear(64, 1))
    def forward(s, x): return s.n(x).squeeze(-1)

class Chomp(nn.Module):
    def __init__(s, n): super().__init__(); s.n = n
    def forward(s, x): return x[:, :, :-s.n] if s.n else x

class Block(nn.Module):
    def __init__(s, i, o, k, dil):
        super().__init__(); p = (k - 1) * dil
        s.net = nn.Sequential(nn.Conv1d(i, o, k, padding=p, dilation=dil), Chomp(p), nn.ReLU(), nn.Dropout(DROPOUT),
                              nn.Conv1d(o, o, k, padding=p, dilation=dil), Chomp(p), nn.ReLU(), nn.Dropout(DROPOUT))
        s.down = nn.Conv1d(i, o, 1) if i != o else nn.Identity()
    def forward(s, x): return torch.relu(s.net(x) + s.down(x))

class TCN(nn.Module):
    def __init__(s, f):
        super().__init__(); s.t = nn.Sequential(Block(f, 64, 3, 1), Block(64, 64, 3, 2)); s.fc = nn.Linear(64, 1)
    def forward(s, x): return s.fc(s.t(x.transpose(1, 2))[:, :, -1]).squeeze(-1)

def build(name, f):
    return RNN(f, name) if name in ("LSTM", "GRU") else MLP(f) if name == "MLP" else TCN(f)


# ---------------------------------------------------------------- folds and training
def windows(X, y):
    idx = range(SEQ_LEN - 1, len(X))
    return (np.stack([X[i - SEQ_LEN + 1:i + 1] for i in idx]).astype(np.float32), y[SEQ_LEN - 1:].astype(np.float32))

def make_fold(cells, train_bats, test_bat, feats):
    """Train on the first 90% of each training battery, validate on its last 10%
    (validation windows may look back into the training cycles), test on the whole held-out battery."""
    tr, va = {}, {}
    for b in train_bats:
        df = cells[b]; cut = int(np.floor(len(df) * (1 - VAL_FRACTION)))
        tr[b] = df.iloc[:cut]; va[b] = df.iloc[cut - SEQ_LEN + 1:]
    sc = StandardScaler().fit(pd.concat([tr[b][feats] for b in train_bats]))
    W = lambda df: windows(sc.transform(df[feats]), df.soh.to_numpy())
    Xtr, ytr = map(np.concatenate, zip(*[W(tr[b]) for b in train_bats]))
    Xv, yv = map(np.concatenate, zip(*[W(va[b]) for b in train_bats]))
    Xt, yt = W(cells[test_bat])
    return Xtr, ytr, Xv, yv, Xt, yt

def train_nn(name, Xtr, ytr, Xv, yv, seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    m = build(name, Xtr.shape[2]).to(DEVICE)
    opt = torch.optim.Adam(m.parameters(), lr=LR)
    T = lambda a: torch.tensor(a, dtype=torch.float32, device=DEVICE)
    Xtr_t, ytr_t, Xv_t = T(Xtr), T(ytr), T(Xv)
    best, state, best_ep, wait = np.inf, None, 0, 0
    for ep in range(1, MAX_EPOCHS + 1):
        m.train(); opt.zero_grad(); nn.functional.mse_loss(m(Xtr_t), ytr_t).backward(); opt.step()
        if ep < WARMUP: continue                     # never select an untrained checkpoint
        m.eval()
        with torch.no_grad(): v = mean_squared_error(yv, m(Xv_t).cpu().numpy())
        if v < best - 1e-10: best, best_ep, wait = v, ep, 0; state = {k: t.detach().clone() for k, t in m.state_dict().items()}
        else: wait += 1
        if wait >= PATIENCE: break
    m.load_state_dict(state); m.eval()
    return m, best_ep

def predict(m, X):
    with torch.no_grad(): return m(torch.tensor(X, dtype=torch.float32, device=DEVICE)).cpu().numpy()

def scores(y, p):
    return dict(RMSE=float(np.sqrt(mean_squared_error(y, p))), MAE=float(mean_absolute_error(y, p)), R2=float(r2_score(y, p)))


# ---------------------------------------------------------------- runs
def all_jobs():
    folds = [("dev", test, [c for c in DEV if c != test]) for test in DEV]
    folds += [("rotation", test, [c for c in CELLS if c != test]) for test in CELLS]
    return [(scheme, train, test, fs, model, seed) for model in MODELS for scheme, test, train in folds
            for fs in FEATURE_SETS for seed in ([0] if model == "Ridge" else SEEDS)]


def run_job(cells, job):
    scheme, train, test, fs, model, seed = job
    Xtr, ytr, Xv, yv, Xt, yt = make_fold(cells, train, test, FEATURE_SETS[fs])
    if model == "Ridge":  # uses the latest cycle only
        epoch, p = 0, Ridge(alpha=1.0).fit(Xtr[:, -1, :], ytr).predict(Xt[:, -1, :])
    else:
        net, epoch = train_nn(model, Xtr, ytr, Xv, yv, seed)
        p = predict(net, Xt)
    return dict(scheme=scheme, test=test, features=fs, model=model, seed=seed, best_epoch=epoch, **scores(yt, p))


def _start(folder):
    global _CELLS
    torch.set_num_threads(1)
    _CELLS = load_cells(folder)


def _work(job):
    return run_job(_CELLS, job)


def run_all(folder, workers):
    with Pool(workers, _start, (folder,)) as pool:
        return pd.DataFrame(pool.imap(_work, all_jobs()))


def check_ridge(cells, runs):
    """Largest difference between fresh Ridge results and the saved ones."""
    fresh = pd.DataFrame(run_job(cells, j) for j in all_jobs() if j[4] == "Ridge")
    both = fresh.merge(runs[runs.model == "Ridge"], on=["scheme", "test", "features", "model"], suffixes=("", "_saved"))
    assert len(both) == len(fresh) == 49
    return float(max((both[m] - both[m + "_saved"]).abs().max() for m in ("RMSE", "MAE", "R2")))


# ---------------------------------------------------------------- report tables
def table_5_3(runs):
    return runs[runs.scheme == "dev"].pivot_table(index="model", columns="features", values="RMSE").loc[MODELS, list(FEATURE_SETS)]


def table_e_2(runs):
    """Detailed results on B0018, one round of the rotation."""
    d = runs[(runs.scheme == "rotation") & (runs.test == UNSEEN) & (runs.features == SELECTED)]
    return d.groupby("model").agg(RMSE=("RMSE", "mean"), RMSE_sd=("RMSE", "std"), MAE=("MAE", "mean"), R2=("R2", "mean")).loc[MODELS]


def by_cell(runs, scheme, metric="RMSE"):
    """Table 5.4 (scheme "rotation") and Table E.1 (scheme "dev"): error on each held-out cell, four features."""
    d = runs[(runs.scheme == scheme) & (runs.features == SELECTED)].pivot_table(index="model", columns="test", values=metric).loc[MODELS]
    mean, sd = d.mean(axis=1), d.std(axis=1)
    return d.assign(mean=mean, sd=sd)


def by_wear(cells):
    """Rotation, Ridge with four features: error on cycles inside and below the SoH range of the training cycles."""
    rows = {}
    for test in CELLS:
        Xtr, ytr, _, _, Xt, yt = make_fold(cells, [c for c in CELLS if c != test], test, FEATURE_SETS[SELECTED])
        error = Ridge(alpha=1.0).fit(Xtr[:, -1, :], ytr).predict(Xt[:, -1, :]) - yt
        for part, m in (("inside", yt >= ytr.min()), ("below", yt < ytr.min())):
            if m.any():
                rows[test, part] = {"lowest trained SoH": ytr.min(), "lowest test SoH": yt.min(), "cycles": int(m.sum()),
                                    "RMSE": np.sqrt(np.mean(error[m] ** 2)), "mean error": error[m].mean()}
    return pd.DataFrame(rows).T


# ---------------------------------------------------------------- deployed model
def export_model(cells):
    """The Ridge model behind the Ridge rows of Table E.2, as the plain JSON file the service loads."""
    feats = FEATURE_SETS[SELECTED]
    cut = {b: int(len(cells[b]) * (1 - VAL_FRACTION)) for b in DEV}
    seen = pd.concat([cells[b].iloc[:cut[b]] for b in DEV])
    fit = pd.concat([cells[b].iloc[SEQ_LEN - 1:cut[b]] for b in DEV])
    scaler = StandardScaler().fit(seen[feats])
    model = Ridge(alpha=1.0).fit(scaler.transform(fit[feats]), fit.soh)
    test = cells[UNSEEN].iloc[SEQ_LEN - 1:]
    return dict(
        model_name="GreenMileRidgeSoH", version="3.0", features=feats, scaler_mean=scaler.mean_.tolist(),
        scaler_scale=scaler.scale_.tolist(), coef=model.coef_.tolist(), intercept=float(model.intercept_), alpha=1.0,
        cycles_required=1, training_batteries=DEV,
        validation="leave-one-battery-out on B0005/B0006/B0007 (5 seeds for neural models); features use discharging samples only (current below -0.1 A)",
        unseen_test_battery=UNSEEN, test_metrics=scores(test.soh, model.predict(scaler.transform(test[feats]))),
        training_feature_range={f: [float(seen[f].min()), float(seen[f].max())] for f in feats},
        input_check_range={CURRENT: [1.9, 2.1]},
        caution="Trained on NASA 18650 cells at 2 A constant-current discharge. Not validated for other cells or loads.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("task", choices=["tables", "check", "wear", "run", "export"])
    ap.add_argument("--data"), ap.add_argument("--out"), ap.add_argument("--workers", type=int, default=os.cpu_count())
    a = ap.parse_args()
    if a.task != "tables" and not a.data:
        ap.error(f"{a.task} needs --data")
    if a.task in ("run", "export") and not a.out:
        ap.error(f"{a.task} needs --out")
    if a.task == "tables":
        runs = pd.read_csv(RUNS)
        for title, table in (("Table 5.3 (development RMSE)", table_5_3(runs)), ("Table 5.4 (four-battery rotation, RMSE)", by_cell(runs, "rotation")),
                             ("Table 5.4 (four-battery rotation, MAE)", by_cell(runs, "rotation", "MAE")),
                             ("Table E.1 (development RMSE by cell)", by_cell(runs, "dev")), ("Table E.2 (B0018 in detail)", table_e_2(runs))):
            print(f"\n{title}\n{table.round(4).to_string()}")
    elif a.task == "check":
        print("Largest difference from results/runs.csv over 49 Ridge runs:", check_ridge(load_cells(a.data), pd.read_csv(RUNS)))
    elif a.task == "wear":
        print(by_wear(load_cells(a.data)).round(4).to_string())
    elif a.task == "run":
        run_all(a.data, a.workers).to_csv(a.out, index=False)
    else:
        Path(a.out).write_text(json.dumps(export_model(load_cells(a.data)), indent=2))
