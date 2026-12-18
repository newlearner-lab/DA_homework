"""Tourism2 reconstruction. Only training data are opened in this stage."""

import os, hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

ROOT = Path(__file__).resolve().parent

for key in [
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMBA_NUM_THREADS",
]:
    os.environ[key] = "1"
import numpy as np
import pandas as pd
from statsforecast.models import AutoARIMA, AutoETS
import warnings

DATA = ROOT.parent / "data"


def cache_key():
    digest = hashlib.sha256()
    for path in [
        Path(__file__),
        ROOT.parent / "requirements.txt",
        DATA / "monthly_in.csv",
        DATA / "quarterly_in.csv",
    ]:
        digest.update(path.read_bytes())
    return digest.hexdigest()[:20]


CACHE = ROOT / "runs" / cache_key()
CACHE.mkdir(exist_ok=True, parents=True)
TASKS = [("monthly", 12), ("quarterly", 4)]


def series(name):
    raw = pd.read_csv(DATA / f"{name}_in.csv")
    return [
        (col, raw[col].iloc[3 : 3 + int(raw[col].iloc[0])].to_numpy(float))
        for col in raw
    ]


def predict(y, m, h, tag):
    algos = [
        AutoETS(season_length=m, model="AAA", damped=True),
        AutoARIMA(season_length=m, approximation=True, nmodels=35),
        AutoETS(season_length=m),
    ]
    preds = [np.resize(y[-m:], h)]
    issues = []
    for model in algos:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                est = model.forecast(y=y.copy(), h=h)["mean"]
            if not np.isfinite(est).all():
                raise ValueError("nonfinite forecast")
            preds.append(np.maximum(0, est))
        except Exception as err:
            issues.append(f"{tag} {model} {err}")
            preds.append(preds[0])
    return np.stack(preds), issues


def fit(task):
    col, y, m = task
    dest = CACHE / f"{col}.npz"
    if dest.exists():
        return
    assert np.isfinite(y).all()
    validation, issues = predict(y[:-m], m, m, "validation")
    lengths = np.rint(np.linspace(len(y), 3 * m, 4)).astype(int)
    forecasts = []
    for length in lengths:
        result, errors = predict(y[-length:], m, 2 * m, str(length))
        issues.extend(errors)
        forecasts.extend(result if not forecasts else result[1:])
    tmp = dest.with_suffix(f".{os.getpid()}.tmp.npz")
    np.savez(
        tmp,
        validation=validation,
        forecasts=forecasts,
        lengths=lengths,
        issues=np.array(issues, dtype=str),
    )
    tmp.replace(dest)


if __name__ == "__main__":
    tasks = [
        (col, y, m)
        for name, m in TASKS
        for col, y in series(name)
        if not (CACHE / f"{col}.npz").exists()
    ]
    with ProcessPoolExecutor(
        max_workers=int(os.environ.get("TOURISM_WORKERS", "4"))
    ) as pool:
        for i, _ in enumerate(pool.map(fit, tasks), 1):
            if i % 50 == 0:
                print(i, flush=True)
