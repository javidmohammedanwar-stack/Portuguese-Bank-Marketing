"""Independent educational benchmark on chronological UCI bank contact records."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, brier_score_loss, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
SHA256 = "74adfc578bf77a7ff4bb1ba4a9f8709d9e3c6907342959c2c8416847e0afb4d8"
RAW_COLUMNS = (
    "age", "job", "marital", "education", "default", "housing", "loan",
    "contact", "month", "day_of_week", "duration", "campaign", "pdays",
    "previous", "poutcome", "emp.var.rate", "cons.price.idx",
    "cons.conf.idx", "euribor3m", "nr.employed", "y",
)
# Intentionally conservative: no last-call duration, current-campaign count,
# contact/calendar, macroeconomic fields or demographic variables.
CATEGORICAL = ["default", "housing", "loan", "poutcome"]
NUMERIC = ["previous", "recency_days", "recency_known"]
SEED = 42

def load_official(path: Path) -> tuple[pd.DataFrame, str]:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != SHA256:
        raise ValueError("Dataset SHA-256 mismatch: use the official UCI archive.")
    df = pd.read_csv(path, sep=";")
    if tuple(df.columns) != RAW_COLUMNS or df.shape != (41188, 21):
        raise ValueError("Unexpected dataset schema or shape.")
    if set(df.y) != {"yes", "no"} or df.isna().any().any():
        raise ValueError("Unexpected labels or missing cells.")
    return df, digest

def features(df: pd.DataFrame) -> pd.DataFrame:
    """Use only the allowlisted attributes; keep unknown categorical values."""
    out = df[CATEGORICAL + ["previous"]].copy()
    if not pd.api.types.is_numeric_dtype(df["pdays"]) or (df["pdays"] < 0).any():
        raise ValueError("Unexpected recency encoding.")
    out["recency_known"] = df["pdays"].ne(999).astype(int)
    out["recency_days"] = df["pdays"].where(out["recency_known"].astype(bool))
    return out[CATEGORICAL + NUMERIC]

def chronological_slices(n: int) -> tuple[slice, slice, slice]:
    if n < 10:
        raise ValueError("At least ten rows required.")
    a, b = int(n * .6), int(n * .8)
    return slice(0, a), slice(a, b), slice(b, n)

def make_models() -> dict:
    def preprocessor():
        return ColumnTransformer([
            ("category", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
            ("numeric", Pipeline([("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
                                  ("scale", StandardScaler())]), NUMERIC),
        ], remainder="drop")
    return {
        "prior_baseline": Pipeline([("preprocess", preprocessor()),
                                   ("model", DummyClassifier(strategy="prior"))]),
        "logistic_regression": Pipeline([("preprocess", preprocessor()),
                                         ("model", LogisticRegression(max_iter=1000, random_state=SEED))]),
        "hist_gradient_boosting": Pipeline([("preprocess", preprocessor()),
                                            ("model", HistGradientBoostingClassifier(
                                                max_iter=120, max_leaf_nodes=15,
                                                learning_rate=.08, l2_regularization=1,
                                                early_stopping=False, random_state=SEED))]),
    }

def ranking_metrics(y, p) -> dict:
    return {"average_precision": float(average_precision_score(y, p)),
            "roc_auc": float(roc_auc_score(y, p)),
            "brier": float(brier_score_loss(y, p))}

def choose_threshold(y, p) -> float:
    grid = np.linspace(.01, .99, 99)
    values = [f1_score(y, p >= th, zero_division=0) for th in grid]
    # Pick the highest threshold among ties, to reduce the call count.
    best = max(values)
    return float(grid[np.flatnonzero(np.isclose(values, best))[-1]])

def operating_metrics(y, p, th) -> dict:
    pred = p >= th
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"threshold": th, "selected": int(pred.sum()), "precision": float(precision_score(y,pred,zero_division=0)),
            "recall": float(recall_score(y,pred,zero_division=0)),
            "f1": float(f1_score(y,pred,zero_division=0)),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}

def budget_metrics(y, p, fraction=.10) -> dict:
    # retrospective ranking over the entire held-out block; not a live policy.
    n = max(1, int(np.ceil(len(y)*fraction)))
    ranked = np.argsort(-np.asarray(p), kind="stable")[:n]
    hits = int(np.asarray(y)[ranked].sum())
    prevalence = float(np.mean(y))
    return {"selected": n, "subscriptions": hits, "precision": hits/n,
            "recall": hits/int(np.sum(y)), "lift": (hits/n)/prevalence,
            "boundary_score": float(p[ranked[-1]]),
            "tied_at_boundary": int(np.sum(p == p[ranked[-1]]))}

def run(df: pd.DataFrame, digest: str) -> dict:
    x, y = features(df), df.y.eq("yes").to_numpy(dtype=int)
    train, val, test = chronological_slices(len(df))
    blocks = {"train":train, "validation":val, "test":test}
    split_stats = {name: {"start":s.start, "stop_exclusive":s.stop,
                          "rows":len(y[s]), "positive":int(y[s].sum()),
                          "prevalence":float(y[s].mean())} for name,s in blocks.items()}
    with threadpool_limits(limits=1):
        models = make_models()
        validation = {}
        for name, model in models.items():
            model.fit(x.iloc[train],y[train])
            p = model.predict_proba(x.iloc[val])[:,1]
            validation[name] = ranking_metrics(y[val], p)
        selected = max((k for k in models if k != "prior_baseline"),
                       key=lambda k: validation[k]["average_precision"])
        model = models[selected]
        threshold = choose_threshold(y[val],model.predict_proba(x.iloc[val])[:,1])
        # Model and threshold frozen before touching test outcomes.
        ptest = model.predict_proba(x.iloc[test])[:,1]
        pbase = models["prior_baseline"].predict_proba(x.iloc[test])[:,1]
    # Repeated complete input rows are reported, not deleted: individual clients are unknown.
    keys = pd.util.hash_pandas_object(df.drop(columns=["y","duration"]), index=False)
    overlap = int(keys.iloc[test].isin(keys.iloc[:test.start]).sum())
    return {"dataset_sha256":digest, "seed":SEED,
            "versions":{"python":platform.python_version(),"pandas":pd.__version__,
                        "numpy":np.__version__,"scikit_learn":sklearn.__version__},
            "rows":len(df), "inputs":20, "model_features":CATEGORICAL+NUMERIC,
            "positive_total":int(y.sum()), "exact_duplicate_rows":int(df.duplicated().sum()),
            "test_rows_matching_earlier_non_duration_inputs":overlap,
            "unknown_categories":{c:int(df[c].eq("unknown").sum()) for c in df.select_dtypes("object") if df[c].eq("unknown").any()},
            "splits":split_stats, "validation":validation, "selected":selected,
            "test":{"selected_model":ranking_metrics(y[test],ptest),
                    "prior_baseline":ranking_metrics(y[test],pbase),
                    "frozen_threshold":operating_metrics(y[test],ptest,threshold),
                    "retrospective_top_10_pct":budget_metrics(y[test],ptest)}}

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data",type=Path,default=ROOT/"data"/"bank-additional-full.csv")
    ap.add_argument("--output",type=Path,default=ROOT/"results"/"metrics.json")
    args = ap.parse_args()
    df,digest=load_official(args.data)
    result=run(df,digest)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    print(json.dumps(result,indent=2,sort_keys=True))

if __name__ == "__main__":
    main()
