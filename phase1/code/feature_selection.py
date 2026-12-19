"""
feature_selection.py
--------------------
Reproduces the base paper's feature-selection experiment (Sections 3.3 / 4.2):

  * LR-RFE      : Recursive Feature Elimination with Logistic Regression
  * SFM-RidgeCV : feature ranking by a RidgeCV-type linear model (|coef|), keeping
                  the top-k features (SelectFromModel with max_features=k)
  * Classifier  : Random Forest (100 trees)
  * Sweep       : number of kept features = fraction x total, for 13 fractions
                  (the x-axis of the paper's Fig. 2)

Two evaluation protocols are run on every dataset:

  A  "paper-style"      : 5 repetitions of a stratified random 70/30 window split
                          (seeds 0-4) - what the base paper describes.
  B  "subject-independent": 5-fold GroupKFold, grouped by subject, so no subject
                          appears in both training and test data.
                          (Protocol A lets windows of the same person - and
                          overlapping neighbouring windows - land in both sets, which
                          is optimistic; B shows the realistic figure.)

For EVERY split we scale on the training data only, select features on the
training data only, train the Random Forest on the selected features, and record
accuracy, macro-F1, the selected feature names and their estimated energy.
Energy is computed per split and then averaged (NOT from a single split).

LR-RFE implementation: one elimination path per split (5 features removed per
step, lowest sum_k|coef_k| first). The subsets for the different fractions are
snapshots along that single path, so they are nested - equivalent to running RFE
(step=5) once and stopping at each target size.
"""
import os
import sys
import time
import warnings
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression, RidgeClassifierCV
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split, GroupKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder

from energy_model import energy_of_feature_subset

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
PROC = os.path.join(HERE, "..", "data", "processed")
RES = os.path.join(HERE, "..", "results")

N_SPLITS = 5
FRACTIONS = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
RFE_STEP = 5
N_TREES = 100


def load_features(dataset):
    df = pd.read_csv(os.path.join(PROC, f"{dataset}_features.csv.gz"))
    y = LabelEncoder().fit_transform(df["activity"].values)
    groups = df["subject"].values
    X = df.drop(columns=["activity", "subject"])
    return X, y, groups, list(df["activity"].unique())


def rfe_path(Xs, y, targets, step=RFE_STEP):
    """Return {n_features: [column indices]} along one RFE elimination path."""
    active = list(range(Xs.shape[1]))
    out = {}
    for t in sorted(targets, reverse=True):
        while len(active) > t:
            k = min(step, len(active) - t)
            lr = LogisticRegression(max_iter=300).fit(Xs[:, active], y)
            imp = np.abs(lr.coef_).sum(axis=0)
            drop = set(np.argsort(imp)[:k].tolist())
            active = [a for i, a in enumerate(active) if i not in drop]
        out[t] = list(active)
    return out


def ridge_ranking(Xs, y):
    est = RidgeClassifierCV(alphas=np.logspace(-3, 3, 10)).fit(Xs, y)
    imp = np.abs(est.coef_).max(axis=0)
    return np.argsort(imp)[::-1]


def make_splits(protocol, y, groups):
    idx = np.arange(len(y))
    if protocol == "A":
        for seed in range(N_SPLITS):
            tr, te = train_test_split(idx, test_size=0.3, random_state=seed, stratify=y)
            yield seed, tr, te
    elif protocol == "B":
        for k, (tr, te) in enumerate(GroupKFold(n_splits=N_SPLITS).split(idx, y, groups)):
            yield k, tr, te
    else:
        raise ValueError(protocol)


def run_protocol(dataset, protocol, X, y, groups):
    names = list(X.columns)
    p = len(names)
    n_list = sorted({max(1, round(f * p)) for f in FRACTIONS})
    rows = []
    for split_id, tr, te in make_splits(protocol, y, groups):
        t0 = time.time()
        sc = StandardScaler().fit(X.values[tr])
        Xtr, Xte = sc.transform(X.values[tr]), sc.transform(X.values[te])
        ytr, yte = y[tr], y[te]

        rank = ridge_ranking(Xtr, ytr)
        subsets = {
            "SFM-RidgeCV": {n: rank[:n].tolist() for n in n_list},
            "LR-RFE": rfe_path(Xtr, ytr, n_list),
        }
        for method, per_n in subsets.items():
            for frac in FRACTIONS:
                n = max(1, round(frac * p))
                idx = sorted(per_n[n])   # fixed column order: identical subsets give identical forests
                clf = RandomForestClassifier(n_estimators=N_TREES, random_state=split_id, n_jobs=1)
                clf.fit(Xtr[:, idx], ytr)
                pred = clf.predict(Xte[:, idx])
                acc = accuracy_score(yte, pred)
                sel = [names[i] for i in idx]
                rows.append({
                    "dataset": dataset, "protocol": protocol, "split": split_id,
                    "method": method, "fraction": frac, "n_features": n,
                    "acc": acc, "mcr": 1 - acc,
                    "macro_f1": f1_score(yte, pred, average="macro"),
                    "energy_uj": energy_of_feature_subset(sel),
                    "selected": sel,
                })
        print(f"[{dataset} {protocol}] split {split_id} done in {time.time() - t0:.0f}s "
              f"(train={len(tr)}, test={len(te)})", flush=True)
    return rows


def main(dataset):
    X, y, groups, _ = load_features(dataset)
    print(f"[{dataset}] {X.shape[0]} windows, {X.shape[1]} features, "
          f"{len(set(y))} classes, {len(set(groups))} subjects", flush=True)
    rows = []
    for protocol in ("A", "B"):
        rows += run_protocol(dataset, protocol, X, y, groups)
    df = pd.DataFrame(rows)
    os.makedirs(os.path.join(RES, dataset), exist_ok=True)
    df.to_pickle(os.path.join(RES, dataset, "sweep_long.pkl"))
    df.drop(columns=["selected"]).to_csv(os.path.join(RES, dataset, "sweep_per_split.csv"), index=False)
    print(f"[{dataset}] saved sweep results", flush=True)


if __name__ == "__main__":
    for ds in (sys.argv[1:] or ["mhealth", "wharf"]):
        main(ds)
