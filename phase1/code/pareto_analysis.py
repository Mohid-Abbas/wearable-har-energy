"""
pareto_analysis.py
------------------
Turns the raw sweep (results/<dataset>/sweep_long.pkl) into the paper-style
analysis, for every dataset and both evaluation protocols (A = paper-style random
split, B = subject-independent):

  * aggregated table (mean/std over the 5 splits of accuracy, macro-F1, MCR, energy)
  * Fig. 2  accuracy vs. fraction of features
  * Fig. 3  MCR vs. energy Pareto plot with the NON-DOMINATED FRONT and the chosen
            best trade-off point
  * Fig. 4  word cloud of the feature TYPES selected at the best trade-off
            (counted over all 5 splits, not just one)
  * Fig. 5  confusion matrix of the best trade-off configuration
  * sensitivity of the conclusion to the four ASSUMED energy costs

Trade-off rules (our operationalisation; the paper gives no formula):
  knee rule  : among the Pareto-front points, min-max normalise MCR and energy and
               take the point closest to the ideal (0, 0).   <- headline rule
  1-point rule: the cheapest point whose accuracy is within 1 percentage point of the
               best accuracy observed in that sweep.          <- reported alongside
"""
import os
import sys
import json
from collections import Counter
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix
from sklearn.preprocessing import StandardScaler
try:
    from wordcloud import WordCloud
except ImportError:
    WordCloud = None

from energy_model import energy_of_feature_subset, feature_type_of, ASSUMED_FEATURES
import feature_selection as fs

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
FIG = os.path.join(HERE, "..", "figures")
os.makedirs(FIG, exist_ok=True)

COL = {"SFM-RidgeCV": "tab:blue", "LR-RFE": "tab:green"}
PNAME = {"A": "Protocol A: random 70/30 split (paper-style)",
         "B": "Protocol B: subject-independent (GroupKFold)"}
TITLE = {"mhealth": "MHEALTH (right wrist)", "wharf": "WHARF (wrist, accelerometer only)"}


def aggregate(long_df):
    g = long_df.groupby(["protocol", "method", "fraction", "n_features"], sort=True)
    agg = g.agg(acc_mean=("acc", "mean"), acc_std=("acc", "std"),
                mcr_mean=("mcr", "mean"), f1_mean=("macro_f1", "mean"),
                f1_std=("macro_f1", "std"),
                energy_mean=("energy_uj", "mean"), energy_std=("energy_uj", "std")).reset_index()
    return agg.fillna(0.0)


def pareto_front(df):
    """Non-dominated points when minimising MCR and energy."""
    d = df.sort_values(["energy_mean", "mcr_mean"]).reset_index()
    keep, best = [], np.inf
    for _, r in d.iterrows():
        if r["mcr_mean"] < best - 1e-12:
            keep.append(r["index"])
            best = r["mcr_mean"]
    return df.loc[keep]


def knee_point(front):
    if len(front) == 1:
        return front.iloc[0]
    m = (front["mcr_mean"] - front["mcr_mean"].min()) / (np.ptp(front["mcr_mean"]) + 1e-12)
    e = (front["energy_mean"] - front["energy_mean"].min()) / (np.ptp(front["energy_mean"]) + 1e-12)
    return front.iloc[int(np.argmin(np.hypot(m, e)))]


def one_point_rule(df):
    ok = df[df["acc_mean"] >= df["acc_mean"].max() - 0.01]
    return ok.sort_values("energy_mean").iloc[0]


def fig_accuracy(agg, dataset):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, prot in zip(axes, "AB"):
        for m, c in COL.items():
            s = agg[(agg.protocol == prot) & (agg.method == m)].sort_values("fraction")
            ax.errorbar(s["fraction"], s["acc_mean"], yerr=s["acc_std"], marker="o",
                        capsize=3, color=c, label=m)
        ax.set_title(PNAME[prot], fontsize=9.5)
        ax.set_xlabel("Fraction of features kept")
        ax.grid(alpha=.3)
    axes[0].set_ylabel("Accuracy (mean ± std over 5 splits)")
    axes[0].legend()
    fig.suptitle(f"Accuracy vs. number of selected features - {TITLE[dataset]}", fontsize=11)
    fig.tight_layout()
    p = os.path.join(FIG, f"{dataset}_fig2_accuracy_vs_fraction.png")
    fig.savefig(p, dpi=150)
    plt.close(fig)


def fig_pareto(agg, dataset, picks):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, prot in zip(axes, "AB"):
        sub = agg[agg.protocol == prot]
        for m, c in COL.items():
            s = sub[sub.method == m]
            ax.scatter(s["mcr_mean"] * 100, s["energy_mean"], s=38, color=c, label=m, alpha=.85)
        fr = pareto_front(sub).sort_values("energy_mean")
        ax.step(fr["mcr_mean"] * 100, fr["energy_mean"], where="post", color="k", lw=1,
                ls="--", label="Pareto front")
        k = picks[prot]["knee"]
        ax.scatter([k["mcr_mean"] * 100], [k["energy_mean"]], marker="*", s=230, color="red",
                   zorder=5, label=f"Best trade-off ({int(k['n_features'])} feats)")
        ax.set_yscale("log")
        ax.set_xlabel("Misclassification rate [%]")
        ax.set_title(PNAME[prot], fontsize=9.5)
        ax.grid(alpha=.3, which="both")
        ax.legend(fontsize=8)
    axes[0].set_ylabel("Estimated energy per window [µJ] (log scale)")
    fig.suptitle(f"Pareto plot: MCR vs. estimated energy - {TITLE[dataset]}", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, f"{dataset}_fig3_pareto_plot.png"), dpi=150)
    plt.close(fig)


def fig_wordcloud(long_df, dataset, picks):
    if WordCloud is None:
        print("  [skip] word cloud: wordcloud not installed")
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, prot in zip(axes, "AB"):
        k = picks[prot]["knee"]
        rows = long_df[(long_df.protocol == prot) & (long_df.method == k["method"]) &
                       (long_df.fraction == k["fraction"])]
        cnt = Counter(feature_type_of(f) for sel in rows["selected"] for f in sel)
        wc = WordCloud(width=700, height=420, background_color="white",
                       colormap="viridis").generate_from_frequencies(cnt)
        ax.imshow(wc, interpolation="bilinear")
        ax.axis("off")
        ax.set_title(f"{prot}: {k['method']}, {int(k['n_features'])} features", fontsize=9.5)
    fig.suptitle(f"Feature types selected at the best trade-off - {TITLE[dataset]}", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, f"{dataset}_fig4_wordcloud_best_tradeoff.png"), dpi=150)
    plt.close(fig)


def fig_confusion(long_df, dataset, picks, X, y, groups, classes):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6))
    names = list(X.columns)
    for ax, prot in zip(axes, "AB"):
        k = picks[prot]["knee"]
        cm = np.zeros((len(classes), len(classes)))
        for split_id, tr, te in fs.make_splits(prot, y, groups):
            row = long_df[(long_df.protocol == prot) & (long_df.split == split_id) &
                          (long_df.method == k["method"]) & (long_df.fraction == k["fraction"])].iloc[0]
            idx = [names.index(f) for f in row["selected"]]
            sc = StandardScaler().fit(X.values[tr])
            clf = RandomForestClassifier(n_estimators=fs.N_TREES, random_state=split_id, n_jobs=1)
            clf.fit(sc.transform(X.values[tr])[:, idx], y[tr])
            pred = clf.predict(sc.transform(X.values[te])[:, idx])
            cm += confusion_matrix(y[te], pred, labels=range(len(classes)))
        cmn = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(len(classes)))
        ax.set_yticks(range(len(classes)))
        ax.set_xticklabels(classes, rotation=60, ha="right", fontsize=7)
        ax.set_yticklabels(classes, fontsize=7)
        for i in range(len(classes)):
            for j in range(len(classes)):
                if cmn[i, j] >= 0.05:
                    ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center", fontsize=6,
                            color="white" if cmn[i, j] > .6 else "black")
        ax.set_title(f"{prot}: {k['method']}, {int(k['n_features'])} features", fontsize=9.5)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
    fig.suptitle(f"Row-normalised confusion matrix at the best trade-off (pooled over 5 splits) - "
                 f"{TITLE[dataset]}", fontsize=10.5)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, f"{dataset}_fig5_confusion_matrix.png"), dpi=150)
    plt.close(fig)


def sensitivity(long_df, prot):
    """Re-score every subset with alternative costs for the 4 ASSUMED features."""
    scen = {"low (assumed = 0.15 uJ)": {f: 0.15 for f in ASSUMED_FEATURES},
            "base (as in energy_model.py)": None,
            "high (assumed = 409.81 uJ)": {f: 409.81 for f in ASSUMED_FEATURES}}
    out = []
    sub = long_df[long_df.protocol == prot].copy()
    for name, ov in scen.items():
        d = sub.copy()
        d["energy_uj"] = [energy_of_feature_subset(s, ov) for s in d["selected"]]
        a = aggregate(d)
        a = a[a.protocol == prot]
        k = knee_point(pareto_front(a))
        out.append({"protocol": prot, "scenario": name, "method": k["method"],
                    "n_features": int(k["n_features"]), "acc_pct": k["acc_mean"] * 100,
                    "energy_uj": k["energy_mean"]})
    return out


def run_dataset(dataset):
    long_df = pd.read_pickle(os.path.join(RES, dataset, "sweep_long.pkl"))
    agg = aggregate(long_df)
    X, y, groups, _ = fs.load_features(dataset)
    classes = sorted(pd.read_csv(os.path.join(fs.PROC, f"{dataset}_features.csv.gz"),
                                 usecols=["activity"])["activity"].unique())
    picks, lines, stable_all = {}, [], {}
    for prot in "AB":
        sub = agg[agg.protocol == prot]
        picks[prot] = {"knee": knee_point(pareto_front(sub)), "onept": one_point_rule(sub),
                       "full": sub[(sub.method == "LR-RFE") & (sub.fraction == 1.0)].iloc[0],
                       "best": sub.loc[sub["acc_mean"].idxmax()]}
        sub.drop(columns="protocol").to_csv(os.path.join(RES, dataset, f"summary_protocol{prot}.csv"),
                                            index=False)
        pareto_front(sub).drop(columns="protocol").to_csv(
            os.path.join(RES, dataset, f"pareto_front_protocol{prot}.csv"), index=False)
        for key, label in [("knee", "BEST TRADE-OFF (knee rule)"), ("onept", "1-point rule"),
                           ("full", "all features"), ("best", "highest accuracy in sweep")]:
            r = picks[prot][key]
            lines.append(f"[Protocol {prot}] {label}: {r['method']}, {int(r['n_features'])} features "
                         f"({r['fraction']:.0%}), accuracy {r['acc_mean']*100:.2f}% (±{r['acc_std']*100:.2f}), "
                         f"macro-F1 {r['f1_mean']*100:.2f}%, energy {r['energy_mean']:.1f} µJ")
        # selected features at the knee: those chosen in >=3 of 5 splits
        k = picks[prot]["knee"]
        rows = long_df[(long_df.protocol == prot) & (long_df.method == k["method"]) &
                       (long_df.fraction == k["fraction"])]
        cnt = Counter(f for sel in rows["selected"] for f in sel)
        stable = sorted([f for f, c in cnt.items() if c >= 3])
        stable_all[prot] = stable
        lines.append(f"   features chosen in >=3 of 5 splits ({len(stable)}): {', '.join(stable)}")
    with open(os.path.join(RES, dataset, "best_tradeoff.txt"), "w") as f:
        f.write(f"Dataset: {TITLE[dataset]}\n" + "\n".join(lines) + "\n")
    def _clean(r):
        return {k: (v.item() if hasattr(v, "item") else v) for k, v in r.items()}
    dump = {prot: {k: _clean(v) for k, v in picks[prot].items()} for prot in "AB"}
    for prot in "AB":
        dump[prot]["stable_features_knee"] = stable_all[prot]
        sub = agg[agg.protocol == prot]
        dump[prot]["acc_min"] = float(sub["acc_mean"].min())
        dump[prot]["acc_max"] = float(sub["acc_mean"].max())
    with open(os.path.join(RES, dataset, "picks.json"), "w") as f:
        json.dump(dump, f, indent=1)
    sens = pd.DataFrame(sum([sensitivity(long_df, p) for p in "AB"], []))
    sens.to_csv(os.path.join(RES, dataset, "sensitivity_assumed_costs.csv"), index=False)
    fig_accuracy(agg, dataset)
    fig_pareto(agg, dataset, picks)
    fig_wordcloud(long_df, dataset, picks)
    fig_confusion(long_df, dataset, picks, X, y, groups, classes)
    print("\n".join(lines))
    print(sens.to_string(index=False))
    return agg, picks


def main():
    allrows = []
    for ds in (sys.argv[1:] or ["mhealth", "wharf"]):
        if not os.path.exists(os.path.join(RES, ds, "sweep_long.pkl")):
            continue
        print(f"\n===== {ds} =====")
        agg, picks = run_dataset(ds)
        a = agg.copy()
        a.insert(0, "dataset", ds)
        allrows.append(a)
    if allrows:
        pd.concat(allrows).to_csv(os.path.join(RES, "summary_table.csv"), index=False)


if __name__ == "__main__":
    main()
