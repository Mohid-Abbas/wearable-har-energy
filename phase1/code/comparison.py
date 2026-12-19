"""
comparison.py
-------------
Builds (a) results/comparison_with_paper.csv - our numbers next to the numbers the
base paper reports - and (b) results/report_numbers.json, the single source of
truth from which the report tables are generated (so the report cannot drift from
the code's output).

Numbers REPORTED BY THE PAPER (used only as the comparison column; not re-measured):
  * best trade-off uses 20-25 selected features
  * accuracy at the best trade-off: 73.56 % - 87.44 % (range over the paper's datasets)
  * energy at the best trade-off:   2340.945 - 3759.270 uJ (ESP32 measurements)
"""
import json
import os
import numpy as np
import pandas as pd

from energy_model import parse_feature_name, FREQ_FEATURE_TYPES, FEATURE_ENERGY_UJ

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
PROC = os.path.join(HERE, "..", "data", "processed")
DATASETS = ["mhealth", "wharf"]


def load_picks(ds):
    with open(os.path.join(RES, ds, "picks.json")) as f:
        return json.load(f)


def composition(ds, prot, pick):
    """FFT-channel count, FFT share of the energy and accelerometer share of the
    features at a chosen (method, fraction) point, averaged over the 5 splits."""
    long_df = pd.read_pickle(os.path.join(RES, ds, "sweep_long.pkl"))
    rows = long_df[(long_df.protocol == prot) & (long_df.method == pick["method"]) &
                   (long_df.fraction == pick["fraction"])]
    nfft, share, acc_share = [], [], []
    for sel, e in zip(rows["selected"], rows["energy_uj"]):
        ch = {parse_feature_name(f)[0] for f in sel if parse_feature_name(f)[1] in FREQ_FEATURE_TYPES}
        nfft.append(len(ch))
        share.append(len(ch) * FEATURE_ENERGY_UJ["fft"] / e)
        acc_share.append(np.mean([parse_feature_name(f)[0].startswith("acc") for f in sel]))
    return {"mean_fft_channels": float(np.mean(nfft)), "fft_energy_share": float(np.mean(share)),
            "accelerometer_feature_share": float(np.mean(acc_share))}


def main():
    out, rows = {"datasets": {}}, []
    cols = {}
    for ds in DATASETS:
        if not os.path.exists(os.path.join(RES, ds, "picks.json")):
            continue
        picks = load_picks(ds)
        feat = pd.read_csv(os.path.join(PROC, f"{ds}_features.csv.gz"))
        info = {
            "n_windows": int(len(feat)), "n_features": int(feat.shape[1] - 2),
            "n_classes": int(feat["activity"].nunique()),
            "n_subjects": int(feat["subject"].nunique()),
            "class_counts": feat["activity"].value_counts().to_dict(),
            "subject_counts": feat["subject"].value_counts().to_dict(),
        }
        entry = {"info": info}
        for prot in "AB":
            p = picks[prot]
            saving = 100 * (1 - p["knee"]["energy_mean"] / p["full"]["energy_mean"])
            drop = 100 * (p["full"]["acc_mean"] - p["knee"]["acc_mean"])
            summ = pd.read_csv(os.path.join(RES, ds, f"summary_protocol{prot}.csv"))
            keep = summ[summ.fraction.isin([0.05, 0.1, 0.2, 0.3, 0.5, 1.0])]
            entry[prot] = {**p, "energy_saving_pct": saving, "acc_drop_pts": drop,
                           "table": keep.to_dict(orient="records"),
                           "knee_composition": composition(ds, prot, p["knee"]),
                           "onept_composition": composition(ds, prot, p["onept"])}
            cols[f"{ds.upper()} / {prot}"] = [
                f"{p['acc_min']*100:.2f}% - {p['acc_max']*100:.2f}%",
                f"{p['knee']['acc_mean']*100:.2f}%",
                f"{int(p['knee']['n_features'])} ({p['knee']['fraction']:.0%}) [{p['knee']['method']}]",
                f"{p['knee']['energy_mean']:.1f} uJ",
                f"{p['full']['energy_mean']:.1f} uJ",
                f"{saving:.1f}%",
                f"{drop:.2f} pts",
                f"{int(p['onept']['n_features'])} feats, {p['onept']['acc_mean']*100:.2f}%, "
                f"{p['onept']['energy_mean']:.1f} uJ",
            ]
        sens = pd.read_csv(os.path.join(RES, ds, "sensitivity_assumed_costs.csv"))
        entry["sensitivity"] = sens.to_dict(orient="records")
        out["datasets"][ds] = entry

    metrics = ["Accuracy range over the whole sweep", "Accuracy at best trade-off",
               "Best trade-off: #features (fraction) [method]", "Energy at best trade-off",
               "Energy with all features", "Energy saved vs. all features",
               "Accuracy lost vs. all features (LR-RFE)",
               "1-point rule: #features, accuracy, energy"]
    paper = ["n/a (paper reports only the best trade-off)", "73.56% - 87.44% (range over its datasets)",
             "20-25", "2340.945 - 3759.270 uJ (measured, ESP32)", "n/a", "n/a", "n/a", "n/a"]
    df = pd.DataFrame({"Metric": metrics, "Base paper (reported)": paper, **cols})
    df.to_csv(os.path.join(RES, "comparison_with_paper.csv"), index=False)
    with open(os.path.join(RES, "report_numbers.json"), "w") as f:
        json.dump(out, f, indent=1, default=str)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
