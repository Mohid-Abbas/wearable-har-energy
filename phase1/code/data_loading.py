"""
data_loading.py
---------------
Loads the two public wrist-worn datasets and cuts them into fixed-length windows.

MHEALTH (primary dataset)
  * 10 subjects, 12 activities, sensor units on chest / right wrist / left ankle.
  * We use ONLY the right-wrist (right-lower-arm) unit: 3-axis accelerometer
    (m/s^2) + 3-axis gyroscope (deg/s), 50 Hz. The magnetometer, chest, ankle
    and ECG channels are ignored (the base paper uses wrist accel + gyro).
  * Window = 256 samples (5.12 s at 50 Hz), 50 % overlap. 256 samples is the
    window length for which the base paper's Table-1 energy figures were
    measured, so the energy model stays valid. Windows never cross an
    activity boundary (every window has exactly one label). The unlabeled
    "null" class (0) is dropped.

WHARF (secondary dataset, used for a generalisation check)
  * 17 volunteers, 14 activities of daily living, ONE wrist-worn 3-axis
    accelerometer (no gyroscope), 32 Hz, 6-bit samples mapped [0,63]->[-1.5g,+1.5g].
  * Recordings are short single-activity trials, so we use 128-sample windows
    (4 s at 32 Hz), 50 % overlap, inside each file. Files shorter than one
    window are skipped.
"""
import io
import os
import re
import glob
import zipfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "..", "data", "raw")

MHEALTH_ACTIVITIES = {
    1: "Standing", 2: "Sitting", 3: "Lying", 4: "Walking", 5: "Stairs",
    6: "WaistBends", 7: "ArmsElevation", 8: "Crouching", 9: "Cycling",
    10: "Jogging", 11: "Running", 12: "Jumping",
}
# columns (0-based) of the MHEALTH log files
MH_WRIST_COLS = [14, 15, 16, 17, 18, 19]   # acc xyz, gyro xyz (right lower arm)
MH_LABEL_COL = 23
MH_CHANNELS = ["accx", "accy", "accz", "gyrox", "gyroy", "gyroz"]
WH_CHANNELS = ["accx", "accy", "accz"]


def _windows_from_run(sig, win, step):
    """sig: (T, C) -> (n_windows, win, C)"""
    T = sig.shape[0]
    if T < win:
        return np.empty((0, win, sig.shape[1]))
    starts = np.arange(0, T - win + 1, step)
    idx = starts[:, None] + np.arange(win)[None, :]
    return sig[idx]


def _read_mhealth_logs():
    """Yield (subject_id, ndarray[T,24]) from the zip or extracted .log files."""
    zips = glob.glob(os.path.join(RAW, "**", "MHEALTHDATASET.zip"), recursive=True)
    if zips:
        with zipfile.ZipFile(zips[0]) as z:
            for name in sorted(z.namelist()):
                m = re.search(r"mHealth_subject(\d+)\.log$", name)
                if m:
                    yield int(m.group(1)), np.loadtxt(io.BytesIO(z.read(name)))
        return
    logs = glob.glob(os.path.join(RAW, "**", "mHealth_subject*.log"), recursive=True)
    if not logs:
        raise FileNotFoundError("MHEALTH not found under data/raw - run download_data.py")
    for p in sorted(logs):
        yield int(re.search(r"subject(\d+)", p).group(1)), np.loadtxt(p)


def load_mhealth(win=256, step=128):
    Xs, ys, gs = [], [], []
    n_raw = 0
    for subj, arr in _read_mhealth_logs():
        n_raw += len(arr)
        sig = arr[:, MH_WRIST_COLS]
        lab = arr[:, MH_LABEL_COL].astype(int)
        # maximal runs of constant label
        change = np.flatnonzero(np.diff(lab)) + 1
        bounds = np.concatenate([[0], change, [len(lab)]])
        for a, b in zip(bounds[:-1], bounds[1:]):
            if lab[a] == 0:
                continue
            w = _windows_from_run(sig[a:b], win, step)
            if len(w):
                Xs.append(w)
                ys += [MHEALTH_ACTIVITIES[lab[a]]] * len(w)
                gs += [f"S{subj:02d}"] * len(w)
    X = np.concatenate(Xs)
    info = {"name": "MHEALTH", "fs": 50, "win": win, "step": step,
            "channels": MH_CHANNELS, "raw_samples": n_raw}
    return X, np.array(ys), np.array(gs), info


def load_wharf(win=128, step=64):
    root = os.path.join(RAW, "WHARF", "Data")
    if not os.path.isdir(root):
        raise FileNotFoundError("WHARF not found under data/raw - run download_data.py")
    Xs, ys, gs = [], [], []
    n_files = n_skipped = n_raw = 0
    for act in sorted(os.listdir(root)):
        adir = os.path.join(root, act)
        if not os.path.isdir(adir):
            continue
        for fn in sorted(os.listdir(adir)):
            m = re.search(r"-([mf]\d+)\.txt$", fn)
            if not m:
                continue
            n_files += 1
            v = np.loadtxt(os.path.join(adir, fn))
            n_raw += len(v)
            g = -1.5 + 3.0 * v / 63.0          # coded [0,63] -> g
            w = _windows_from_run(g, win, step)
            if not len(w):
                n_skipped += 1
                continue
            Xs.append(w)
            ys += [act] * len(w)
            gs += [m.group(1)] * len(w)
    X = np.concatenate(Xs)
    info = {"name": "WHARF", "fs": 32, "win": win, "step": step,
            "channels": WH_CHANNELS, "raw_samples": n_raw,
            "files": n_files, "files_skipped_too_short": n_skipped}
    return X, np.array(ys), np.array(gs), info


LOADERS = {"mhealth": load_mhealth, "wharf": load_wharf}

if __name__ == "__main__":
    for k, fn in LOADERS.items():
        X, y, g, info = fn()
        print(k, X.shape, len(set(y)), "classes", len(set(g)), "subjects", info)
