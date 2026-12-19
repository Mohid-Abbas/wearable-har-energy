"""
energy_model.py
---------------
Per-feature energy-cost model taken from Table 1 of the base paper (Peretti et
al., 2024), which the authors MEASURED on an ESP32 + MPU6050 board. No such
board was available to us, so absolute energy is an ESTIMATE obtained by applying
the paper's own per-feature costs (microjoules, for a 256-sample window) to the
feature subsets chosen by OUR feature-selection runs. It is not a hardware
measurement.

Cost rules
  * Cost of a subset = sum over its (channel, feature-type) instances of the
    per-feature cost ...
  * ... plus the FFT cost (1399.61 uJ), charged ONCE per channel that has at
    least one frequency-domain feature selected (the FFT is computed once per
    channel and the spectral features are derived from it).

ASSUMED costs (NOT in the paper's Table 1)
  Our feature set contains four spectrum-reduction features that the paper's
  Table 1 does not list: fftmean, fftstd, fftnpeaks, fftenergy. Their costs below
  are our ASSUMPTIONS (the cost of the closest Table-1 operation: mean, std,
  npeaks, energy). `ASSUMED_FEATURES` marks them, and `energy_of_feature_subset`
  accepts `overrides` so that pareto_analysis.py can report how sensitive the
  conclusions are to these assumptions.

Window length: Table 1 was measured for 256-sample windows. MHEALTH uses 256
samples (exact match). WHARF uses 128-sample windows, so its energy values are
the same per-feature costs applied unchanged (an upper-bound style estimate).
"""

# Values in microjoules (uJ), copied from Table 1 of the base paper.
FEATURE_ENERGY_UJ = {
    "mean": 0.21, "min": 0.19, "max": 0.19, "median": 152.66, "std": 409.81,
    "npeaks": 0.15, "p2p": 0.17, "iqr": 119.32, "autocorr": 0.17, "energy": 0.15,
    "arcoeff": 0.15, "rms": 385.47, "sma": 0.15,
    "fft": 1399.61,                       # shared, per channel
    "spectralmean": 0.15, "skewness": 189.11, "kurtosis": 186.98,
    "growthfactor": 10.32,
    # ---- ASSUMED (not in Table 1) -----------------------------------------
    "fftmean": 0.21, "fftstd": 409.81, "fftnpeaks": 0.15, "fftenergy": 0.15,
}
ASSUMED_FEATURES = {"fftmean", "fftstd", "fftnpeaks", "fftenergy"}

FREQ_FEATURE_TYPES = {
    "fftmean", "fftstd", "fftnpeaks", "fftenergy",
    "spectralmean", "skewness", "kurtosis", "growthfactor",
}


def parse_feature_name(name):
    """'gyroY_fftnpeaks' -> ('gyroY', 'fftnpeaks');  'acc_sma' -> ('acc','sma')"""
    channel, _, ftype = name.partition("_")
    return channel, ftype


def feature_type_of(name):
    return parse_feature_name(name)[1]


def energy_of_feature_subset(feature_names, overrides=None):
    """Total estimated energy (uJ) for computing `feature_names` on one window."""
    costs = dict(FEATURE_ENERGY_UJ)
    if overrides:
        costs.update(overrides)
    total, fft_channels = 0.0, set()
    for name in feature_names:
        ch, ft = parse_feature_name(name)
        if ft in FREQ_FEATURE_TYPES:
            fft_channels.add(ch)
        total += costs[ft]
    return total + costs["fft"] * len(fft_channels)


if __name__ == "__main__":
    print("all-feature energy (122 feats, 6 ch):")
    names = [f"{c}_{t}" for c in ["accx", "accy", "accz", "gyrox", "gyroy", "gyroz"]
             for t in FEATURE_ENERGY_UJ if t not in ("fft", "sma")] + ["acc_sma", "gyro_sma"]
    print(len(names), energy_of_feature_subset(names))
