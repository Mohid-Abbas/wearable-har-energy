# Energy budgets for wrist-worn activity recognition

How many motion features does a wearable need to recognize an activity? Mohid Abbas and Arsal Butt studied this question using MHEALTH and WHARF. Energy here means **estimated feature extraction cost per window**. Battery life and whole-device power were outside the experiment.

## A result to explore

In the MHEALTH subject-held-out evaluation, LR-RFE selected 12 features with a mean accuracy of 83.58% at 5,076 µJ per window. Using all 122 features gave 80.97% at 19,591 µJ. The [summary table](phase1/results/summary_table.csv) contains the other feature counts and evaluation settings.

## Reproduce the first study

Use Python 3.11 or newer in a virtual environment. From the repository root run

```sh
python -m pip install -r phase1/requirements.txt
cd phase1/code
python run_all.py
```

The runner downloads missing recordings, extracts features, trains random forests and writes tables and plots. It compares recursive elimination and ridge-based selection under random splits and subject-held-out folds. The second protocol keeps each person entirely inside one fold.

- [MHEALTH](https://archive.ics.uci.edu/dataset/319/mhealth+dataset) supplies wrist accelerometer and gyroscope data.
- [WHARF](https://github.com/centaurresearchgroup/WHARF) supplies wrist accelerometer data. Consult the authors' terms before redistributing it.
- [Peretti, Contoli and Lattanzi](https://doi.org/10.1007/978-3-031-80856-2_3) provide the reference methodology and feature costs. The study uses alternative datasets.

## Explore a fixed budget

The [second study](phase2/main.tex) sets the energy budget before feature selection and charges for a shared FFT once per sensor axis. From the repository root run

```sh
cd phase2
python make_figures.py
latexmk -pdf main.tex
```

The included fold summaries support figure regeneration. The second study's training pipeline is absent from this source bundle. The paper can also be compiled directly with its existing vector figures and a TeX installation.
