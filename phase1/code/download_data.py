"""
download_data.py
----------------
Fetches the two PUBLIC wrist-worn HAR datasets used in this project into
../data/raw (skips anything that is already there).

  1. MHEALTH  (Banos et al., UCI ML Repository, CC BY 4.0)
       Official page : https://archive.ics.uci.edu/dataset/319/mhealth+dataset
       Mirror used   : https://github.com/colebryant/mhealth-classification
                       (contains the original, unmodified MHEALTHDATASET.zip)
  2. WHARF    (Bruno et al., 2014, public GitHub repository)
       https://github.com/centaurresearchgroup/WHARF

The ready-to-run submission package already contains both, so running this
script is only necessary if ../data/raw is missing. If your network cannot reach
GitHub, download MHEALTH from the official UCI page, and place either the
original MHEALTHDATASET.zip or the extracted mHealth_subject*.log files anywhere
under ../data/raw/ (data_loading.py will find them).
"""
import hashlib
import io
import os
import shutil
import sys
import urllib.request
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "..", "data", "raw")

MHEALTH_URL = ("https://raw.githubusercontent.com/colebryant/mhealth-classification/"
               "master/MHEALTHDATASET.zip")
MHEALTH_SHA256 = "16ad0ce709f3f00df18f348610d15bce0884b79e2143f57f446493673f02b8e0"
WHARF_URL = "https://codeload.github.com/centaurresearchgroup/WHARF/zip/refs/heads/master"


def _get(url):
    print(f"  downloading {url}")
    with urllib.request.urlopen(url, timeout=120) as r:
        return r.read()


def get_mhealth():
    dst = os.path.join(RAW, "MHEALTHDATASET.zip")
    if os.path.exists(dst):
        print("MHEALTH already present.")
        return
    os.makedirs(RAW, exist_ok=True)
    blob = _get(MHEALTH_URL)
    digest = hashlib.sha256(blob).hexdigest()
    if digest != MHEALTH_SHA256:
        print(f"  WARNING: sha256 mismatch ({digest}); the mirror may have changed.")
    with open(dst, "wb") as f:
        f.write(blob)
    print("  saved", dst)


def get_wharf():
    dst = os.path.join(RAW, "WHARF")
    if os.path.isdir(os.path.join(dst, "Data")):
        print("WHARF already present.")
        return
    blob = _get(WHARF_URL)
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        z.extractall(os.path.join(RAW, "_wharf_tmp"))
    tmp = os.path.join(RAW, "_wharf_tmp", "WHARF-master", "WHARF Data Set")
    os.makedirs(dst, exist_ok=True)
    shutil.copytree(os.path.join(tmp, "Data"), os.path.join(dst, "Data"))
    for fn in ("MANUAL.txt", "README.md"):
        shutil.copy(os.path.join(tmp, fn), dst)
    shutil.rmtree(os.path.join(RAW, "_wharf_tmp"))
    print("  saved", dst)


if __name__ == "__main__":
    try:
        get_mhealth()
        get_wharf()
    except Exception as e:  # network problems etc.
        print("Download failed:", e)
        sys.exit(1)
