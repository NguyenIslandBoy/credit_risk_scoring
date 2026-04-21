"""
data_loader.py
Handles Kaggle dataset download and raw data loading.
"""

import os
import zipfile
import pandas as pd
from pathlib import Path


# ── Paths ────────────────────────────────────────────────────────────────────
ROOT_DIR   = Path(__file__).resolve().parent.parent
DATA_RAW   = ROOT_DIR / "data" / "raw"
KAGGLE_COMPETITION = "home-credit-default-risk"

TARGET_FILES = [
    "application_train.csv",
    "application_test.csv",
]


# ── Download ─────────────────────────────────────────────────────────────────
def download_data(force: bool = False) -> None:
    """
    Download Home Credit competition files via Kaggle API.
    Skips download if target files already exist, unless force=True.
    """
    DATA_RAW.mkdir(parents=True, exist_ok=True)

    all_present = all((DATA_RAW / f).exists() for f in TARGET_FILES)
    if all_present and not force:
        print("[data_loader] Data already present — skipping download.")
        return

    print("[data_loader] Downloading from Kaggle...")
    os.system(
        f"kaggle competitions download -c {KAGGLE_COMPETITION} "
        f"-p {DATA_RAW} --force"
    )

    # Unzip
    zip_path = DATA_RAW / f"{KAGGLE_COMPETITION}.zip"
    if zip_path.exists():
        print("[data_loader] Extracting zip...")
        with zipfile.ZipFile(zip_path, "r") as z:
            for member in z.namelist():
                filename = Path(member).name
                if filename in TARGET_FILES:
                    target = DATA_RAW / filename
                    with z.open(member) as src, open(target, "wb") as dst:
                        dst.write(src.read())
        zip_path.unlink()
        print("[data_loader] Extraction complete.")
    else:
        # Kaggle CLI may have already extracted
        print("[data_loader] No zip found — assuming files extracted directly.")


# ── Load ─────────────────────────────────────────────────────────────────────
def load_train(nrows: int | None = None) -> pd.DataFrame:
    """Load application_train.csv. Pass nrows for quick iteration."""
    path = DATA_RAW / "application_train.csv"
    _assert_exists(path)
    df = pd.read_csv(path, nrows=nrows)
    print(f"[data_loader] Train loaded: {df.shape[0]:,} rows × {df.shape[1]} cols")
    return df


def load_test(nrows: int | None = None) -> pd.DataFrame:
    """Load application_test.csv."""
    path = DATA_RAW / "application_test.csv"
    _assert_exists(path)
    df = pd.read_csv(path, nrows=nrows)
    print(f"[data_loader] Test loaded:  {df.shape[0]:,} rows × {df.shape[1]} cols")
    return df


# ── Helpers ───────────────────────────────────────────────────────────────────
def _assert_exists(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(
            f"[data_loader] File not found: {path}\n"
            "Run download_data() first."
        )


# ── Smoke test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    download_data()
    train = load_train(nrows=5000)
    test  = load_test(nrows=1000)

    print("\n── Train sample ──")
    print(train.head(3).to_string())
    print("\n── Target distribution ──")
    print(train["TARGET"].value_counts(normalize=True).round(4))