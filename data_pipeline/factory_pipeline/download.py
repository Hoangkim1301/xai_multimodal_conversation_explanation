"""Download the Microsoft Azure Predictive Maintenance dataset.

The Kaggle page lists the license as "Unknown", so the data is fetched at run time and is
never committed to the repository.
"""

import urllib.request
import zipfile

from factory_pipeline import config

URL = (
    "https://www.kaggle.com/api/v1/datasets/download/"
    "arnabbiswas1/microsoft-azure-predictive-maintenance"
)
FILES = (
    "PdM_telemetry.csv",
    "PdM_errors.csv",
    "PdM_maint.csv",
    "PdM_failures.csv",
    "PdM_machines.csv",
)


def download(force: bool = False) -> None:
    """Download and unzip the CSV files into the source folder, once."""
    config.SOURCE_DIR.mkdir(parents=True, exist_ok=True)
    if not force and all((config.SOURCE_DIR / name).exists() for name in FILES):
        print(f"dataset already present in {config.SOURCE_DIR}")
        return
    archive = config.SOURCE_DIR / "azure_pdm.zip"
    urllib.request.urlretrieve(URL, archive)
    with zipfile.ZipFile(archive) as handle:
        for name in FILES:
            # Extract by exact member name, so a crafted path inside the zip is never written.
            (config.SOURCE_DIR / name).write_bytes(handle.read(name))
    print(f"dataset written to {config.SOURCE_DIR}")
