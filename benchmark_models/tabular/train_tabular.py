"""Train and export the seven tabular benchmark models end to end.

For each dataset this writes benchmark_models/tabular/<slug>/ containing:
  model.pkl     pickled sklearn Pipeline that accepts a raw DataFrame with the
                readable feature columns and provides predict / predict_proba
  training.csv  training-split sample: feature columns plus a 'target' column
  card.json     metadata, held-out accuracy and three example instances

Downloads are cached in benchmark_models/tabular/_raw/ (not committed data).

Run from the repository root:
    .venv/Scripts/python.exe -I benchmark_models/tabular/train_tabular.py
"""

from __future__ import annotations

import io
import json
import pickle
import re
import subprocess
import sys
import time
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

HERE = Path(__file__).resolve().parent
RAW_DIR = HERE / "_raw"
SEED = 0
TEST_SIZE = 0.2
MAX_TRAINING_ROWS = 5000
N_EXAMPLES = 3
TIMING_REPEATS = 200

ADULT_URL = "https://archive.ics.uci.edu/static/public/2/adult.zip"
BANK_URL = "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip"
WDBC_URL = "https://archive.ics.uci.edu/static/public/17/breast+cancer+wisconsin+diagnostic.zip"
AI4I_URL = "https://archive.ics.uci.edu/static/public/601/ai4i+2020+predictive+maintenance+dataset.zip"
CAR_URL = "https://archive.ics.uci.edu/static/public/19/car+evaluation.zip"
STEEL_URL = "https://archive.ics.uci.edu/static/public/198/steel+plates+faults.zip"
PENGUINS_URL = (
    "https://raw.githubusercontent.com/allisonhorst/palmerpenguins/main/inst/extdata/penguins.csv"
)

# Run in a fresh interpreter (-I) so the saved pickle is loaded without this process's state.
VERIFY_SNIPPET = r"""
import json, pickle, sys, time
import pandas as pd
model_path, card_path = sys.argv[1], sys.argv[2]
start = time.perf_counter()
with open(model_path, "rb") as fh:
    model = pickle.load(fh)
load_s = time.perf_counter() - start
card = json.load(open(card_path, encoding="utf-8"))
rows = pd.DataFrame(card["example_instances"])[card["feature_names"]]
proba = model.predict_proba(rows)
pred = model.predict(rows)
print(json.dumps({
    "load_s": round(load_s, 4),
    "predictions": [str(p) for p in pred],
    "proba_row_sums": [float(s) for s in proba.sum(axis=1)],
    "classes": [str(c) for c in model.classes_],
}))
"""


@dataclass
class Dataset:
    slug: str
    name: str
    algorithm: str
    description: str
    dataset_name: str
    dataset_url: str
    license: str
    X: pd.DataFrame
    y: pd.Series
    numeric: list[str]
    estimator: Any
    scale: bool
    column_mapping: dict[str, str]
    notes: list[str] = field(default_factory=list)
    class_order: list[str] | None = None


def fetch(url: str, filename: str) -> Path:
    """Download url into RAW_DIR once and reuse the cached copy afterwards."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    path = RAW_DIR / filename
    if not path.exists():
        with urllib.request.urlopen(url, timeout=120) as response:
            path.write_bytes(response.read())
    return path


def zip_member(archive: Path, member: str) -> bytes:
    with zipfile.ZipFile(archive) as zf:
        return zf.read(member)


def to_py(value: Any) -> Any:
    """Convert numpy scalars to plain Python values for JSON."""
    return value.item() if isinstance(value, np.generic) else value


def snake_case(name: str) -> str:
    return re.sub(r"(?<=[a-z])(?=[A-Z])", "_", name).lower()


# ---------------------------------------------------------------- dataset loaders


def load_adult() -> Dataset:
    archive = fetch(ADULT_URL, "adult.zip")
    columns = [
        "age", "workclass", "fnlwgt", "education", "education_num", "marital_status",
        "occupation", "relationship", "race", "sex", "capital_gain", "capital_loss",
        "hours_per_week", "native_country", "income",
    ]  # fmt: skip
    train = pd.read_csv(
        io.BytesIO(zip_member(archive, "adult.data")), header=None, names=columns,
        skipinitialspace=True, na_values="?",
    )  # fmt: skip
    # adult.test starts with a "|1x3 Cross validator" line and its labels end with a period.
    test = pd.read_csv(
        io.BytesIO(zip_member(archive, "adult.test")), header=None, names=columns,
        skipinitialspace=True, na_values="?", skiprows=1,
    )  # fmt: skip
    df = pd.concat([train, test], ignore_index=True)
    df["income"] = df["income"].str.rstrip(".")
    X = df[columns[:-1]]
    missing = X.isna().sum()
    missing_text = ", ".join(f"{c} ({int(missing[c])})" for c in X.columns if missing[c] > 0)
    return Dataset(
        slug="adult-income",
        name="Adult income",
        algorithm=(
            "HistGradientBoostingClassifier (scikit-learn, default hyperparameters, "
            "random_state=0); numeric features passed through, categorical features one-hot encoded"
        ),
        description=(
            "Predicts whether a person's annual income is above $50K from US census attributes "
            "such as age, education, occupation and weekly hours worked. The data is the UCI Adult "
            "extract, combining adult.data and adult.test."
        ),
        dataset_name="Adult (Census Income), UCI ID 2",
        dataset_url="https://archive.ics.uci.edu/dataset/2/adult",
        license="CC BY 4.0",
        X=X,
        y=df["income"],
        numeric=["age", "fnlwgt", "education_num", "capital_gain", "capital_loss", "hours_per_week"],
        estimator=HistGradientBoostingClassifier(random_state=SEED),
        scale=False,
        column_mapping={c.replace("_", "-"): c for c in columns[:-1]},
        notes=[
            f"adult.data ({len(train)} rows) and adult.test ({len(test)} rows) were concatenated; "
            "the test file's header line and the trailing periods on its labels were removed.",
            "Missing values ('?') are imputed inside the pipeline (median for numeric, most "
            f"frequent value for categorical). Cells missing per column: {missing_text}.",
            "No columns were dropped.",
        ],
    )


def load_bank() -> Dataset:
    outer = fetch(BANK_URL, "bank.zip")
    with zipfile.ZipFile(io.BytesIO(zip_member(outer, "bank.zip"))) as inner:
        raw = inner.read("bank-full.csv")
    df = pd.read_csv(io.BytesIO(raw), sep=";")
    df = df.drop(columns=["duration"])
    X = df.drop(columns=["y"])
    return Dataset(
        slug="bank-marketing",
        name="Bank marketing",
        algorithm=(
            "LogisticRegression (scikit-learn, max_iter=1000); numeric features median-imputed and "
            "standardized, categorical features one-hot encoded"
        ),
        description=(
            "Predicts whether a bank client will subscribe to a term deposit from client attributes "
            "and the history of contacts in a Portuguese bank's direct phone marketing campaigns. "
            f"The bank-full.csv file has {len(df)} rows."
        ),
        dataset_name="Bank Marketing (bank-full.csv), UCI ID 222",
        dataset_url="https://archive.ics.uci.edu/dataset/222/bank+marketing",
        license="CC BY 4.0",
        X=X,
        y=df["y"].astype(str),
        numeric=["age", "balance", "day", "campaign", "pdays", "previous"],
        estimator=LogisticRegression(max_iter=1000),
        scale=True,
        column_mapping={c: c for c in X.columns},
        notes=[
            "Dropped column 'duration' (length of the last call in seconds). It is only known "
            "after the call has ended, so it is not available for a prospective prediction; this "
            "is a modelling decision of this benchmark, not a UCI recommendation.",
            "The value 'unknown' in job, education, contact and poutcome is kept as its own category.",
            "pdays = -1 means the client was not contacted in a previous campaign; kept as given.",
        ],
    )


def load_wdbc() -> Dataset:
    archive = fetch(WDBC_URL, "wdbc.zip")
    base = [
        "radius", "texture", "perimeter", "area", "smoothness", "compactness",
        "concavity", "concave_points", "symmetry", "fractal_dimension",
    ]  # fmt: skip
    features = [f"{stat}_{name}" for stat in ("mean", "se", "worst") for name in base]
    raw = zip_member(archive, "wdbc.data")
    df = pd.read_csv(io.BytesIO(raw), header=None, names=["id", "diagnosis"] + features)
    return Dataset(
        slug="breast-cancer-wisconsin",
        name="Breast cancer Wisconsin (diagnostic)",
        algorithm=(
            "SVC (scikit-learn, RBF kernel, probability=True, random_state=0) on standardized "
            "numeric features"
        ),
        description=(
            "Classifies breast masses as malignant or benign from ten cell-nucleus measurements, each "
            "given as mean, standard error and worst value (30 features). The data comes from digitized "
            f"images of fine needle aspirates and has {len(df)} rows."
        ),
        dataset_name="Breast Cancer Wisconsin (Diagnostic), UCI ID 17",
        dataset_url="https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic",
        license="CC BY 4.0",
        X=df[features],
        y=df["diagnosis"].map({"M": "malignant", "B": "benign"}),
        numeric=features,
        estimator=SVC(probability=True, random_state=SEED),
        scale=True,
        column_mapping={c: c for c in features},
        notes=[
            "Dropped column 'id' (patient/sample identifier).",
            "Diagnosis M/B was mapped to malignant/benign. No missing values.",
        ],
    )


def load_ai4i() -> Dataset:
    archive = fetch(AI4I_URL, "ai4i.zip")
    raw = zip_member(archive, "ai4i2020.csv")
    df = pd.read_csv(io.BytesIO(raw), encoding="utf-8-sig")
    dropped = ["UDI", "Product ID", "TWF", "HDF", "PWF", "OSF", "RNF"]
    df = df.drop(columns=dropped)
    rename = {
        "Type": "type",
        "Air temperature [K]": "air_temperature_k",
        "Process temperature [K]": "process_temperature_k",
        "Rotational speed [rpm]": "rotational_speed_rpm",
        "Torque [Nm]": "torque_nm",
        "Tool wear [min]": "tool_wear_min",
    }
    df = df.rename(columns=rename)
    y = df.pop("Machine failure").map({0: "no_failure", 1: "failure"})
    features = list(rename.values())
    return Dataset(
        slug="ai4i-maintenance",
        name="AI4I 2020 predictive maintenance",
        algorithm=(
            "RandomForestClassifier (scikit-learn, 100 trees, random_state=0); product type "
            "one-hot encoded, numeric features passed through"
        ),
        description=(
            "Predicts whether an industrial machine fails from its product type and operating readings "
            "(air and process temperature, rotational speed, torque and tool wear). The AI4I 2020 "
            f"dataset is synthetic and has {len(df)} rows."
        ),
        dataset_name="AI4I 2020 Predictive Maintenance Dataset, UCI ID 601",
        dataset_url="https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset",
        license="CC BY 4.0",
        X=df[features],
        y=y,
        numeric=["air_temperature_k", "process_temperature_k", "rotational_speed_rpm", "torque_nm", "tool_wear_min"],
        estimator=RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=-1),
        scale=False,
        column_mapping=dict(rename),
        notes=[
            "Dropped UDI and Product ID (row number and product identifier).",
            "Dropped the failure-mode columns TWF, HDF, PWF, OSF and RNF because they are label "
            "leakage for 'Machine failure'.",
            "Target 'Machine failure' (0/1) was mapped to no_failure/failure. No missing values.",
        ],
    )


def load_car() -> Dataset:
    archive = fetch(CAR_URL, "car.zip")
    columns = ["buying", "maint", "doors", "persons", "lug_boot", "safety", "class"]
    raw = zip_member(archive, "car.data")
    df = pd.read_csv(io.BytesIO(raw), header=None, names=columns)
    X = df[columns[:-1]]
    return Dataset(
        slug="car-evaluation",
        name="Car evaluation",
        algorithm=(
            "MultinomialNB (scikit-learn, default alpha=1.0) on one-hot encoded categorical features"
        ),
        description=(
            "Classifies car acceptability as unacc, acc, good or vgood from six categorical attributes "
            "such as buying price, safety and luggage-boot size. The data was derived from a hierarchical "
            f"decision model and has {len(df)} rows, one per combination of attribute values."
        ),
        dataset_name="Car Evaluation, UCI ID 19",
        dataset_url="https://archive.ics.uci.edu/dataset/19/car+evaluation",
        license="CC BY 4.0",
        X=X,
        y=df["class"],
        numeric=[],
        estimator=MultinomialNB(),
        scale=False,
        column_mapping={c: c for c in X.columns},
        notes=[
            "All six attributes are categorical; their values are kept as strings "
            "(for example doors '5more' and persons 'more').",
            "No missing values. No columns were dropped.",
        ],
        class_order=["unacc", "acc", "good", "vgood"],
    )


def load_penguins() -> Dataset:
    path = fetch(PENGUINS_URL, "penguins.csv")
    df = pd.read_csv(path)
    rows_with_missing = int(df.drop(columns=["year"]).isna().any(axis=1).sum())
    df = df.drop(columns=["year"])
    y = df.pop("species")
    X = df
    return Dataset(
        slug="palmer-penguins",
        name="Palmer penguins",
        algorithm=(
            "KNeighborsClassifier (scikit-learn, k=5); numeric features median-imputed and "
            "standardized, categorical features one-hot encoded"
        ),
        description=(
            "Classifies penguin species (Adelie, Chinstrap or Gentoo) from island, bill and flipper "
            "measurements, body mass and sex. The Palmer Penguins dataset has "
            f"{len(df)} rows, and some measurements or sex values are missing."
        ),
        dataset_name="Palmer Penguins (penguins.csv), palmerpenguins repository",
        dataset_url=PENGUINS_URL,
        license="CC0 1.0 Universal",
        X=X,
        y=y,
        numeric=["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"],
        estimator=KNeighborsClassifier(n_neighbors=5),
        scale=True,
        column_mapping={c: c for c in X.columns},
        notes=[
            "Dropped column 'year' (collection year of the observation, not a physical measurement).",
            f"Rows with at least one missing value: {rows_with_missing}. Missing values are imputed "
            "inside the pipeline (median for numeric, most frequent for categorical); no rows were removed.",
        ],
    )


def load_steel() -> Dataset:
    archive = fetch(STEEL_URL, "steel.zip")
    names = [
        line.strip()
        for line in zip_member(archive, "Faults27x7_var").decode("ascii").splitlines()
        if line.strip()
    ]
    if len(names) != 34:
        raise ValueError(f"expected 34 column names in Faults27x7_var, found {len(names)}")
    raw = zip_member(archive, "Faults.NNA")
    df = pd.read_csv(io.BytesIO(raw), sep="\t", header=None, names=names)
    fault_cols = names[27:]
    faults = df[fault_cols].to_numpy()
    if not (faults.sum(axis=1) == 1).all():
        raise ValueError("expected exactly one fault indicator per row")
    y = pd.Series(np.array(fault_cols)[faults.argmax(axis=1)], index=df.index, name="target")
    feature_names = names[:27]
    mapping = {orig: snake_case(orig) for orig in feature_names}
    X = df[feature_names].rename(columns=mapping)
    if not np.allclose(X["log_of_areas"], np.log10(X["pixels_areas"]), atol=1e-3):
        raise ValueError("column order check failed: log_of_areas != log10(pixels_areas)")
    return Dataset(
        slug="steel-plates",
        name="Steel plates faults",
        algorithm=(
            "MLPClassifier (scikit-learn, one hidden layer of 100 units, max_iter=1000, "
            "random_state=0) on standardized numeric features"
        ),
        description=(
            "Classifies the type of surface fault on a steel plate (seven classes) from 27 numeric "
            "measurements of the fault region. The seven fault indicator columns were merged into one "
            f"label; each of the {len(df)} rows has exactly one fault type."
        ),
        dataset_name="Steel Plates Faults, UCI ID 198",
        dataset_url="https://archive.ics.uci.edu/dataset/198/steel+plates+faults",
        license="CC BY 4.0",
        X=X,
        y=y,
        numeric=list(X.columns),
        estimator=MLPClassifier(hidden_layer_sizes=(100,), max_iter=1000, random_state=SEED),
        scale=True,
        column_mapping=mapping,
        notes=[
            "Target: the seven indicator columns Pastry, Z_Scratch, K_Scatch, Stains, Dirtiness, "
            "Bumps and Other_Faults (spelled as in the UCI file) were merged into one 7-class label.",
            "Column order was checked against the data: log_of_areas equals log10(pixels_areas) "
            "on every row.",
            "type_of_steel_a300 and type_of_steel_a400 are 0/1 indicator columns kept as numeric.",
            "No missing values. No columns were dropped.",
        ],
        class_order=fault_cols,
    )


LOADERS: list[Callable[[], Dataset]] = [
    load_adult,
    load_bank,
    load_wdbc,
    load_ai4i,
    load_car,
    load_penguins,
    load_steel,
]


# ---------------------------------------------------------------- training


def build_pipeline(feature_types: dict[str, str], estimator: Any, scale: bool) -> Pipeline:
    numeric = [c for c, kind in feature_types.items() if kind == "numeric"]
    categorical = [c for c, kind in feature_types.items() if kind == "categorical"]
    numeric_steps: list[tuple[str, Any]] = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        numeric_steps.append(("scale", StandardScaler()))
    transformers: list[tuple[str, Any, list[str]]] = []
    if numeric:
        transformers.append(("numeric", Pipeline(numeric_steps), numeric))
    if categorical:
        categorical_steps = Pipeline(
            [
                ("impute", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
        transformers.append(("categorical", categorical_steps, categorical))
    return Pipeline([("preprocess", ColumnTransformer(transformers)), ("model", estimator)])


def pick_examples(X_sample: pd.DataFrame, y_sample: pd.Series) -> list[dict[str, Any]]:
    """Pick N_EXAMPLES real rows without missing values, preferring distinct labels."""
    complete = X_sample.dropna()
    labels = y_sample.loc[complete.index]
    order = np.random.RandomState(SEED).permutation(len(complete))
    chosen: list[Any] = []
    seen_labels: set[Any] = set()
    for pos in order:
        idx = complete.index[pos]
        if labels.loc[idx] in seen_labels:
            continue
        chosen.append(idx)
        seen_labels.add(labels.loc[idx])
        if len(chosen) == N_EXAMPLES:
            break
    for pos in order:
        if len(chosen) == N_EXAMPLES:
            break
        idx = complete.index[pos]
        if idx not in chosen:
            chosen.append(idx)
    return [{k: to_py(v) for k, v in complete.loc[idx].items()} for idx in chosen]


def verify_fresh_process(out_dir: Path) -> dict[str, Any]:
    proc = subprocess.run(
        [sys.executable, "-I", "-c", VERIFY_SNIPPET, str(out_dir / "model.pkl"), str(out_dir / "card.json")],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    return json.loads(proc.stdout.strip().splitlines()[-1])


def run_dataset(ds: Dataset) -> dict[str, Any]:
    out_dir = HERE / ds.slug
    out_dir.mkdir(parents=True, exist_ok=True)

    X_train, X_test, y_train, y_test = train_test_split(
        ds.X, ds.y, test_size=TEST_SIZE, random_state=SEED, stratify=ds.y
    )
    feature_types = {c: ("numeric" if c in ds.numeric else "categorical") for c in ds.X.columns}
    pipe = build_pipeline(feature_types, ds.estimator, ds.scale)
    pipe.fit(X_train, y_train)

    train_acc = float(accuracy_score(y_train, pipe.predict(X_train)))
    test_acc = float(accuracy_score(y_test, pipe.predict(X_test)))
    majority = y_train.value_counts().idxmax()
    baseline = float((y_test == majority).mean())

    if len(X_train) > MAX_TRAINING_ROWS:
        X_sample, _, y_sample, _ = train_test_split(
            X_train, y_train, train_size=MAX_TRAINING_ROWS, random_state=SEED, stratify=y_train
        )
        sample_note = f"stratified sample of {MAX_TRAINING_ROWS} rows drawn from the training split"
    else:
        X_sample, y_sample = X_train, y_train
        sample_note = "all training-split rows (the training split has fewer than 5000 rows)"
    X_sample = X_sample.sort_index()
    y_sample = y_sample.loc[X_sample.index]

    feature_names = list(ds.X.columns)
    training = X_sample.assign(target=y_sample)
    training.to_csv(out_dir / "training.csv", index=False)
    reloaded = pd.read_csv(out_dir / "training.csv")
    if list(reloaded.columns) != feature_names + ["target"]:
        raise AssertionError(f"{ds.slug}: training.csv columns do not match the pipeline inputs")
    pipe.predict(reloaded[feature_names].head(5))

    with open(out_dir / "model.pkl", "wb") as fh:
        pickle.dump(pipe, fh)

    class_labels = [str(c) for c in (ds.class_order or sorted(ds.y.unique()))]
    examples = pick_examples(X_sample, y_sample)
    expected = pipe.predict(pd.DataFrame(examples)[feature_names])

    notes = [
        f"Full dataset: {len(ds.X)} rows, {len(feature_names)} input features.",
        f"Split: {int(round((1 - TEST_SIZE) * 100))}/{int(round(TEST_SIZE * 100))} stratified on the target, "
        f"random_state={SEED}: {len(X_train)} training rows, {len(X_test)} held-out rows.",
        f"Held-out test accuracy: {test_acc:.4f} (training accuracy {train_acc:.4f}). "
        f"Majority-class baseline on the same held-out rows: {baseline:.4f} "
        f"(always predicting '{majority}').",
        "model.pkl is fitted on the training split only, so the held-out accuracy applies to the saved model.",
        f"training.csv: {len(X_sample)} rows, {sample_note}.",
        f"Environment: scikit-learn {sklearn.__version__}, pandas {pd.__version__}.",
    ] + ds.notes

    column_mapping = {orig: new for orig, new in ds.column_mapping.items()}
    card = {
        "name": ds.name,
        "algorithm": ds.algorithm,
        "description": ds.description,
        "training_notes": " ".join(notes),
        "dataset_name": ds.dataset_name,
        "dataset_url": ds.dataset_url,
        "license": ds.license,
        "feature_names": feature_names,
        "feature_types": feature_types,
        "class_labels": class_labels,
        "example_instances": examples,
        "column_mapping": column_mapping,
    }
    with open(out_dir / "card.json", "w", encoding="utf-8") as fh:
        json.dump(card, fh, indent=2, ensure_ascii=False)

    single_row = X_test.iloc[[0]]
    pipe.predict_proba(single_row)
    start = time.perf_counter()
    for _ in range(TIMING_REPEATS):
        pipe.predict_proba(single_row)
    ms_per_call = (time.perf_counter() - start) / TIMING_REPEATS * 1000

    fresh = verify_fresh_process(out_dir)
    fresh_ok = (
        fresh["predictions"] == [str(p) for p in expected]
        and all(abs(s - 1.0) < 1e-6 for s in fresh["proba_row_sums"])
        and set(fresh["predictions"]) <= set(class_labels)
    )

    return {
        "slug": ds.slug,
        "train_acc": train_acc,
        "test_acc": test_acc,
        "baseline": baseline,
        "model_bytes": (out_dir / "model.pkl").stat().st_size,
        "training_rows": len(training),
        "ms_per_predict_proba": ms_per_call,
        "fresh_load_s": fresh["load_s"],
        "fresh_ok": fresh_ok,
        "example_predictions": fresh["predictions"],
    }


def main() -> None:
    summaries = []
    for loader in LOADERS:
        ds = loader()
        print(f"[{ds.slug}] {len(ds.X)} rows, {ds.X.shape[1]} features, {ds.y.nunique()} classes", flush=True)
        summary = run_dataset(ds)
        print(
            f"[{ds.slug}] test_acc={summary['test_acc']:.4f} train_acc={summary['train_acc']:.4f} "
            f"baseline={summary['baseline']:.4f} size={summary['model_bytes']} bytes "
            f"predict_proba_1row={summary['ms_per_predict_proba']:.3f} ms "
            f"fresh_load_ok={summary['fresh_ok']} (load {summary['fresh_load_s']} s)",
            flush=True,
        )
        summaries.append(summary)
    print("\nDone:", ", ".join(s["slug"] for s in summaries))


if __name__ == "__main__":
    main()
