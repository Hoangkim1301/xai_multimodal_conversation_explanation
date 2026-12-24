"""The data contract between the warehouse (`ml_features`) and the model."""

SENSORS = ("volt", "rotate", "pressure", "vibration")
NUMERIC = (
    ["age_years"]
    + [f"{s}_{kind}" for s in SENSORS for kind in ("mean_3h", "mean_24h", "std_24h")]
    + [f"error{i}_count_24h" for i in range(1, 6)]
    + [f"days_since_comp{i}" for i in range(1, 5)]
)
CATEGORICAL = ["model"]
FEATURES = CATEGORICAL + NUMERIC
LABEL = "failure_next_24h"
CLASSES = ["failure", "no_failure"]
