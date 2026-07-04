from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report
import pandas as pd
import pickle


# =========================
# 1. Load German Credit data
# =========================

X, y = fetch_openml(
    data_id=31,
    as_frame=True,
    return_X_y=True
)

print("Dataset loaded successfully.")
print("Shape of X:", X.shape)
print("Target shape:", y.shape)


# =========================
# 2. Create and save CSV file
# =========================

df = X.copy()
df["target"] = y

csv_file_name = "german_credit_data.csv"
df.to_csv(csv_file_name, index=False)

print(f"CSV saved as: {csv_file_name}")
print("\nFirst 5 rows:")
print(df.head())


# =========================
# 3. Train-test split
# =========================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# =========================
# 4. Detect column types
# =========================

categorical_columns = X.select_dtypes(include=["category", "object"]).columns
numeric_columns = X.select_dtypes(exclude=["category", "object"]).columns

print("\nCategorical columns:")
print(list(categorical_columns))

print("\nNumeric columns:")
print(list(numeric_columns))


# =========================
# 5. Preprocessing
# =========================

preprocessor = ColumnTransformer(
    transformers=[
        ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_columns),
        ("numeric", "passthrough", numeric_columns)
    ]
)


# =========================
# 6. Create classification model
# =========================

model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=100,
            random_state=42
        ))
    ]
)


# =========================
# 7. Train model
# =========================

model.fit(X_train, y_train)

print("\nModel trained successfully.")


# =========================
# 8. Evaluate model
# =========================

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("\nAccuracy:", accuracy)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))


# =========================
# 9. Save trained model as PKL
# =========================

pkl_file_name = "german_credit_classifier.pkl"

with open(pkl_file_name, "wb") as f:
    pickle.dump(model, f)

print(f"\nModel saved as plain pickle: {pkl_file_name}")


# =========================
# 10. Test one prediction
# =========================

sample = X_test.iloc[[0]]
prediction = model.predict(sample)
prediction_proba = model.predict_proba(sample)

print("\nSample input:")
print(sample)

print("\nPrediction:")
print(prediction)

print("\nPrediction probabilities:")
print(prediction_proba)
