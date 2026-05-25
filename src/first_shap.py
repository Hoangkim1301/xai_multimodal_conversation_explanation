import pandas as pd
import numpy as np
import pickle
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

# Step 1 — Load the diabetes dataset
url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
columns = ["Pregnancies","Glucose","BloodPressure","SkinThickness",
           "Insulin","BMI","DiabetesPedigree","Age","Outcome"]

df = pd.read_csv(url, names=columns)
print("Dataset loaded! Shape:", df.shape)
print(df.head(3))

# Step 2 — Train a Random Forest classifier
X = df.drop("Outcome", axis=1)
y = df["Outcome"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
print("\nModel trained! Accuracy:", round(model.score(X_test, y_test) * 100, 2), "%")

# Step 3 — Save the model as .pkl
with open("data/diabetes_model.pkl", "wb") as f:
    pickle.dump(model, f)
print("Model saved to data/diabetes_model.pkl")

# Step 4 — Run SHAP explanation on one patient
explainer = shap.TreeExplainer(model)
patient = X_test.iloc[0:1]
shap_values = explainer.shap_values(patient)

print("\n--- SHAP Explanation for Patient ---")
print("Patient data:")
print(patient.to_string())
print("\nPrediction:", "Diabetic" if model.predict(patient)[0] == 1 else "Not Diabetic")
print("\nFeature contributions (positive = pushes toward diabetes):")

# Handle all SHAP output formats
if isinstance(shap_values, list):
    values = shap_values[1][0]
elif hasattr(shap_values, 'values'):
    values = shap_values.values[0, :, 1]
else:
    # numpy array — shape is (1, features, classes) or (1, features)
    if shap_values.ndim == 3:
        values = shap_values[0, :, 1]
    else:
        values = shap_values[0]

for feature, value in zip(columns[:-1], values):
    direction = "pushes TOWARD diabetes" if value > 0 else "pushes AWAY from diabetes"
    print(f"  {feature:20s}: {value:+.4f}  ({direction})")

print("\nDone! Your first SHAP explanation is working.")