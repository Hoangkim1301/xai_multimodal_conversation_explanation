import pandas as pd
import numpy as np
import pickle
from lime import lime_tabular

# Step 1 — Load the dataset and the saved model
url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
columns = ["Pregnancies","Glucose","BloodPressure","SkinThickness",
           "Insulin","BMI","DiabetesPedigree","Age","Outcome"]

df = pd.read_csv(url, names=columns)
X = df.drop("Outcome", axis=1)
y = df["Outcome"]

# Load the model we already saved
with open("data/diabetes_model.pkl", "rb") as f:
    model = pickle.load(f)
print("Model loaded successfully!")

# Step 2 — Create the LIME explainer
explainer = lime_tabular.LimeTabularExplainer(
    training_data=X.values,
    feature_names=X.columns.tolist(),
    class_names=["Not Diabetic", "Diabetic"],
    mode="classification"
)
print("LIME explainer created!")

# Step 3 — Explain the same patient as before
patient = X.iloc[0].values  # first patient in dataset

explanation = explainer.explain_instance(
    data_row=patient,
    predict_fn=model.predict_proba,
    num_features=8
)

# Step 4 — Print the explanation
print("\n--- LIME Explanation for Patient ---")
print("Patient data:")
for feature, value in zip(columns[:-1], patient):
    print(f"  {feature:20s}: {value}")

pred = model.predict([patient])[0]
proba = model.predict_proba([patient])[0]
print(f"\nPrediction: {'Diabetic' if pred == 1 else 'Not Diabetic'}")
print(f"Confidence: Not Diabetic={round(proba[0]*100, 1)}%  Diabetic={round(proba[1]*100, 1)}%")

print("\nFeature contributions (positive = pushes toward Diabetic):")
for feature, weight in explanation.as_list():
    direction = "pushes TOWARD diabetes" if weight > 0 else "pushes AWAY from diabetes"
    print(f"  {feature:45s}: {weight:+.4f}  ({direction})")

print("\nDone! Your first LIME explanation is working.")