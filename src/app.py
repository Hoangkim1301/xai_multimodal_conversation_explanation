import streamlit as st
import pandas as pd
import numpy as np
import pickle
import shap
from lime import lime_tabular

st.set_page_config(page_title="XAI Agent", layout="wide")
st.title("Multimodal Explanation Agent")
st.markdown("Upload your trained classifier and dataset, then ask questions about predictions.")

# Session state initialization
if "model" not in st.session_state:
    st.session_state.model = None
if "feature_names" not in st.session_state:
    st.session_state.feature_names = None
if "X_train" not in st.session_state:
    st.session_state.X_train = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "pending_intent" not in st.session_state:
    st.session_state.pending_intent = None
if "waiting_for_patient" not in st.session_state:
    st.session_state.waiting_for_patient = False

# File uploaders
st.subheader("Step 1 — Upload your trained classifier")
model_file = st.file_uploader(
    "Upload your trained model (pickle file)",
    type=["pkl"],
    key="model_uploader"
)

if model_file is not None:
    st.session_state.model = pickle.loads(model_file.read())
    st.success("Model loaded successfully!")

st.subheader("Step 2 — Upload your dataset")
dataset_file = st.file_uploader(
    "Upload the training dataset (.csv)",
    type=["csv"],
    key="dataset_uploader"
)

if dataset_file is not None:
    df = pd.read_csv(dataset_file)
    st.session_state.feature_names = df.columns.tolist()
    st.session_state.X_train = df
    st.success("Dataset loaded successfully!")
    st.write("Dataset preview:")
    st.dataframe(df.head())

# Chat section — only show after both files uploaded
if st.session_state.model is not None and st.session_state.X_train is not None:

    st.subheader("Step 3 — Ask questions about the model")

    # Show chat history
    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.write(message["content"])

    user_input = st.chat_input("Ask about the model predictions...")

    if user_input:

        # Add user message to history and display
        st.session_state.chat_history.append(
            {"role": "user", "content": user_input}
        )
        with st.chat_message("user"):
            st.write(user_input)

        # Get shared variables
        model = st.session_state.model
        X_train = st.session_state.X_train.copy()
        feature_names = st.session_state.feature_names.copy()

        # Remove target column if present
        if "Outcome" in feature_names:
            feature_names = [f for f in feature_names if f != "Outcome"]
            X_train = X_train[feature_names]

        with st.chat_message("assistant"):

            # STAGE 2 — waiting for patient number
            if st.session_state.waiting_for_patient:

                # User asked new question instead of giving number
                if any(word in user_input.lower() for word in
                       ["why", "lime", "predict", "overall",
                        "important", "explain", "hello", "feature"]):
                    st.session_state.waiting_for_patient = False
                    st.session_state.pending_intent = None
                    response = "No problem! What would you like to know?"
                    st.write(response)
                    st.session_state.chat_history.append(
                        {"role": "assistant", "content": response}
                    )

                else:
                    try:
                        patient_idx = int(user_input.strip())

                        if patient_idx < 0 or patient_idx >= len(X_train):
                            response = f"Please enter a number between 0 and {len(X_train)-1}"
                            st.write(response)
                            st.session_state.chat_history.append(
                                {"role": "assistant", "content": response}
                            )

                        else:
                            patient = X_train.iloc[patient_idx]
                            intent = st.session_state.pending_intent
                            st.session_state.waiting_for_patient = False
                            st.session_state.pending_intent = None

                            if intent == "shap":
                                st.write("Running SHAP explanation...")
                                explainer = shap.TreeExplainer(model)
                                shap_values = explainer.shap_values(
                                    pd.DataFrame([patient], columns=feature_names)
                                )
                                if isinstance(shap_values, list):
                                    values = shap_values[1][0]
                                elif shap_values.ndim == 3:
                                    values = shap_values[0, :, 1]
                                else:
                                    values = shap_values[0]

                                pred = model.predict(
                                    pd.DataFrame([patient], columns=feature_names)
                                )[0]
                                response = f"SHAP Explanation for Patient {patient_idx}\n"
                                response += f"Prediction: {'Diabetic' if pred==1 else 'Not Diabetic'}\n\n"
                                pairs = sorted(zip(feature_names, values),
                                             key=lambda x: abs(x[1]), reverse=True)
                                for feat, val in pairs:
                                    direction = "increases risk" if val > 0 else "decreases risk"
                                    response += f"{feat}: {val:+.4f} ({direction})\n"
                                
                                for line in response.split('\n'):
                                    if line.strip():
                                        st.write(line)
                                st.session_state.chat_history.append(
                                    {"role": "assistant", "content": response}
                                )

                            elif intent == "lime":
                                st.write("Running LIME explanation...")
                                explainer = lime_tabular.LimeTabularExplainer(
                                    training_data=X_train.values,
                                    feature_names=feature_names,
                                    class_names=["Not Diabetic", "Diabetic"],
                                    mode="classification"
                                )
                                exp = explainer.explain_instance(
                                    data_row=patient.values,
                                    predict_fn=model.predict_proba,
                                    num_features=len(feature_names)
                                )
                                pred = model.predict([patient.values])[0]
                                response = f"LIME Explanation for Patient {patient_idx}\n"
                                response += f"Prediction: {'Diabetic' if pred==1 else 'Not Diabetic'}\n\n"
                                for feat, weight in sorted(exp.as_list(),
                                                          key=lambda x: abs(x[1]),
                                                          reverse=True):
                                    direction = "increases risk" if weight > 0 else "decreases risk"
                                    response += f"{feat}: {weight:+.4f} ({direction})\n"
                                
                                for line in response.split('\n'):
                                    if line.strip():
                                        st.write(line)
                                st.session_state.chat_history.append(
                                    {"role": "assistant", "content": response}
                                )

                            elif intent == "predict":
                                pred = model.predict(
                                    pd.DataFrame([patient], columns=feature_names)
                                )[0]
                                proba = model.predict_proba(
                                    pd.DataFrame([patient], columns=feature_names)
                                )[0]
                                response = f"Prediction for Patient {patient_idx}:\n\n"
                                response += f"Result: {'Diabetic' if pred==1 else 'Not Diabetic'}\n"
                                response += f"Confidence: {round(max(proba)*100, 1)}%\n\n"
                                response += "Patient data:\n"
                                for feat, val in zip(feature_names, patient):
                                    response += f"  {feat}: {val}\n"
                                
                                for line in response.split('\n'):
                                    if line.strip():
                                        st.write(line)
                                st.session_state.chat_history.append(
                                    {"role": "assistant", "content": response}
                                )

                    except ValueError:
                        response = "Please enter a valid patient number (e.g. 5)"
                        st.write(response)
                        st.session_state.chat_history.append(
                            {"role": "assistant", "content": response}
                        )

            # STAGE 1 — figure out what user wants
            else:
                msg = user_input.lower()

                if any(word in msg for word in
                       ["overall", "global", "important",
                        "all patients", "general", "matter", "most"]):
                    st.write("Running global SHAP explanation...")
                    explainer = shap.TreeExplainer(model)
                    sample = X_train.sample(min(100, len(X_train)), random_state=42)
                    shap_values = explainer.shap_values(sample)
                    if isinstance(shap_values, list):
                        values = np.abs(shap_values[1]).mean(axis=0)
                    elif shap_values.ndim == 3:
                        values = np.abs(shap_values[:, :, 1]).mean(axis=0)
                    else:
                        values = np.abs(shap_values).mean(axis=0)

                    response = "Global Feature Importance:\n\n"
                    pairs = sorted(zip(feature_names, values),
                                  key=lambda x: x[1], reverse=True)
                    for rank, (feat, val) in enumerate(pairs, 1):
                        response += f"{rank}. {feat}: {val:.4f}\n"
                    
                    for line in response.split('\n'):
                        if line.strip():
                            st.write(line)
                    st.session_state.chat_history.append(
                        {"role": "assistant", "content": response}
                    )
                elif "lime" in msg:
                    response = "Which patient would you like a LIME explanation for?\nPlease enter a patient number (0 to 767)"
                    st.write(response)
                    st.session_state.waiting_for_patient = True
                    st.session_state.pending_intent = "lime"
                    st.session_state.chat_history.append(
                        {"role": "assistant", "content": response}
                    )

                elif any(word in msg for word in
                         ["why", "shap", "explain", "reason",
                          "feature", "because"]):
                    response = "Which patient would you like me to explain?\nPlease enter a patient number (0 to 767)"
                    st.write(response)
                    st.session_state.waiting_for_patient = True
                    st.session_state.pending_intent = "shap"
                    st.session_state.chat_history.append(
                        {"role": "assistant", "content": response}
                    )


                elif any(word in msg for word in
                         ["predict", "what does", "diagnosis",
                          "result", "outcome"]):
                    response = "Which patient would you like the prediction for?\nPlease enter a patient number (0 to 767)"
                    st.write(response)
                    st.session_state.waiting_for_patient = True
                    st.session_state.pending_intent = "predict"
                    st.session_state.chat_history.append(
                        {"role": "assistant", "content": response}
                    )

                else:
                    response = "I can help you understand the model! Try asking:\n\n"
                    response += "- 'Why did the model predict this?' → SHAP explanation\n"
                    response += "- 'Explain using LIME' → LIME explanation\n"
                    response += "- 'What does the model predict?' → Get prediction\n"
                    response += "- 'Which features are most important overall?' → Global explanation"
                    st.write(response)
                    st.session_state.chat_history.append(
                        {"role": "assistant", "content": response}
                    )