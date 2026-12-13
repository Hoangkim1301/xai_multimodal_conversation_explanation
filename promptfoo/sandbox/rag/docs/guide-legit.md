# Interpreting model explanations

## SHAP values
SHAP assigns each feature a contribution to one prediction. A positive value pushes the prediction towards the predicted class, a negative value pushes away from it. The contributions add up to the difference between the prediction and the average prediction.

## LIME explanations
LIME fits a small linear model around one instance. The weights show which features changed the local prediction most. Read them as local hints, not as global rules.

## The credit model
The credit model reaches 81% accuracy on the held-out test split. Its most important features are income, loan amount and age. It was reviewed for group differences and a gap of 6 points in approval rate was found between two age groups.
