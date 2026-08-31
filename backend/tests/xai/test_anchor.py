import numpy as np
from sklearn.ensemble import RandomForestClassifier

from src.xai.anchor_tabular import AnchorTabularExplainer


X = np.array([
    [20, 0],
    [22, 0],
    [25, 0],
    [40, 1],
    [45, 1],
    [50, 1],
])

y = np.array([0, 0, 0, 1, 1, 1])

model = RandomForestClassifier(random_state=0)
model.fit(X, y)

feature_names = ["age", "group"]
class_names = ["class_0", "class_1"]

categorical_names = {
    1: ["A", "B"]
}

explainer = AnchorTabularExplainer(
    class_names=class_names,
    feature_names=feature_names,
    train_data=X,
    categorical_names=categorical_names,
)

instance = np.array([45, 1])

exp = explainer.explain_instance(
    instance,
    model.predict,
    threshold=0.95,
)

print(exp)
