import pickle

from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression

from src.model.loader import load_pickle_model


def test_load_pickle_model_deserializes_sklearn_classifier(tmp_path):
    data = load_iris()
    model = LogisticRegression(max_iter=200)
    model.fit(data.data, data.target)

    model_path = tmp_path / "classifier.pkl"
    model_path.write_bytes(pickle.dumps(model))

    loaded_model, model_type = load_pickle_model(model_path)

    assert model_type == "sklearn_classifier"
    assert loaded_model.predict(data.data[:2]).shape == (2,)
