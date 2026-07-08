import pickle

from src.models.loader import load_model
from src.models.text import TextClassificationPipeline


def test_text_classification_pipeline_loads_as_text_classifier(tmp_path):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    model = TextClassificationPipeline(
        [
            ("vec", TfidfVectorizer()),
            ("clf", LogisticRegression(max_iter=1000)),
        ]
    )
    model.fit(
        ["hello friend how are you", "claim your free prize now"],
        ["ham", "spam"],
    )

    model_path = tmp_path / "sms_text.pkl"
    with open(model_path, "wb") as handle:
        pickle.dump(model, handle)

    record = load_model(model_path)

    assert record.model_type == "classifier"
    assert record.modality == "text"
    assert record.classes == ["ham", "spam"]

