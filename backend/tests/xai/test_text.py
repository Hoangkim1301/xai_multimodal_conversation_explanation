"""Unit tests for src.xai.text — LIME + attention-weight extraction."""

import importlib.util
from unittest.mock import MagicMock

import numpy as np
import pytest
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.xai.text import TextExplainer


# ---------------------------------------------------------------------------
# Module-level skip flag
# ---------------------------------------------------------------------------

transformers_available = importlib.util.find_spec("transformers") is not None


# Lazy loading - avoid 30s import cost during test discovery
_hf_pipe = None
_hf_tok = None
_hf_usable = None


def _ensure_hf_loaded():
    global _hf_pipe, _hf_tok, _hf_usable
    if _hf_usable is None:
        try:
            from transformers import AutoTokenizer, pipeline as hf_pipeline_fn

            _hf_pipe = hf_pipeline_fn(
                "text-classification",
                model="distilbert-base-uncased-finetuned-sst-2-english",
            )
            _hf_tok = AutoTokenizer.from_pretrained(
                "distilbert-base-uncased-finetuned-sst-2-english"
            )
            _hf_usable = True
        except Exception:
            _hf_usable = False
    return _hf_usable

@pytest.fixture
def synthetic_texts():
    """Generate tiny synthetic corpus for training."""
    texts = [
        "this movie was great wonderful excellent",
        "amazing film loved it very much",
        "fantastic acting brilliant performance",
        "terrible movie awful boring waste of time",
        "horrible film worst ever seen",
        "disappointing boring and dull",
        "good movie but not great",
        "bad acting ruined the film",
        "decent film could be better",
        "average movie nothing special",
    ]
    labels = [1, 1, 1, 0, 0, 0, 1, 0, 0, 0]
    return texts, labels


@pytest.fixture
def pipeline_clf(synthetic_texts):
    """Train a tiny sklearn pipeline on synthetic data."""
    texts, labels = synthetic_texts
    pipe = Pipeline(
        [
            ("vec", CountVectorizer()),
            ("clf", LogisticRegression(max_iter=1000)),
        ],
    )
    pipe.fit(texts, labels)
    return pipe


@pytest.fixture
def explainer():
    return TextExplainer()


@pytest.fixture(scope="session")
def hf_pipeline():
    """Hugging Face pipeline for sentiment classification (session-scoped)."""
    _ensure_hf_loaded()
    return _hf_pipe


@pytest.fixture(scope="session")
def hf_tokenizer():
    """Hugging Face tokenizer for sentiment classification."""
    _ensure_hf_loaded()
    return _hf_tok


# ---------------------------------------------------------------------------
# LIME explain
# ---------------------------------------------------------------------------


class TestLimeExplain:

    def test_lime_returns_required_keys(self, explainer, pipeline_clf):
        """LIME explain returns tokens, weights, highlighted_text, predicted_label."""
        text = "this movie was great wonderful"
        result = explainer.explain(pipeline_clf, text, method="lime", n_samples=50)

        assert "error" not in result, f"Unexpected error: {result.get('error')}"
        assert result["method"] == "lime"
        assert "tokens" in result
        assert "weights" in result
        assert "highlighted_text" in result
        assert "predicted_label" in result
        assert len(result["tokens"]) > 0
        assert len(result["weights"]) == len(result["tokens"])

    def test_lime_weights_are_floats(self, explainer, pipeline_clf):
        """Weights are rounded floats, not numpy types."""
        text = "this movie was great wonderful"
        result = explainer.explain(pipeline_clf, text, method="lime", n_samples=50)

        assert "error" not in result
        for w in result["weights"]:
            assert isinstance(w, float)

    def test_lime_predicted_label_is_valid(self, explainer, pipeline_clf):
        """Predicted label matches model classes."""
        text = "this movie was great wonderful excellent amazing"
        result = explainer.explain(pipeline_clf, text, method="lime", n_samples=50)

        assert "error" not in result
        assert result["predicted_label"] in {"0", "1"}

    def test_lime_highlighted_text_contains_weights(self, explainer, pipeline_clf):
        """Highlighted text contains annotated tokens with bracketed weights."""
        text = "this movie was great wonderful"
        result = explainer.explain(pipeline_clf, text, method="lime", n_samples=50)

        assert "error" not in result
        highlighted = result["highlighted_text"]
        # At least some tokens should have [weight] annotation
        assert "[" in highlighted and "]" in highlighted

    def test_lime_with_target_class(self, explainer, pipeline_clf):
        """Passing target_class uses that class for explanation."""
        text = "this movie was great wonderful"
        result = explainer.explain(
            pipeline_clf, text, method="lime", target_class=1, n_samples=50
        )

        assert "error" not in result, f"Unexpected error: {result.get('error')}"
        assert result["predicted_class_index"] == 1

    def test_lime_with_target_class_1(self, explainer, pipeline_clf):
        """Passing target_class=1 uses class 1."""
        text = "this movie was great wonderful"
        result = explainer.explain(
            pipeline_clf, text, method="lime", target_class=1, n_samples=50
        )

        assert "error" not in result, f"Error: {result.get('error')}"
        assert result["predicted_class_index"] == 1

    def test_lime_auto_with_sklearn_pipeline(self, explainer, pipeline_clf):
        """method='auto' with sklearn pipeline falls through to LIME."""
        text = "this movie was great wonderful"
        result = explainer.explain(pipeline_clf, text, method="auto", n_samples=50)

        assert "error" not in result, f"Unexpected error: {result.get('error')}"
        assert result["method"] == "lime"

    def test_lime_with_small_n_samples(self, explainer, pipeline_clf):
        """LIME works with a small number of samples."""
        text = "this movie was great"
        result = explainer.explain(
            pipeline_clf, text, method="lime", n_samples=50
        )

        assert "error" not in result
        assert "tokens" in result

    def test_lime_list_input_single_string(self, explainer, pipeline_clf):
        """Passing a list with one string should work (uses instance[0])."""
        text = "this movie was great"
        result = explainer.explain(pipeline_clf, [text], method="lime", n_samples=50)

        assert "error" not in result
        assert len(result["tokens"]) > 0

    def test_lime_special_characters(self, explainer, pipeline_clf):
        """LIME handles text with special characters."""
        text = "this movie!!! wow... great?? yes!!"
        result = explainer.explain(pipeline_clf, text, method="lime", n_samples=50)

        assert "error" not in result, f"Special char error: {result.get('error')}"

    def test_lime_very_long_string(self, explainer, pipeline_clf):
        """LIME handles very long text without crashing."""
        text = "good " * 500
        result = explainer.explain(pipeline_clf, text, method="lime", n_samples=50)

        assert "error" not in result, f"Long string error: {result.get('error')}"


# ---------------------------------------------------------------------------
# Input validation / error handling
# ---------------------------------------------------------------------------


class TestExplainErrors:

    def test_empty_string(self, explainer, pipeline_clf):
        """Empty string returns error dict."""
        result = explainer.explain(pipeline_clf, "", method="lime")

        assert "error" in result
        assert result["method"] == "lime"

    def test_whitespace_only_string(self, explainer, pipeline_clf):
        """Whitespace-only string returns error dict."""
        result = explainer.explain(pipeline_clf, "   \t\n  ", method="lime")

        assert "error" in result

    def test_none_input(self, explainer, pipeline_clf):
        """None input returns error dict."""
        result = explainer.explain(pipeline_clf, None, method="lime")

        assert "error" in result

    def test_empty_list_input(self, explainer, pipeline_clf):
        """Empty list returns error dict."""
        result = explainer.explain(pipeline_clf, [], method="lime")

        assert "error" in result
        assert "Empty" in result["error"] or "empty" in result["error"]

    def test_non_string_not_list(self, explainer, pipeline_clf):
        """Integer input returns error dict."""
        result = explainer.explain(pipeline_clf, 42, method="lime")

        assert "error" in result

    def test_explain_exception_captured(self, explainer):
        """Non-callable model produces error dict instead of raising."""
        result = explainer.explain(42, "hello", method="lime")

        assert "error" in result


# ---------------------------------------------------------------------------
# Global explain
# ---------------------------------------------------------------------------


class TestGlobalExplain:

    def test_global_explain_returns_top_tokens(self, explainer, pipeline_clf, synthetic_texts):
        """global_explain returns aggregated top_tokens and sample_count."""
        texts, _ = synthetic_texts
        result = explainer.global_explain(
            pipeline_clf, texts, method="lime", n_samples=10
        )

        assert "error" not in result, f"Error: {result.get('error')}"
        assert "top_tokens" in result
        assert "sample_count" in result
        assert result["sample_count"] > 0
        assert len(result["top_tokens"]) > 0
        assert result["method"] == "lime_global"
        assert "mean absolute attribution weight" in result["weight_interpretation"]

    def test_global_explain_top_tokens_structure(self, explainer, pipeline_clf, synthetic_texts):
        """Each top_token entry identifies its token, target class, and weight."""
        texts, _ = synthetic_texts
        result = explainer.global_explain(
            pipeline_clf, texts, method="lime", n_samples=5
        )

        assert "error" not in result
        assert len({entry["token"] for entry in result["top_tokens"]}) == len(
            result["top_tokens"]
        )
        for entry in result["top_tokens"]:
            assert "token" in entry
            assert "target_class" in entry
            assert entry["target_class"] in {str(label) for label in pipeline_clf.classes_}
            assert "mean_abs_weight" in entry
            assert isinstance(entry["mean_abs_weight"], float)
            assert entry["mean_abs_weight"] >= 0

    def test_global_explain_sorted_by_weight(self, explainer, pipeline_clf, synthetic_texts):
        """top_tokens are sorted by mean_abs_weight descending."""
        texts, _ = synthetic_texts
        result = explainer.global_explain(
            pipeline_clf, texts, method="lime", n_samples=5
        )

        assert "error" not in result
        weights = [e["mean_abs_weight"] for e in result["top_tokens"]]
        assert weights == sorted(weights, reverse=True)

    def test_global_explain_no_training_data(self, explainer, pipeline_clf):
        """global_explain with None training_data returns error."""
        result = explainer.global_explain(pipeline_clf, None, method="lime")

        assert "error" in result

    def test_global_explain_empty_corpus(self, explainer, pipeline_clf):
        """global_explain with empty list returns error or handles gracefully."""
        result = explainer.global_explain(pipeline_clf, [], method="lime")

        assert "error" in result

    def test_global_explain_single_string(self, explainer, pipeline_clf):
        """global_explain accepts a single string as training_data."""
        result = explainer.global_explain(
            pipeline_clf, "this movie was great", method="lime", n_samples=5
        )

        assert "error" not in result, f"Error with single string: {result.get('error')}"
        assert result["sample_count"] >= 1


# ---------------------------------------------------------------------------
# Attention explain (conditional on transformers)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not transformers_available, reason="transformers not installed")
class TestAttentionExplain:

    def test_attention_returns_required_keys(self, explainer, hf_pipeline, hf_tokenizer):
        """Attention explain returns tokens, weights, highlighted_text."""
        if not _ensure_hf_loaded():
            pytest.skip("HF models not available (network)")
        text = "this movie was great wonderful"
        result = explainer.explain(
            hf_pipeline, text, method="attention", tokenizer=hf_tokenizer
        )

        assert "error" not in result, f"Error: {result.get('error')}"
        assert result["method"] == "attention"
        assert "tokens" in result
        assert "weights" in result
        assert "highlighted_text" in result
        assert "predicted_label" in result

    def test_attention_weights_sum_approximately_one(self, explainer, hf_pipeline, hf_tokenizer):
        """Attention weights (after normalization) sum to ~1."""
        if not _ensure_hf_loaded():
            pytest.skip("HF models not available (network)")
        text = "this movie was great"
        result = explainer.explain(
            hf_pipeline, text, method="attention", tokenizer=hf_tokenizer
        )

        assert "error" not in result
        weight_sum = sum(result["weights"])
        # After masking + normalization, should be close to 1
        assert 0.5 < weight_sum < 1.5, f"Weight sum {weight_sum} not near 1"

    def test_attention_auto_with_hf_pipeline(self, explainer, hf_pipeline, hf_tokenizer):
        """method='auto' with HF pipeline uses attention."""
        if not _ensure_hf_loaded():
            pytest.skip("HF models not available (network)")
        text = "this movie was great"
        result = explainer.explain(
            hf_pipeline, text, method="auto", tokenizer=hf_tokenizer
        )

        assert result["method"] == "attention"

    def test_attention_predicted_label(self, explainer, hf_pipeline, hf_tokenizer):
        """Attention returns a valid predicted label."""
        if not _ensure_hf_loaded():
            pytest.skip("HF models not available (network)")
        result = explainer.explain(
            hf_pipeline, "this movie is absolutely wonderful", method="attention", tokenizer=hf_tokenizer
        )

        assert "error" not in result
        assert "predicted_label" in result
        assert isinstance(result["predicted_label"], str)

    def test_attention_highlighted_text(self, explainer, hf_pipeline, hf_tokenizer):
        """Attention highlighted text contains bracketed weights."""
        if not _ensure_hf_loaded():
            pytest.skip("HF models not available (network)")
        result = explainer.explain(
            hf_pipeline, "great movie", method="attention", tokenizer=hf_tokenizer
        )

        assert "error" not in result
        assert "[" in result["highlighted_text"]


@pytest.mark.skipif(not transformers_available, reason="transformers not installed")
class TestAttentionErrors:

    def test_attention_missing_tokenizer(self, explainer):
        """Attention without tokenizer returns descriptive error."""
        result = explainer._attention_explain(
            MagicMock(), "hello world", target_class=None, tokenizer=None
        )

        assert "error" in result
        assert "tokenizer" in result["error"].lower()


# ---------------------------------------------------------------------------
# Utility methods
# ---------------------------------------------------------------------------


class TestBuildPredictFn:

    def test_sklearn_pipeline_returns_callable(self, explainer, pipeline_clf):
        """_build_predict_fn with sklearn Pipeline returns callable."""
        fn = explainer._build_predict_fn(pipeline_clf)
        assert callable(fn)

        proba = fn(["great movie", "terrible film"])
        assert proba.ndim == 2
        assert proba.shape[0] == 2

    def test_callable_returns_wrapped_fn(self, explainer):
        """_build_predict_fn with raw callable returns wrapped function."""
        def model(texts):
            return [[0.9, 0.1], [0.2, 0.8]]

        fn = explainer._build_predict_fn(model)
        assert callable(fn)
        result = fn(["a", "b"])
        assert result.shape == (2, 2)

    def test_callable_numpy_output(self, explainer):
        """_build_predict_fn handles numpy array output from callable."""
        def model(texts):
            return np.array([[0.7, 0.3]])

        fn = explainer._build_predict_fn(model)
        result = fn(["a"])
        assert isinstance(result, np.ndarray)

    def test_unsupported_model_returns_none(self, explainer):
        """_build_predict_fn with non-callable returns None."""
        result = explainer._build_predict_fn("not_a_model")
        assert result is None


class TestIsTransformerModel:

    def test_sklearn_pipeline_not_transformer(self, explainer, pipeline_clf):
        """_is_transformer_model returns False for sklearn Pipeline."""
        assert explainer._is_transformer_model(pipeline_clf) is False

    def test_string_not_transformer(self, explainer):
        assert explainer._is_transformer_model("hello") is False

    def test_dict_not_transformer(self, explainer):
        assert explainer._is_transformer_model({"a": 1}) is False

    def test_hf_pipeline_is_transformer(self, explainer, hf_pipeline):
        """_is_transformer_model returns True for HF Pipeline."""
        if not _ensure_hf_loaded():
            pytest.skip("HF models not available (network)")
        assert explainer._is_transformer_model(hf_pipeline) is True


class TestParseLimeWeights:

    def test_basic_parse(self, explainer):
        """_parse_lime_weights splits tuples into aligned lists."""
        raw = [("great", 0.5), ("movie", 0.3), ("bad", -0.4)]
        tokens, weights = explainer._parse_lime_weights(raw)

        assert tokens == ["great", "movie", "bad"]
        assert weights == [0.5, 0.3, -0.4]

    def test_empty_list(self, explainer):
        tokens, weights = explainer._parse_lime_weights([])
        assert tokens == []
        assert weights == []

    def test_skips_malformed_entries(self, explainer):
        """Non-tuple or wrong-length entries are skipped."""
        raw = [("good", 0.5), "bad_entry", (123, -0.1)]
        tokens, weights = explainer._parse_lime_weights(raw)

        assert tokens == ["good", "123"]
        assert weights == [0.5, -0.1]

    def test_weights_converted_to_float(self, explainer):
        """Integer weights are converted to float."""
        raw = [("a", 1), ("b", 0)]
        tokens, weights = explainer._parse_lime_weights(raw)
        assert all(isinstance(w, float) for w in weights)


class TestNormalizeCorpus:

    def test_list_of_strings(self, explainer):
        """List of strings returned as-is (filtered)."""
        result = explainer._normalize_corpus(["a", "b", "c"])
        assert result == ["a", "b", "c"]

    def test_single_string(self, explainer):
        """Single string wrapped in list."""
        result = explainer._normalize_corpus("hello world")
        assert result == ["hello world"]

    def test_non_iterable_returns_empty(self, explainer):
        """Non-iterable returns empty list."""
        result = explainer._normalize_corpus(42)
        assert result == []

    def test_mixed_types_filtered(self, explainer):
        """Non-string elements in list are filtered out."""
        result = explainer._normalize_corpus(["a", 123, "b", None])
        assert result == ["a", "b"]

    def test_empty_list(self, explainer):
        result = explainer._normalize_corpus([])
        assert result == []

    def test_list_with_empty_strings(self, explainer):
        """Empty strings are kept (filter happens at explain level)."""
        result = explainer._normalize_corpus(["a", "", "b"])
        assert "" in result


class TestFormatLabel:

    def test_model_with_classes(self, explainer):
        """_format_label resolves index to class name."""
        mock_model = MagicMock()
        mock_model.classes_ = ["negative", "positive"]
        label = explainer._format_label(mock_model, 1)
        assert label == "positive"

    def test_model_no_classes(self, explainer):
        """_format_label falls back to class_N."""
        mock_model = MagicMock(spec=[])
        label = explainer._format_label(mock_model, 3)
        assert label == "class_3"

    def test_out_of_range_index(self, explainer):
        """Out-of-range index falls back to class_N."""
        mock_model = MagicMock()
        mock_model.classes_ = ["a", "b"]
        label = explainer._format_label(mock_model, 5)
        assert label == "class_5"

    def test_negative_index(self, explainer):
        """Negative index falls back to class_N."""
        mock_model = MagicMock()
        mock_model.classes_ = ["a", "b"]
        label = explainer._format_label(mock_model, -1)
        assert label == "class_-1"


class TestBuildHighlightedText:

    def test_basic_highlighting(self, explainer):
        """Tokens with weights get bracketed annotations."""
        text = "great movie"
        result = explainer._build_highlighted_text(
            text, ["great", "movie"], [0.5, 0.3]
        )
        assert "great" in result
        assert "[" in result

    def test_empty_tokens_returns_original(self, explainer):
        """Empty tokens list returns original text."""
        text = "hello world"
        result = explainer._build_highlighted_text(text, [], [])
        assert result == text

    def test_partial_token_match(self, explainer):
        """Only matched tokens get annotated."""
        text = "great movie not matched"
        result = explainer._build_highlighted_text(
            text, ["great"], [0.5]
        )
        assert "great[0.500]" in result
        assert "movie" in result  # unannotated

    def test_unmatched_word_unchanged(self, explainer):
        """Words not in lookup appear unchanged."""
        text = "hello world"
        result = explainer._build_highlighted_text(text, [], [])
        assert result == "hello world"


class TestBuildHighlightedTokens:

    def test_aligned_tokens_weights(self, explainer):
        """Aligned tokens and weights produce bracketed output."""
        result = explainer._build_highlighted_tokens(
            ["great", "[UNK]"], np.array([0.5, 0.3])
        )
        assert "great[0.500]" in result
        assert "[UNK][0.300]" in result

    def test_mismatched_length(self, explainer):
        """Mismatched lengths return plain tokens."""
        result = explainer._build_highlighted_tokens(
            ["a", "b"], np.array([0.5])
        )
        assert result == "a b"


class TestCoerceTo2D:

    def test_1d_numpy_array(self, explainer):
        """1D numpy array converted to column-vector list."""
        result = explainer._coerce_to_2d(np.array([0.9, 0.1]))
        assert result == [[0.9], [0.1]]

    def test_2d_numpy_array(self, explainer):
        """2D numpy array returned as list."""
        result = explainer._coerce_to_2d(np.array([[0.9, 0.1]]))
        assert isinstance(result, list)
        assert len(result) == 1

    def test_empty_list(self, explainer):
        result = explainer._coerce_to_2d([])
        assert result == [[0.0]]

    def test_flat_list(self, explainer):
        result = explainer._coerce_to_2d([0.9, 0.1])
        assert result == [[0.9], [0.1]]

    def test_nested_list(self, explainer):
        result = explainer._coerce_to_2d([[0.9, 0.1], [0.2, 0.8]])
        assert result == [[0.9, 0.1], [0.2, 0.8]]

    def test_scalar_fallback(self, explainer):
        result = explainer._coerce_to_2d(42)
        assert result == [[0.0]]


class TestAlignHfOutputs:

    def test_basic_alignment(self, explainer):
        """HF outputs converted to 2D probability matrix."""
        outputs = [
            [{"label": "LABEL_0", "score": 0.2, "index": 0},
             {"label": "LABEL_1", "score": 0.8, "index": 1}],
            [{"label": "LABEL_0", "score": 0.7, "score": 0.7, "index": 0},
             {"label": "LABEL_1", "score": 0.3, "index": 1}],
        ]
        result = explainer._align_hf_outputs(outputs, 2)
        assert result.shape == (2, 2)
        pytest.approx(result[0, 1], 0.8)
        pytest.approx(result[1, 0], 0.7)

    def test_out_of_range_index_ignored(self, explainer):
        """Indices outside 0..n_classes are ignored."""
        outputs = [[{"index": 5, "score": 0.9}]]
        result = explainer._align_hf_outputs(outputs, 2)
        assert result.shape == (1, 2)
        assert result[0, 0] == 0.0
        assert result[0, 1] == 0.0


class TestResolveClassNames:

    def test_sklearn_classes(self, explainer, pipeline_clf):
        """_resolve_class_names works for sklearn pipeline."""
        names = explainer._resolve_class_names(pipeline_clf)
        assert names is not None
        assert set(names) == {"0", "1"}

    def test_no_classes_attribute(self, explainer):
        """Returns None when model has no classes_."""
        names = explainer._resolve_class_names(MagicMock(spec=[]))
        assert names is None
