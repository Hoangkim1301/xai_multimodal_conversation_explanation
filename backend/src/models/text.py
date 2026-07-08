"""Importable sklearn text model wrappers for pickle-safe uploads."""

from sklearn.pipeline import Pipeline


class TextClassificationPipeline(Pipeline):
    """Sklearn pipeline subclass that the loader can recognize as text."""

    tokenizer = "sklearn-text-pipeline"

