"""Fakes for the structured-ingest tests: a counting fake VLM, an in-memory document store and
the sample PDF. The real VLM is only run once, by the opt-in live test.
"""

import re
import threading
import time
from pathlib import Path

from langchain_core.messages import AIMessage

FIXTURE_PDF = Path(__file__).parent / "fixtures" / "structure_sample.pdf"

# What a VLM would return for the four sample pages. Heading levels are deliberately
# inconsistent ("##" for "1", "###" for "2.1") so the normalisation has work to do.
VLM_PAGES = {
    1: (
        "# Structured Sample Paper\n\n"
        "A short paper used to test structure-aware document ingestion.\n\n"
        "## 1 Introduction\n\n"
        "Explanations help users trust a classifier. This paragraph introduces the topic.\n\n"
        "## 2 Method\n\n"
        "### 2.1 Explainers\n\n"
        "SHAP attributes each prediction to its input features using Shapley values.\n\n"
        "DeepLIFT compares activations against a reference input.\n"
    ),
    2: (
        "LIME fits a local linear surrogate around one instance.\n\n"
        "Table 1: Accuracy by model on the sample task.\n\n"
        "| Model | Accuracy |\n"
        "|---|---|\n"
        "| SHAP | 0.91 |\n"
        "| LIME | 0.84 |\n\n"
        "### 2.2 Results\n\n"
        "Results are reported on a held-out split of the sample task.\n"
    ),
    3: (
        "The held-out split has 200 instances.\n\n"
        "Accuracy is the fraction of correct predictions.\n"
    ),
    4: "## 3 Conclusion\n\nExplainers make the model easier to audit.\n",
}


class FakeVlm:
    """Stands in for the chat model. Answers each page from the page number in its prompt.

    ``calls`` counts every request; ``max_in_flight`` records the most requests that were
    running at once, so the concurrency limit can be checked.
    """

    def __init__(self, pages: dict[int, str] | None = None, *, delay_s: float = 0.0) -> None:
        self._pages = dict(VLM_PAGES if pages is None else pages)
        self._delay_s = delay_s
        self._lock = threading.Lock()
        self.calls = 0
        self.in_flight = 0
        self.max_in_flight = 0

    def invoke(self, messages):
        text = messages[0].content[0]["text"]
        page = int(re.search(r"page (\d+) of", text).group(1))
        with self._lock:
            self.calls += 1
            self.in_flight += 1
            self.max_in_flight = max(self.max_in_flight, self.in_flight)
        try:
            if self._delay_s:
                time.sleep(self._delay_s)
            return AIMessage(content=self._pages[page])
        finally:
            with self._lock:
                self.in_flight -= 1


class BrokenVlm:
    """A VLM that always fails, to check the error reaches the caller."""

    def invoke(self, messages):
        raise RuntimeError("endpoint refused the image")
