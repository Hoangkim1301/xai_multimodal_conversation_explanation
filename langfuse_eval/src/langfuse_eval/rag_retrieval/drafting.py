"""LLM drafting of retrieval question candidates, one call per excerpt of a parsed document.

The model sees a window of pages (its markdown, with ``<!-- page N -->`` markers) and returns
questions with verbatim evidence quotes. Nothing it returns is trusted: ``authoring`` checks every
quote and derives the gold spans. The chat client talks to the OpenAI-compatible endpoint of the
repo ``.env`` (``LLM_BASE_URL``, ``LLM_API_KEY``, model ``AGENT_MODEL``), the same endpoint the
agent uses; it never prints the key.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from langfuse_eval.rag_retrieval.authoring import PAGE_MARKER_RE, DocumentText, content_words

PAGES_PER_WINDOW = 12
# Related paper pairs for cross-document questions (first window of each paper).
CROSS_PAIRS: tuple[tuple[str, str], ...] = (
    ("shap.pdf", "lime.pdf"),
    ("lime.pdf", "dice.pdf"),
    ("gradcam.pdf", "integrated_gradients.pdf"),
    ("gefa.pdf", "integrated_gradients.pdf"),
    ("vcece.pdf", "gradcam.pdf"),
    ("vcece.pdf", "dice.pdf"),
    ("simxai.pdf", "shap.pdf"),
    ("simxai.pdf", "lime.pdf"),
    ("sanity_checks.pdf", "gradcam.pdf"),
    ("montavon_review.pdf", "shap.pdf"),
)
REPO_ENV_KEYS = ("LLM_BASE_URL", "LLM_API_KEY", "AGENT_MODEL")
REPO_ENV_FILE = Path(__file__).resolve().parents[3].parent / ".env"
THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_FENCE = re.compile(r"^\s*```[A-Za-z]*\s*\n(.*?)\n?```\s*$", re.DOTALL)
ChatFn = Callable[[list[dict[str, str]]], str]

SINGLE_TASK = """Document: {name} (pages {first}-{last} of {total}).

Excerpt (markdown; "<!-- page N -->" lines mark the pages):
<<<
{text}
>>>

Write exactly these questions about this excerpt:
{plan}

Rules:
- Each question must be self-contained: name the method, dataset or system it is about. Never
  say "the paper", "the excerpt", "this text" or "the document".
- Each question must end with a question mark.
- Evidence quotes are copied EXACTLY, character for character, from the excerpt (same words,
  punctuation and line breaks). Use one to three full sentences, or table rows for a table
  question. Never paraphrase, never add page markers or headings to a quote.
- The question must not copy eight or more consecutive words from its evidence.
- Ask for facts a reader would look up (numbers, conditions, definitions, named steps). Avoid
  trivia that any reader knows without the paper.

Return only a JSON array, no commentary:
[{{"question": "...", "type": "...", "evidence": [{{"quote": "..."}}]}}]
For an "unanswerable" question, "evidence" is [].
"""

# Pass three (unanswerable only). The corpus check rejects a question whose distinctive words
# mostly occur in the corpus, so the drafter must name things the corpus never mentions.
UNANSWERABLE_STRICT = (
    '- {n} of type "unanswerable": a specific question a reader of this paper might ask about a '
    "detail the paper never reports (a dataset, a model, a piece of hardware, a number, an author, "
    "or a comparison with a method it does not discuss). The question must name at least two "
    "specific things, and at least one of them must not occur anywhere in this paper. Do not "
    "build the question from generic words alone (dataset, method, experiment, model, score, GPU). "
    "{suggest}"
    'Use "evidence": [].'
)
# Well-known names a computer-vision or XAI paper might mention. ``absent_entities`` keeps only the
# ones that no corpus document contains, so the offered names are never in the corpus.
ENTITY_POOL: tuple[str, ...] = (
    "Caltech-101",
    "Stanford Cars",
    "Stanford Dogs",
    "Places365",
    "CelebA",
    "Fashion-MNIST",
    "Tiny ImageNet",
    "ImageNet-V2",
    "Oxford Flowers",
    "Caltech-UCSD Birds",
    "Wine Quality",
    "Boston Housing",
    "Pima Diabetes",
    "Kaggle Titanic",
    "UCI Heart Disease",
    "HELOC credit data",
    "Yelp reviews",
    "NVIDIA H100",
    "EfficientNet-B7",
    "DenseNet-121",
    "XGBoost",
    "LightGBM",
    "CatBoost",
    "Vision Transformer",
    "Caltech-256",
    "Oxford-IIIT Pets",
    "Cityscapes",
    "MIMIC-III",
    "Breast Cancer Wisconsin",
    "Bank Marketing",
    "Covertype",
    "Spambase",
    "IMDB reviews",
    "CIFAR-100",
)

PAIR_TASK = """Two excerpts from two different papers.

Excerpt A: {name_a} (pages {first_a}-{last_a}).
<<<
{text_a}
>>>

Excerpt B: {name_b} (pages {first_b}-{last_b}).
<<<
{text_b}
>>>

Write exactly these questions. Each needs one quote from A and one quote from B, and the answer
needs both papers:
{plan}

Rules: the same as for a single excerpt. Quotes are copied exactly, and each evidence item names
its excerpt as "A" or "B".
Return only a JSON array, no commentary:
[{{"question": "...", "type": "cross_document",
  "evidence": [{{"document": "A", "quote": "..."}}, {{"document": "B", "quote": "..."}}]}}]
"""

TYPE_LINES = {
    "factual": '- {n} of type "factual": one passage answers it (one evidence quote).',
    "table": (
        '- {n} of type "table": answered by a markdown table of this excerpt. Write none if the '
        "excerpt has no table. The evidence quote copies the table rows that answer it exactly, "
        "one row per line, each starting with |."
    ),
    "multi_section": (
        '- {n} of type "multi_section": needs two passages from DIFFERENT section headings of this '
        "excerpt; give each passage as its own evidence item."
    ),
    "unanswerable": (
        '- {n} of type "unanswerable": a specific question a reader of this paper might ask, '
        "about a detail the paper does NOT report: a number, a named dataset, hardware, a "
        "comparison with a method this paper never mentions, or a result in another setting. "
        "Use words that do not "
        'appear in this excerpt. Use "evidence": [].'
    ),
}


@dataclass(frozen=True)
class Window:
    document: str  # served file name, e.g. shap.pdf
    first_page: int
    last_page: int
    total_pages: int
    text: str


@dataclass(frozen=True)
class Quotas:
    factual: int = 6
    table: int = 3
    multi_section: int = 3
    unanswerable: int = 4
    unanswerable_strict: bool = False  # pass three: name entities the corpus does not contain
    absent_names: tuple[str, ...] = ()

    def plan(self) -> str:
        lines = []
        for kind in ("factual", "table", "multi_section", "unanswerable"):
            count = getattr(self, kind)
            if not count:
                continue
            if kind == "unanswerable" and self.unanswerable_strict:
                lines.append(self._strict_unanswerable_line())
            else:
                lines.append(TYPE_LINES[kind].format(n=count))
        return "\n".join(lines)

    def _strict_unanswerable_line(self) -> str:
        suggest = ""
        if self.absent_names:
            suggest = (
                "Names that no document of this corpus mentions, for example: "
                f"{', '.join(self.absent_names)}. "
            )
        return UNANSWERABLE_STRICT.format(n=self.unanswerable, suggest=suggest)


PASS_TWO_QUOTAS = Quotas(factual=2, table=3, multi_section=2, unanswerable=4)


def pass_three_quotas(absent_names: Sequence[str], per_window: int = 4) -> Quotas:
    """Unanswerable questions only, with the names that the corpus does not contain offered."""
    return Quotas(
        factual=0,
        table=0,
        multi_section=0,
        unanswerable=per_window,
        unanswerable_strict=True,
        absent_names=tuple(absent_names),
    )


def absent_entities(corpus_text: str, pool: Sequence[str] = ENTITY_POOL) -> tuple[str, ...]:
    """Pool names with no distinctive word in the corpus (same word rule as the key-term check)."""
    corpus_words = content_words(corpus_text)
    absent = []
    for name in pool:
        terms = content_words(name)
        if terms and not terms & corpus_words:
            absent.append(name)
    return tuple(absent)


@dataclass(frozen=True)
class PairQuotas:
    cross_document: int = 3

    def plan(self) -> str:
        return f'- {self.cross_document} of type "cross_document": needs both excerpts to answer.'


PASS_TWO_PAIR_QUOTAS = PairQuotas(cross_document=3)


def windows_for(document: DocumentText, pages_per_window: int = PAGES_PER_WINDOW) -> list[Window]:
    """Consecutive page windows of one document, evenly sized, each carrying its own markers."""
    markers = list(PAGE_MARKER_RE.finditer(document.text))
    if not markers:
        raise ValueError(f"{document.name} has no page markers")
    total = len(markers)
    count = max(1, -(-total // pages_per_window))
    size = -(-total // count)
    windows = []
    for index in range(count):
        first = index * size + 1
        last = min(total, first + size - 1)
        start = markers[first - 1].start()
        end = markers[last].start() if last < total else len(document.text)
        windows.append(Window(document.name, first, last, total, document.text[start:end].strip()))
    return windows


def single_prompt(window: Window, quotas: Quotas) -> list[dict[str, str]]:
    body = SINGLE_TASK.format(
        name=window.document,
        first=window.first_page,
        last=window.last_page,
        total=window.total_pages,
        text=window.text,
        plan=quotas.plan(),
    )
    return [
        {
            "role": "system",
            "content": "You write retrieval evaluation questions. Output JSON only.",
        },
        {"role": "user", "content": body},
    ]


def pair_prompt(a: Window, b: Window, quotas: PairQuotas) -> list[dict[str, str]]:
    body = PAIR_TASK.format(
        name_a=a.document,
        first_a=a.first_page,
        last_a=a.last_page,
        text_a=a.text,
        name_b=b.document,
        first_b=b.first_page,
        last_b=b.last_page,
        text_b=b.text,
        plan=quotas.plan(),
    )
    return [
        {
            "role": "system",
            "content": "You write retrieval evaluation questions. Output JSON only.",
        },
        {"role": "user", "content": body},
    ]


def parse_draft_reply(reply: str) -> list[dict[str, Any]]:
    """The JSON array of one reply. Thinking blocks and code fences are removed first."""
    text = THINK_BLOCK.sub("", reply).strip()
    fence = _FENCE.match(text)
    if fence:
        text = fence.group(1).strip()
    start, end = text.find("["), text.rfind("]")
    if start < 0 or end < start:
        raise ValueError("the reply has no JSON array")
    items = json.loads(text[start : end + 1])
    if not isinstance(items, list) or not all(isinstance(i, dict) for i in items):
        raise ValueError("the JSON is not a list of objects")
    return items


def draft_single(window: Window, quotas: Quotas, chat: ChatFn) -> list[dict[str, Any]]:
    items = parse_draft_reply(chat(single_prompt(window, quotas)))
    drafts = []
    for item in items:
        evidence = [
            {"document": window.document, "quote": str(e.get("quote", ""))}
            for e in item.get("evidence") or []
            if isinstance(e, dict)
        ]
        drafts.append(
            {
                "question": str(item.get("question", "")),
                "type": str(item.get("type", "")),
                "evidence": evidence,
                "window": f"{window.document}:{window.first_page}-{window.last_page}",
            }
        )
    return drafts


def draft_pair(a: Window, b: Window, quotas: PairQuotas, chat: ChatFn) -> list[dict[str, Any]]:
    labels = {"A": a.document, "B": b.document}
    items = parse_draft_reply(chat(pair_prompt(a, b, quotas)))
    drafts = []
    for item in items:
        evidence = [
            {
                "document": labels.get(str(e.get("document", "")).strip(), ""),
                "quote": str(e.get("quote", "")),
            }
            for e in item.get("evidence") or []
            if isinstance(e, dict)
        ]
        drafts.append(
            {
                "question": str(item.get("question", "")),
                "type": "cross_document",
                "evidence": evidence,
                "window": f"{a.document}:{a.first_page}-{a.last_page} + "
                f"{b.document}:{b.first_page}-{b.last_page}",
            }
        )
    return drafts


def draft_all(
    documents: Mapping[str, DocumentText],
    pairs: Sequence[tuple[str, str]],
    *,
    chat: ChatFn,
    quotas: Quotas,
    pair_quotas: PairQuotas,
    pair_pages: int = PAGES_PER_WINDOW,
    workers: int = 4,
    log: Callable[[str], None] = print,
) -> list[dict[str, Any]]:
    """Draft every window and every pair. A failed call is logged and skipped, never fatal."""
    jobs: list[Callable[[], list[dict[str, Any]]]] = [
        _single_job(window, quotas, chat)
        for document in documents.values()
        for window in windows_for(document)
    ]
    for left, right in pairs:
        first = windows_for(documents[left], pair_pages)[0]
        second = windows_for(documents[right], pair_pages)[0]
        jobs.append(_pair_job(first, second, pair_quotas, chat))

    drafts: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = [pool.submit(job) for job in jobs]
        for index, future in enumerate(futures, start=1):
            try:
                batch = future.result()
            except Exception as exc:  # the model call or its JSON failed; the window is skipped
                log(f"draft {index}/{len(jobs)} failed: {type(exc).__name__}: {exc}")
                continue
            log(f"draft {index}/{len(jobs)}: {len(batch)} candidates")
            drafts.extend(batch)
    return drafts


def _single_job(window: Window, quotas: Quotas, chat: ChatFn):
    return lambda: draft_single(window, quotas, chat)


def _pair_job(a: Window, b: Window, quotas: PairQuotas, chat: ChatFn):
    return lambda: draft_pair(a, b, quotas, chat)


def _read_dotenv(path: Path) -> dict[str, str]:
    """Only the three LLM keys are read from the file; everything else in it is ignored."""
    if not path.is_file():
        return {}
    values: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if "=" not in line or line.startswith("#"):
            continue
        key, value = line.split("=", 1)
        if key.strip() in REPO_ENV_KEYS:
            values[key.strip()] = value.strip().strip('"').strip("'")
    return values


class OpenAIChat:
    """Chat completions on the repo's OpenAI-compatible endpoint (``LLM_BASE_URL`` ends in /v1)."""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        max_tokens: int = 6000,
        temperature: float = 0.4,
        timeout_s: float = 900.0,
        reasoning_effort: str = "low",
    ) -> None:
        self._url = base_url.rstrip("/") + "/chat/completions"
        self._headers = {"Authorization": f"Bearer {api_key}"}
        self._model = model
        self._max_tokens = max_tokens
        self._temperature = temperature
        self._timeout = timeout_s
        # Qwen-style models otherwise spend the whole token budget on reasoning and return no text.
        self._reasoning_effort = reasoning_effort

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> OpenAIChat:
        """Environment first, then the repo-root ``.env`` for the three LLM keys (never printed)."""
        merged = dict(_read_dotenv(REPO_ENV_FILE))
        merged.update(env if env is not None else os.environ)
        base = merged.get("LLM_BASE_URL", "").strip()
        model = merged.get("AGENT_MODEL", "").strip()
        key = merged.get("LLM_API_KEY", "").strip()
        if not base or not model:
            raise RuntimeError("LLM_BASE_URL and AGENT_MODEL must be set (repo-root .env)")
        return cls(base_url=base, api_key=key, model=model)

    def __call__(self, messages: list[dict[str, str]]) -> str:
        body = {
            "model": self._model,
            "messages": messages,
            "max_tokens": self._max_tokens,
            "temperature": self._temperature,
            "reasoning_effort": self._reasoning_effort,
        }
        response = httpx.post(self._url, json=body, headers=self._headers, timeout=self._timeout)
        response.raise_for_status()
        return str(response.json()["choices"][0]["message"]["content"] or "")

    @property
    def model(self) -> str:
        return self._model


def closed_book_check(chat: ChatFn) -> Callable[[str], str]:
    """A function that answers a question without any document (for the trivial-question check)."""

    def ask(question: str) -> str:
        return chat(
            [
                {
                    "role": "system",
                    "content": "Answer from general knowledge only. You have no document.",
                },
                {
                    "role": "user",
                    "content": (
                        f"Question: {question}\n\nIf you can answer it confidently from general "
                        "knowledge in one or two sentences, do so. If the answer needs a specific "
                        "paper, dataset or document, reply with exactly CANNOT."
                    ),
                },
            ]
        )

    return ask
