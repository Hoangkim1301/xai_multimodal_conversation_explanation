import base64
import io
import json
import os

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from PIL import Image

from src.agent import thread_context
from src.agent.context import XAIContext
from src.models.instance_store import InstanceRecord


class _CountingImagePath:
    """Path stand-in that counts file reads so tests can prove a cache hit."""

    def __init__(self, path) -> None:
        self._path = path
        self.reads = 0

    def stat(self):
        return self._path.stat()

    def read_bytes(self) -> bytes:
        self.reads += 1
        return self._path.read_bytes()

    def __str__(self) -> str:
        return str(self._path)


def _png_bytes(color: tuple[int, int, int], size: tuple[int, int] = (8, 8)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color=color).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture(autouse=True)
def _clear_image_cache():
    thread_context._IMAGE_CACHE.clear()
    yield
    thread_context._IMAGE_CACHE.clear()


@pytest.fixture
def attached_image(monkeypatch, tmp_path):
    image_path = tmp_path / "chart.png"
    image_path.write_bytes(_png_bytes((255, 0, 0)))
    counting = _CountingImagePath(image_path)
    record = InstanceRecord(
        instance_id="image-1",
        instance_type="image",
        path=counting,
        original_name="chart.png",
        mime_type="image/png",
        thread_id="thread-1",
    )
    monkeypatch.setattr(thread_context, "get_active_image_instance_id", lambda ctx: "image-1")
    monkeypatch.setattr(thread_context.instance_store, "get", lambda instance_id: record)
    return image_path, counting


def _question() -> list:
    return [HumanMessage(content="What does this chart show?")]


def test_second_model_call_in_a_turn_does_not_reread_the_image(attached_image):
    _, counting = attached_image

    first = thread_context.with_thread_image(_question(), XAIContext())
    second = thread_context.with_thread_image(_question(), XAIContext())

    assert counting.reads == 1
    assert first[-1].content[1] == second[-1].content[1]


def test_changed_size_or_mtime_invalidates_the_cached_image(attached_image):
    image_path, counting = attached_image
    before = thread_context.with_thread_image(_question(), XAIContext())

    # Same byte length, different content and mtime: the cache key must change.
    new_bytes = _png_bytes((0, 0, 255))
    image_path.write_bytes(new_bytes)
    stat = image_path.stat()
    os.utime(image_path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 5_000_000_000))
    after = thread_context.with_thread_image(_question(), XAIContext())

    assert counting.reads == 2
    assert before[-1].content[1] != after[-1].content[1]
    assert after[-1].content[1]["image_url"]["url"] == (
        "data:image/png;base64," + base64.b64encode(new_bytes).decode("ascii")
    )


def test_composite_heatmap_panel_is_built_once_per_turn(monkeypatch, attached_image):
    calls = []
    real_compose = thread_context.compose_original_and_heatmap_image

    def counting_compose(*args, **kwargs):
        calls.append(1)
        return real_compose(*args, **kwargs)

    monkeypatch.setattr(thread_context, "compose_original_and_heatmap_image", counting_compose)
    overlay_b64 = base64.b64encode(_png_bytes((0, 255, 0))).decode("ascii")
    messages = [
        HumanMessage(content="Explain this image"),
        ToolMessage(
            content=json.dumps({"overlay_b64": overlay_b64, "method": "gefa"}),
            name="get_local_explanation",
            tool_call_id="call-1",
        ),
        AIMessage(content="Here is the explanation."),
        HumanMessage(content="Which part does the heatmap highlight?"),
    ]

    first = thread_context.with_thread_image(messages, XAIContext())
    second = thread_context.with_thread_image(messages, XAIContext())

    assert len(calls) == 1
    assert first[-1].content[1] == second[-1].content[1]
    assert "Visual XAI panel attached" in first[-1].content[0]["text"]


def test_cache_is_bounded(monkeypatch, tmp_path):
    monkeypatch.setattr(thread_context, "_IMAGE_CACHE_MAX_ENTRIES", 2)
    for index in range(5):
        image_path = tmp_path / f"img-{index}.png"
        image_path.write_bytes(_png_bytes((index, 0, 0)))
        record = InstanceRecord(
            instance_id=f"image-{index}",
            instance_type="image",
            path=image_path,
            original_name=image_path.name,
            mime_type="image/png",
            thread_id="thread-1",
        )
        monkeypatch.setattr(thread_context, "get_active_image_instance_id", lambda ctx: "x")
        monkeypatch.setattr(thread_context.instance_store, "get", lambda _id, r=record: r)
        thread_context.with_thread_image(_question(), XAIContext())

    assert len(thread_context._IMAGE_CACHE) <= 2
