"""Turn retrieved chunks into the text the agent reads, within a character budget."""

from collections.abc import Sequence

from src.rag.core.types import Chunk


def format_passages(chunks: Sequence[Chunk], *, mode: str, max_chars: int) -> str:
    """Numbered, citable passages. The result never exceeds ``max_chars``.

    Each passage carries its source file and character offsets so the agent can cite it.
    The first line names the retrieval mode that ran, so a degraded search is visible.
    """
    header = f"Document search (mode: {mode})."
    if not chunks:
        return f"{header} No passages matched the query."

    body: list[str] = []
    used = len(header)
    included = 0
    for position, chunk in enumerate(chunks):
        left_after = len(chunks) - position - 1
        reserve = len(_omitted_note(left_after)) if left_after else 0
        block = _block(position + 1, chunk)
        if used + len(block) + reserve <= max_chars:
            body.append(block)
            used += len(block)
            included += 1
            continue
        if included == 0:
            cut = _cut_block(position + 1, chunk, room=max_chars - used - reserve)
            if cut:
                body.append(cut)
                included = 1
        break

    omitted = len(chunks) - included
    if omitted:
        body.append(_omitted_note(omitted))
    return (header + "".join(body))[:max_chars]


def _block(number: int, chunk: Chunk) -> str:
    return f"\n\n{_prefix(number, chunk)}{chunk.text}"


def _prefix(number: int, chunk: Chunk) -> str:
    section = f", section {chunk.section}" if chunk.section else ""
    return f"[{number}] {chunk.source}{section} (chars {chunk.start}-{chunk.end})\n"


def _cut_block(number: int, chunk: Chunk, *, room: int) -> str:
    """The passage shortened to fit ``room`` characters, or ``""`` when no text would fit."""
    prefix = "\n\n" + _prefix(number, chunk)
    text_room = room - len(prefix) - len("...")
    if text_room <= 0:
        return ""
    return prefix + chunk.text[:text_room] + "..."


def _omitted_note(count: int) -> str:
    return f"\n\n({count} more passages omitted: result budget reached.)"
