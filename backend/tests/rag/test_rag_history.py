"""Older search results are stubbed in the model's view; the latest stays whole; state is kept."""

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from src.rag.history import summarise_stale_search_results


def _search(call_id: str, query: str, passages: list[tuple[int, str]], text: str) -> list:
    call = {"id": call_id, "name": "search_documents", "args": {"query": query}}
    artifact = {
        "query": query,
        "mode": "hybrid",
        "passages": [
            {"number": number, "source": source, "chunk_id": f"{source}:{number}"}
            for number, source in passages
        ],
    }
    return [
        AIMessage(content="", tool_calls=[call]),
        ToolMessage(
            content=text,
            tool_call_id=call_id,
            name="search_documents",
            artifact=artifact,
        ),
    ]


def test_all_but_the_latest_search_result_becomes_a_stub_naming_its_files():
    old_text = "Document search (mode: hybrid).\n\n[1] shap.md (chars 0-9)\nSHAP is additive."
    messages = [
        HumanMessage(content="What is SHAP?"),
        *_search("c1", "what is SHAP", [(1, "shap.md")], old_text),
        AIMessage(content="SHAP is additive."),
        HumanMessage(content="And LIME?"),
        *_search("c2", "LIME surrogate", [(1, "lime.pdf"), (2, "lime.pdf")], "LIME text"),
    ]

    view = summarise_stale_search_results(messages)

    stub = view[2]
    assert stub.content == ('[earlier document search for "what is SHAP": passages [1] shap.md]')
    assert stub.tool_call_id == "c1"
    assert view[-1].content == "LIME text"


def test_a_search_that_matched_nothing_is_stubbed_as_no_passages():
    messages = [
        *_search("c1", "quantum", [], "Document search (mode: bm25). No passages matched."),
        *_search("c2", "shap", [(1, "shap.md")], "[1] shap.md ..."),
    ]

    view = summarise_stale_search_results(messages)

    assert view[1].content == '[earlier document search for "quantum": no passages matched]'


def test_one_search_or_none_leaves_the_messages_as_they_are():
    single = [HumanMessage(content="hi"), *_search("c1", "shap", [(1, "a.md")], "text")]

    assert summarise_stale_search_results(single) == single
    assert summarise_stale_search_results([HumanMessage(content="hi")]) == [
        HumanMessage(content="hi")
    ]


def test_other_tool_results_and_failed_searches_are_not_touched():
    other = ToolMessage(content='{"ok": true}', tool_call_id="x", name="get_prediction")
    failed = ToolMessage(
        content="ERROR: document search timed out", tool_call_id="e", name="search_documents"
    )
    messages = [other, failed, *_search("c1", "shap", [(1, "a.md")], "text")]

    view = summarise_stale_search_results(messages)

    assert view[0].content == '{"ok": true}'
    assert view[1].content == "ERROR: document search timed out"


def test_stored_messages_are_not_changed():
    messages = [
        *_search("c1", "old", [(1, "a.md")], "old text"),
        *_search("c2", "new", [(1, "b.md")], "new text"),
    ]
    before = [message.model_copy() for message in messages]

    summarise_stale_search_results(messages)

    assert [m.content for m in messages] == [m.content for m in before]
    assert messages[1].content == "old text"
