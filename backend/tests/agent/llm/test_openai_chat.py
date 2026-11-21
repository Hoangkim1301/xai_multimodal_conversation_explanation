from langchain_core.messages import AIMessageChunk
from src.agent.llm.openai_chat import ReasoningChatOpenAI
from src.agent.llm.reasoning import text_block, thinking_block


def make_llm():
    return ReasoningChatOpenAI(
        model="served-model", base_url="http://localhost:9/v1", api_key="test"
    )


def response(message):
    return {
        "id": "r1",
        "object": "chat.completion",
        "model": "served-model",
        "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
    }


def chunk(delta):
    return {"choices": [{"index": 0, "delta": delta, "finish_reason": None}]}


def test_non_stream_reasoning_becomes_thinking_block():
    llm = make_llm()
    result = llm._create_chat_result(
        response({"role": "assistant", "content": "51", "reasoning": "17*3 is 51"})
    )
    assert result.generations[0].message.content == [
        thinking_block("17*3 is 51"),
        text_block("51"),
    ]


def test_no_reasoning_keeps_plain_content():  # Review focus 1
    llm = make_llm()
    result = llm._create_chat_result(response({"role": "assistant", "content": "51"}))
    assert result.generations[0].message.content == "51"


def test_stream_chunks_merge_into_one_thinking_block():  # Review focus 2
    llm = make_llm()
    parts = [
        chunk({"role": "assistant", "reasoning": "Simply "}),
        chunk({"reasoning": "", "reasoning_content": "compute."}),
        chunk({"content": "51"}),
    ]
    generations = [llm._convert_chunk_to_generation_chunk(p, AIMessageChunk, None) for p in parts]
    total = generations[0].message
    for generation in generations[1:]:
        total = total + generation.message
    assert total.content == [thinking_block("Simply compute."), text_block("51")]


def test_null_content_chunk_is_empty():  # Review focus 4
    llm = make_llm()
    generation = llm._convert_chunk_to_generation_chunk(
        chunk({"role": "assistant", "content": None}), AIMessageChunk, None
    )
    assert generation.message.content == []


def test_tool_call_chunk_keeps_arguments_with_reasoning():  # Review focus 4
    llm = make_llm()
    delta = {
        "reasoning": "Need a prediction.",
        "tool_calls": [
            {
                "index": 0,
                "id": "c1",
                "type": "function",
                "function": {"name": "get_prediction", "arguments": '{"x": 1}'},
            }
        ],
    }
    generation = llm._convert_chunk_to_generation_chunk(chunk(delta), AIMessageChunk, None)
    assert generation.message.content == [thinking_block("Need a prediction.")]
    assert generation.message.tool_call_chunks[0]["name"] == "get_prediction"
    assert generation.message.tool_call_chunks[0]["args"] == '{"x": 1}'
