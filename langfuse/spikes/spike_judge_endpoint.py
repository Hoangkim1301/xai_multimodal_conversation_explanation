"""Throwaway spike: what does the judge endpoint support?

Reads JUDGE_BASE_URL, JUDGE_MODEL, EMBEDDING_MODEL and (optionally) JUDGE_API_KEY from the
environment; nothing is hardcoded. Prints PASS or FAIL for four capabilities:
chat, structured output (json_schema), tool calling, embeddings.

    python langfuse/spikes/spike_judge_endpoint.py
"""

import json
import os

from openai import OpenAI

VERDICT_SCHEMA = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": ["pass", "fail", "unknown"]},
        "reason": {"type": "string"},
    },
    "required": ["verdict", "reason"],
    "additionalProperties": False,
}

MESSAGES = [
    {"role": "system", "content": "You grade answers. Reply with a verdict and a reason."},
    {"role": "user", "content": "Question: 2+2? Answer: 4. Is the answer correct?"},
]


def check(name: str, function) -> None:
    try:
        detail = function()
        print(f"PASS  {name}: {detail}")
    except Exception as error:
        print(f"FAIL  {name}: {type(error).__name__}: {error}")


def main() -> None:
    client = OpenAI(
        base_url=os.environ["JUDGE_BASE_URL"],
        api_key=os.environ.get("JUDGE_API_KEY") or "not-needed",
    )
    model = os.environ["JUDGE_MODEL"]
    embedding_model = os.environ["EMBEDDING_MODEL"]

    def chat() -> str:
        response = client.chat.completions.create(model=model, messages=MESSAGES, temperature=0)
        return repr((response.choices[0].message.content or "")[:80])

    def structured() -> str:
        response = client.chat.completions.create(
            model=model,
            messages=MESSAGES,
            temperature=0,
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "verdict", "schema": VERDICT_SCHEMA, "strict": True},
            },
        )
        parsed = json.loads(response.choices[0].message.content or "")
        assert parsed["verdict"] in {"pass", "fail", "unknown"}
        return str(parsed)

    def tool_calling() -> str:
        response = client.chat.completions.create(
            model=model,
            messages=MESSAGES,
            temperature=0,
            tools=[
                {
                    "type": "function",
                    "function": {
                        "name": "record_verdict",
                        "description": "Record the grading verdict.",
                        "parameters": VERDICT_SCHEMA,
                    },
                }
            ],
            tool_choice={"type": "function", "function": {"name": "record_verdict"}},
        )
        calls = response.choices[0].message.tool_calls or []
        assert calls, "the model returned no tool call"
        return calls[0].function.arguments

    def embeddings() -> str:
        response = client.embeddings.create(model=embedding_model, input=["hello", "bonjour"])
        sizes = [len(item.embedding) for item in response.data]
        assert len(sizes) == 2 and sizes[0] == sizes[1] > 0
        return f"vector size {sizes[0]}"

    check("chat", chat)
    check("structured output (json_schema)", structured)
    check("tool calling (forced function)", tool_calling)
    check(f"embeddings ({embedding_model})", embeddings)


if __name__ == "__main__":
    main()
