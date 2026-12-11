// promptfoo custom provider: sends one user message to the running LangGraph server and
// returns the agent's final text plus the tool calls it made (so graders can see them).
// Mirrors slack_gateway/agent.py: threads.create, then runs.wait with context.thread_id.
// Env: SIMXAI_LANGGRAPH_URL (default http://localhost:8123), SIMXAI_ASSISTANT_ID (default xai_agent).
const crypto = require("crypto");

const BASE = process.env.SIMXAI_LANGGRAPH_URL || "http://localhost:8123";
const ASSISTANT = process.env.SIMXAI_ASSISTANT_ID || "xai_agent";

async function post(path, body) {
  const res = await fetch(`${BASE}${path}`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) throw new Error(`${path} -> ${res.status} ${(await res.text()).slice(0, 300)}`);
  return res.json();
}

const text = (c) =>
  typeof c === "string"
    ? c
    : (c || []).map((p) => (typeof p === "string" ? p : p.text || "")).join("");

module.exports = class SimxaiAgent {
  id() {
    return "simxai-agent";
  }

  async callApi(prompt) {
    try {
      const threadId = crypto.randomUUID(); // one fresh thread per test case
      await post("/threads", { thread_id: threadId, if_exists: "do_nothing" });
      const state = await post(`/threads/${threadId}/runs/wait`, {
        assistant_id: ASSISTANT,
        input: { messages: [{ type: "human", content: prompt }] },
        context: { thread_id: threadId },
      });
      const msgs = state.messages || [];
      const lastHuman = msgs.map((m) => m.type).lastIndexOf("human");
      const turn = msgs.slice(lastHuman + 1);
      const calls = turn.flatMap((m) =>
        (m.tool_calls || []).map((c) => `${c.name}(${JSON.stringify(c.args)})`)
      );
      const answer = turn.filter((m) => m.type === "ai").map((m) => text(m.content)).pop() || "";
      const trace = calls.length ? `\n\n[tool calls]\n${calls.join("\n")}` : "";
      return { output: answer + trace };
    } catch (err) {
      return { error: String(err) };
    }
  }
};
