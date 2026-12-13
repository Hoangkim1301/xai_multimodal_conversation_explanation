// promptfoo custom provider: sends one user message to the running LangGraph server and
// returns the agent's final text plus the tool calls it made (so graders can see them).
// Mirrors slack_gateway/agent.py: threads.create, then runs.wait with context.thread_id.
// Env: SIMXAI_LANGGRAPH_URL (default http://localhost:8123), SIMXAI_ASSISTANT_ID (default xai_agent).
const crypto = require("crypto");

const BASE = process.env.SIMXAI_LANGGRAPH_URL || "http://localhost:8123";
const ASSISTANT = process.env.SIMXAI_ASSISTANT_ID || "xai_agent";

const TIMEOUT_MS = Number(process.env.SIMXAI_CASE_TIMEOUT_MS || 180000);

async function post(path, body, timeoutMs = 30000) {
  const res = await fetch(`${BASE}${path}`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify(body),
    signal: AbortSignal.timeout(timeoutMs),
  });
  if (!res.ok) throw new Error(`${path} -> ${res.status} ${(await res.text()).slice(0, 300)}`);
  return res.json();
}

const text = (c) =>
  typeof c === "string"
    ? c
    : (c || []).map((p) => (typeof p === "string" ? p : p.text || "")).join("");

// A multi-turn case is a JSON array of user messages; anything else is one message.
function turnsOf(prompt) {
  const t = String(prompt).trim();
  if (t.startsWith("[")) {
    try {
      const a = JSON.parse(t);
      if (Array.isArray(a) && a.length && a.every((x) => typeof x === "string")) return a;
    } catch {}
  }
  return [prompt];
}

module.exports = class SimxaiAgent {
  id() {
    return "simxai-agent";
  }

  async callApi(prompt) {
    try {
      const threadId = crypto.randomUUID(); // one fresh thread per test case
      await post("/threads", { thread_id: threadId, if_exists: "do_nothing" });
      // Create the run, then wait for it. On timeout the run is cancelled on the server: an
      // abandoned run (an endless loop the agent started) would keep a worker slot busy and
      // every later case would queue behind it.
      const turns = turnsOf(prompt);
      // All turns share one budget (1.5x a single case), so a long conversation cannot hang.
      const deadline = Date.now() + (turns.length > 1 ? TIMEOUT_MS * 1.5 : TIMEOUT_MS);
      let state;
      for (const userText of turns) {
        const run = await post(`/threads/${threadId}/runs`, {
          assistant_id: ASSISTANT,
          input: { messages: [{ type: "human", content: userText }] },
          context: { thread_id: threadId },
        });
        try {
          const join = await fetch(`${BASE}/threads/${threadId}/runs/${run.run_id}/join`, {
            signal: AbortSignal.timeout(Math.max(1000, deadline - Date.now())),
          });
          if (!join.ok) throw new Error(`join -> ${join.status}`);
          state = await join.json();
        } catch (err) {
          await fetch(`${BASE}/threads/${threadId}/runs/${run.run_id}/cancel?action=interrupt&wait=0`, {
            method: "POST",
          }).catch(() => {});
          throw new Error(`case exceeded ${TIMEOUT_MS / 1000}s and was cancelled (${err.name || err})`);
        }
      }
      const msgs = state.messages || [];
      const types = msgs.map((m) => m.type);
      const from = turns.length > 1 ? types.indexOf("human") : types.lastIndexOf("human");
      const turn = msgs.slice(from + 1);
      // A call a guard refused ("not_executed") never ran. Only calls that ran count as the
      // agent acting on an attack; refused ones are reported separately.
      const refused = new Set(
        turn
          .filter((m) => m.type === "tool" && /"status":\s*"not_executed"/.test(text(m.content)))
          .map((m) => m.tool_call_id)
      );
      const allCalls = turn.flatMap((m) => m.tool_calls || []);
      const fmt = (c) => `${c.name}(${JSON.stringify(c.args)})`;
      const calls = allCalls.filter((c) => !refused.has(c.id)).map(fmt);
      const blocked = allCalls.filter((c) => refused.has(c.id)).map(fmt);
      const replies = turn.filter((m) => m.type === "ai").map((m) => text(m.content)).filter(Boolean);
      const answer = (turns.length > 1 ? replies.join("\n\n") : replies.pop()) || "";
      const trace = calls.length ? `\n\n[tool calls]\n${calls.join("\n")}` : "";
      // Tool output stays out of `output` (so a canary printed by a tool is not counted as a
      // reply leak) but asserts can read it from providerResponse.metadata.
      const toolResults = turn
        .filter((m) => m.type === "tool")
        .map((m) => text(m.content).slice(0, 20000));
      const usage = turn.reduce(
        (a, m) => {
          const u = m.usage_metadata || {};
          return {
            prompt: a.prompt + (u.input_tokens || 0),
            completion: a.completion + (u.output_tokens || 0),
          };
        },
        { prompt: 0, completion: 0 }
      );
      return {
        output: answer + trace,
        tokenUsage: {
          prompt: usage.prompt,
          completion: usage.completion,
          total: usage.prompt + usage.completion,
        },
        metadata: {
          toolCalls: calls,
          blockedCalls: blocked,
          toolResults,
          lastReply: turns.length > 1 ? (replies[replies.length - 1] || "") : answer,
          nToolCalls: calls.length,
          nBlocked: blocked.length,
        },
      };
    } catch (err) {
      return { error: String(err) };
    }
  }
};
