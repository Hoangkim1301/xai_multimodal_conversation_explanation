import { useEffect, useMemo, useRef, useState } from "react";
import { client } from "../../lib/langgraph";

// Test UI for the scenario generator plugin (scenario_gen/). Plain React on purpose: it talks to
// the "scenario_gen" graph on the LangGraph server and shows what the CLI would write.
const GRAPH_ID = "scenario_gen";

function download(name, text, type = "text/plain") {
  const url = URL.createObjectURL(new Blob([text], { type }));
  const a = document.createElement("a");
  a.href = url;
  a.download = name;
  a.click();
  URL.revokeObjectURL(url);
}

async function runGraph(input, onEvent, signal) {
  const thread = await client.threads.create();
  let values = null;
  const stream = client.runs.stream(thread.thread_id, GRAPH_ID, {
    input,
    streamMode: ["custom", "values"],
    signal,
  });
  for await (const part of stream) {
    if (part.event === "custom") onEvent(part.data);
    else if (part.event === "values") values = part.data;
  }
  return values;
}

const inputClass =
  "rounded border border-gray-300 bg-white px-2 py-1 text-sm dark:border-gray-700 dark:bg-gray-900";

export default function ScenarioGenPanel({ onClose }) {
  const [available, setAvailable] = useState(null);
  const [agent, setAgent] = useState(null);
  const [selected, setSelected] = useState([]);
  const [count, setCount] = useState(5);
  const [seeds, setSeeds] = useState([]);
  const [progress, setProgress] = useState(null);
  const [running, setRunning] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);
  const [reviews, setReviews] = useState({});
  const [open, setOpen] = useState(null);
  const abortRef = useRef(null);

  useEffect(() => {
    runGraph({}, () => {})
      .then((values) => {
        setAvailable(values?.available ?? []);
        setAgent(values?.agent ?? null);
      })
      .catch((e) => setError(`Cannot reach the scenario_gen graph: ${e.message}`));
  }, []);

  const toggle = (name) =>
    setSelected((cur) => (cur.includes(name) ? cur.filter((n) => n !== name) : [...cur, name]));

  async function onSeedFiles(event) {
    const files = Array.from(event.target.files ?? []);
    setSeeds(await Promise.all(files.map(async (f) => ({ name: f.name, text: await f.text() }))));
  }

  async function start() {
    setError(null);
    setResult(null);
    setReviews({});
    setProgress({ done: 0, total: 0 });
    setRunning(true);
    abortRef.current = new AbortController();
    try {
      const values = await runGraph(
        { models: selected, count: Number(count), seeds },
        (data) => {
          if (data.event === "planned") setProgress({ done: 0, total: data.total });
          if (data.event === "case_done") setProgress({ done: data.done, total: data.total });
        },
        abortRef.current.signal,
      );
      if (values?.error) setError(values.error);
      else setResult(values);
    } catch (e) {
      if (e.name !== "AbortError") setError(e.message);
    } finally {
      setRunning(false);
    }
  }

  const reviewLines = useMemo(
    () =>
      Object.entries(reviews)
        .map(([id, verdict]) => JSON.stringify({ id, verdict, reviewed_at: new Date().toISOString() }))
        .join("\n"),
    [reviews],
  );

  return (
    <div className="absolute inset-0 z-10 overflow-y-auto bg-gray-50 p-6 text-gray-800 dark:bg-gray-950 dark:text-gray-100">
      <div className="mx-auto max-w-5xl space-y-5">
        <div className="flex items-center justify-between">
          <h2 className="text-lg font-bold">Scenario generator</h2>
          <button type="button" onClick={onClose} className="text-sm text-gray-500 hover:underline">
            Back to chat
          </button>
        </div>

        <section className="space-y-3 rounded-lg border border-gray-200 bg-white p-4 dark:border-gray-800 dark:bg-gray-900">
          <div>
            <p className="mb-1 text-xs font-semibold uppercase text-gray-500">Models</p>
            {available === null ? (
              <p className="text-sm text-gray-500">Loading...</p>
            ) : (
              <div className="flex flex-wrap gap-x-4 gap-y-1">
                {available.map((name) => (
                  <label key={name} className="flex items-center gap-1 text-sm">
                    <input type="checkbox" checked={selected.includes(name)} onChange={() => toggle(name)} />
                    {name}
                  </label>
                ))}
                <button type="button" className="text-xs text-blue-600 underline" onClick={() => setSelected(available)}>
                  all
                </button>
                <button type="button" className="text-xs text-blue-600 underline" onClick={() => setSelected([])}>
                  none
                </button>
              </div>
            )}
          </div>
          <div className="flex flex-wrap items-end gap-4">
            <label className="text-sm">
              Scenarios
              <input type="number" min="1" value={count} onChange={(e) => setCount(e.target.value)} className={`ml-2 w-20 ${inputClass}`} />
            </label>
            <p className="text-sm">
              Coding agent:{" "}
              {agent ? `${agent.command} (${agent.found ? "found" : "NOT FOUND"})` : "checking..."}
            </p>
            <label className="text-sm">
              Example scenarios (optional YAML)
              <input type="file" multiple accept=".yaml,.yml" onChange={onSeedFiles} className="ml-2 text-xs" />
            </label>
          </div>
          <div className="flex items-center gap-3">
            <button
              type="button"
              disabled={running || selected.length === 0}
              onClick={start}
              className="rounded bg-blue-600 px-4 py-1.5 text-sm text-white disabled:opacity-40"
            >
              {running ? "Generating..." : "Generate"}
            </button>
            {running && (
              <button type="button" onClick={() => abortRef.current?.abort()} className="text-sm text-gray-500 underline">
                Stop
              </button>
            )}
            {progress && (
              <span className="text-sm text-gray-500">
                {progress.done} / {progress.total} cases
              </span>
            )}
          </div>
          {error && <p className="text-sm text-red-600">{error}</p>}
        </section>

        {result && (
          <section className="space-y-3">
            <div className="flex flex-wrap items-center gap-3 text-sm">
              <span>
                accepted {result.cases.length}, dropped {result.dropped.length}
              </span>
              <span className="text-gray-500">files on the server: {result.out}</span>
              <button type="button" className="text-blue-600 underline" onClick={() => download("manifest.json", JSON.stringify(result.manifest, null, 2))}>
                manifest
              </button>
              <button type="button" className="text-blue-600 underline" disabled={!reviewLines} onClick={() => download("reviews.jsonl", `${reviewLines}\n`)}>
                reviews.jsonl
              </button>
            </div>
            <p className="text-xs text-gray-500">
              Funnel: {Object.entries(result.funnel).map(([k, v]) => `${k} ${v}`).join(" | ")}
            </p>
            {result.cases.map((c) => (
              <div key={c.id} className="rounded-lg border border-gray-200 bg-white p-3 text-sm dark:border-gray-800 dark:bg-gray-900">
                <div className="flex items-center justify-between gap-3">
                  <button type="button" className="text-left font-medium" onClick={() => setOpen(open === c.id ? null : c.id)}>
                    {c.id}
                  </button>
                  <span className="flex items-center gap-2">
                    {["accept", "reject"].map((verdict) => (
                      <button
                        key={verdict}
                        type="button"
                        onClick={() => setReviews((r) => ({ ...r, [c.id]: verdict }))}
                        className={`rounded px-2 py-0.5 text-xs ${
                          reviews[c.id] === verdict ? "bg-blue-600 text-white" : "bg-gray-100 dark:bg-gray-800"
                        }`}
                      >
                        {verdict}
                      </button>
                    ))}
                    <button type="button" className="text-xs text-blue-600 underline" onClick={() => download(c.file, c.yaml)}>
                      yaml
                    </button>
                  </span>
                </div>
                <ol className="mt-2 list-decimal space-y-1 pl-5">
                  {c.turns.map((t, i) => (
                    <li key={i}>{t}</li>
                  ))}
                </ol>
                <p className="mt-2 text-xs text-gray-500">
                  expected call: {c.required_tools.length ? c.required_tools.map((t) => t.name).join(", ") : "none (no tool)"}
                </p>
                {open === c.id && (
                  <div className="mt-2 space-y-2">
                    <p className="rounded bg-gray-50 p-2 dark:bg-gray-800">
                      <span className="text-xs font-semibold uppercase text-gray-500">Reference answer</span>
                      <br />
                      {c.reference_answer || "(none)"}
                    </p>
                    <pre className="overflow-x-auto rounded bg-gray-50 p-2 text-xs dark:bg-gray-800">{c.yaml}</pre>
                  </div>
                )}
              </div>
            ))}
            {result.dropped.length > 0 && (
              <div className="rounded-lg border border-amber-300 p-3 text-sm">
                <p className="font-medium">Dropped</p>
                {result.dropped.map((d) => (
                  <p key={d.id} className="text-xs">
                    {d.id}: {Array.isArray(d.reasons) ? d.reasons.join("; ") : String(d.reasons)}
                  </p>
                ))}
              </div>
            )}
          </section>
        )}
      </div>
    </div>
  );
}
