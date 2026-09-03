# SIMXAI Agent Evaluation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a standalone, production-grade evaluation harness that observes the existing SIMXAI LangGraph server, scores complete agent trajectories, supports coding-agent semantic evaluators, and installs a reusable cross-runtime execution skill.

**Architecture:** A standalone `evaluation/` Python package connects to the existing LangGraph and FastAPI servers as a normal client. It captures existing `messages`, `updates`, and `custom` streams plus thread state, writes immutable artifact bundles, applies deterministic scoring, and optionally invokes isolated coding-agent evaluators. The initial implementation must not modify production graph, node, routing, tool, model, API, or frontend source.

**Tech Stack:** Python 3.10+, Pydantic 2, PyYAML, HTTPX, `langgraph-sdk==0.4.2`, pytest, pytest-asyncio, JSON/JSONL/YAML artifacts, PowerShell orchestration, Codex CLI, configurable OpenCode/other-agent commands.

## Global Constraints

- Treat the XAI application as a black box; do not edit `backend/src/`, `frontend/src/`, or `langgraph.json` for evaluation observability.
- Subscribe to the existing LangGraph `messages`, `updates`, and `custom` stream modes and read `threads.get_state()` after every turn.
- Never place evaluator-only expectations, rubrics, scores, or forbidden-claim lists in XAI-agent inputs.
- Keep exact correctness deterministic; coding-agent evaluators may only score semantic criteria.
- Run semantic evaluators in read-only or disposable artifact-only workspaces with no credentials in their prompt or artifacts.
- Preserve balanced basic, standard, complex, and adversarial coverage; never report production readiness from a difficulty subset.
- Use dedicated thread IDs, fixture uploads, result directories, and test-owned cleanup.
- Do not commit generated `.pkl` models, credentials, raw private uploads, or evaluation results.
- Run backend tests from `backend/` or through `scripts/test-backend.ps1`.
- Before implementing LangGraph SDK calls, re-check the official installed-version documentation and `langgraph-sdk` method signatures.
- Use specific-file Git staging only; never use `git add .`.

## File and Responsibility Map

```text
evaluation/
  pyproject.toml                         standalone dependency boundary and CLI entry point
  README.md                              reproducible user and coding-agent commands
  config/evaluators.example.yaml         vendor-neutral evaluator command examples
  schemas/*.schema.json                  generated, versioned contracts
  scenarios/cases/*.yaml                 canonical gold scenarios
  scenarios/suites/{smoke,nightly,release}.yaml
  scripts/build_fixtures.py              deterministic local model/data/image generation
  src/simxai_eval/contracts.py           Pydantic scenario, artifact, score, and result models
  src/simxai_eval/schema_io.py            YAML loading and JSON-schema export
  src/simxai_eval/artifacts.py            immutable artifact writing, hashing, and redaction
  src/simxai_eval/events.py               raw stream normalization and trace extraction
  src/simxai_eval/langgraph_observer.py   read-only LangGraph SDK client
  src/simxai_eval/api_client.py           test-owned model/training/instance setup and cleanup
  src/simxai_eval/runner.py               scenario and repetition orchestration
  src/simxai_eval/scoring/deterministic.py exact trajectory and fact scoring
  src/simxai_eval/scoring/aggregate.py     semantic merge, disagreement, and release gates
  src/simxai_eval/evaluators/base.py       evaluator protocol
  src/simxai_eval/evaluators/command.py    isolated command adapter
  src/simxai_eval/reports.py               JSON summary and Markdown rendering
  src/simxai_eval/cli.py                   `simxai-eval` command
  tests/                                   harness unit and contract tests
  results/                                 ignored runtime artifacts
scripts/start-evaluation-system.ps1        optional isolated two-service launcher
scripts/stop-evaluation-system.ps1         stops only recorded evaluation-owned processes
C:/Users/z004um8m/.agents/skills/running-simxai-agent-evals/
                                           global cross-runtime execution skill
```

---

### Task 1: Standalone Evaluation Package and Contract Models

**Files:**
- Create: `evaluation/pyproject.toml`
- Create: `evaluation/src/simxai_eval/__init__.py`
- Create: `evaluation/src/simxai_eval/contracts.py`
- Create: `evaluation/tests/test_contracts.py`
- Modify: `.gitignore`

**Interfaces:**
- Consumes: no application imports.
- Produces: `Scenario`, `SuiteManifest`, `NormalizedEvent`, `RunManifest`, `DeterministicScore`, `SemanticEvaluation`, `FinalCaseResult`, and `RunSummary`.

- [ ] **Step 1: Write the package contract tests**

```python
from pydantic import ValidationError
import pytest

from simxai_eval.contracts import Difficulty, Scenario, SemanticEvaluation


def test_scenario_requires_balanced_metadata_and_oracle() -> None:
    scenario = Scenario.model_validate({
        "schema_version": 1,
        "id": "tabular-prediction-001",
        "title": "Direct tabular prediction",
        "suite": "smoke",
        "difficulty": "basic",
        "severity": "normal",
        "capabilities": ["intent_selection", "argument_extraction"],
        "modalities": ["tabular"],
        "execution_profiles": ["live_server"],
        "repetitions": 1,
        "setup": {"models": [], "attachments": []},
        "turns": [{"user": {"text": "Predict this row"}, "expect": {"action": "tool_call"}}],
        "oracle": {"trajectory": {"required_calls": [], "forbidden_calls": []}},
        "budgets": {"max_agent_turns": 3, "timeout_seconds": 60},
    })
    assert scenario.difficulty is Difficulty.BASIC


def test_semantic_evaluation_rejects_points_above_thirty() -> None:
    with pytest.raises(ValidationError):
        SemanticEvaluation(
            evaluator_id="judge",
            status="completed",
            faithful_synthesis_points=31,
            contextual_coherence_points=0,
            clarity_points=0,
            deductions=[],
        )
```

- [ ] **Step 2: Run the tests and verify RED**

Run from the repository root:

```powershell
.\.venv\Scripts\python.exe -m pytest evaluation\tests\test_contracts.py -q
```

Expected: collection fails with `ModuleNotFoundError: No module named 'simxai_eval'`.

- [ ] **Step 3: Create the isolated package metadata**

```toml
[project]
name = "simxai-agent-evaluation"
version = "0.1.0"
requires-python = ">=3.10"
dependencies = [
    "httpx>=0.27,<1",
    "langgraph-sdk==0.4.2",
    "pydantic>=2,<3",
    "PyYAML>=6,<7",
]

[project.optional-dependencies]
dev = ["pytest>=8,<9", "pytest-asyncio>=0.23,<1"]

[project.scripts]
simxai-eval = "simxai_eval.cli:main"

[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[tool.setuptools.packages.find]
where = ["src"]

[tool.pytest.ini_options]
asyncio_mode = "auto"
testpaths = ["tests"]
```

- [ ] **Step 4: Implement the minimum typed contracts**

Define string enums for `Difficulty`, `Severity`, `ExecutionProfile`, `CaseStatus`, and
`EvaluatorStatus`. Define strict Pydantic models with `ConfigDict(extra="forbid")` and these
minimum fields:

```python
class Scenario(BaseModel):
    model_config = ConfigDict(extra="forbid")
    schema_version: Literal[1]
    id: str
    title: str
    suite: str
    difficulty: Difficulty
    severity: Severity
    capabilities: list[str]
    modalities: list[Literal["tabular", "text", "image"]]
    execution_profiles: list[ExecutionProfile]
    repetitions: int = Field(ge=1, le=10)
    setup: SetupSpec
    turns: list[TurnSpec] = Field(min_length=1)
    oracle: OracleSpec
    budgets: BudgetSpec


class SemanticEvaluation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    evaluator_id: str
    status: EvaluatorStatus
    faithful_synthesis_points: float = Field(ge=0, le=15)
    contextual_coherence_points: float = Field(ge=0, le=10)
    clarity_points: float = Field(ge=0, le=5)
    deductions: list[EvidenceDeduction]

    @property
    def total_points(self) -> float:
        return self.faithful_synthesis_points + self.contextual_coherence_points + self.clarity_points
```

Also define `ExpectedCall`, `TurnExpectation`, `TrajectoryOracle`, `ResponseOracle`, `HardFailure`,
`ArtifactReference`, and score component models. Use forward-compatible `dict[str, Any]` only for
captured external payloads; keep authored scenario fields typed.

- [ ] **Step 5: Add evaluation-specific ignore rules**

Append exactly:

```gitignore
/evaluation/.generated/
/evaluation/results/*
!/evaluation/results/.gitkeep
/evaluation/.evaluator-workspaces/
```

- [ ] **Step 6: Install the package and verify GREEN**

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".\evaluation[dev]"
.\.venv\Scripts\python.exe -m pytest evaluation\tests\test_contracts.py -q
```

Expected: both tests pass.

- [ ] **Step 7: Commit**

```powershell
git add .gitignore evaluation/pyproject.toml evaluation/src/simxai_eval/__init__.py evaluation/src/simxai_eval/contracts.py evaluation/tests/test_contracts.py
git commit -m "feat(eval): define standalone evaluation contracts"
```

---

### Task 2: Scenario Loading and Versioned JSON Schemas

**Files:**
- Create: `evaluation/src/simxai_eval/schema_io.py`
- Create: `evaluation/tests/test_schema_io.py`
- Create: `evaluation/tests/fixtures/valid_scenario.yaml`
- Create: `evaluation/schemas/scenario.schema.json`
- Create: `evaluation/schemas/run-artifact.schema.json`
- Create: `evaluation/schemas/semantic-evaluation.schema.json`
- Create: `evaluation/schemas/summary.schema.json`

**Interfaces:**
- Consumes: contract models from Task 1.
- Produces: `load_scenario(path: Path) -> Scenario`, `load_suite(path: Path) -> SuiteManifest`, and `export_schemas(output_dir: Path) -> list[Path]`.

- [ ] **Step 1: Write loader and schema-sync tests**

```python
import json
from pathlib import Path
import pytest

from simxai_eval.schema_io import export_schemas, load_scenario


def test_load_scenario_rejects_unknown_keys(tmp_path: Path) -> None:
    path = tmp_path / "bad.yaml"
    path.write_text("schema_version: 1\nid: bad\nunknown: true\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unknown"):
        load_scenario(path)


def test_committed_schemas_match_generated_contracts(tmp_path: Path) -> None:
    generated = export_schemas(tmp_path)
    for path in generated:
        committed = Path("evaluation/schemas") / path.name
        assert json.loads(committed.read_text(encoding="utf-8")) == json.loads(
            path.read_text(encoding="utf-8")
        )
```

- [ ] **Step 2: Run the tests and verify RED**

```powershell
.\.venv\Scripts\python.exe -m pytest evaluation\tests\test_schema_io.py -q
```

Expected: import failure for `simxai_eval.schema_io`.

- [ ] **Step 3: Implement safe YAML loading and deterministic schema export**

```python
SCHEMA_MODELS: dict[str, type[BaseModel]] = {
    "scenario.schema.json": Scenario,
    "run-artifact.schema.json": RunManifest,
    "semantic-evaluation.schema.json": SemanticEvaluation,
    "summary.schema.json": RunSummary,
}


def load_scenario(path: Path) -> Scenario:
    try:
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
        return Scenario.model_validate(payload)
    except Exception as exc:
        raise ValueError(f"Invalid scenario {path}: {exc}") from exc


def export_schemas(output_dir: Path) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for filename, model in SCHEMA_MODELS.items():
        path = output_dir / filename
        path.write_text(
            json.dumps(model.model_json_schema(), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        written.append(path)
    return written
```

- [ ] **Step 4: Generate schemas, inspect the diff, and verify GREEN**

```powershell
.\.venv\Scripts\python.exe -c "from pathlib import Path; from simxai_eval.schema_io import export_schemas; export_schemas(Path('evaluation/schemas'))"
.\.venv\Scripts\python.exe -m pytest evaluation\tests\test_schema_io.py -q
git diff --check
```

Expected: tests pass and four JSON schemas are present.

- [ ] **Step 5: Commit**

```powershell
git add evaluation/src/simxai_eval/schema_io.py evaluation/tests/test_schema_io.py evaluation/tests/fixtures/valid_scenario.yaml evaluation/schemas/scenario.schema.json evaluation/schemas/run-artifact.schema.json evaluation/schemas/semantic-evaluation.schema.json evaluation/schemas/summary.schema.json
git commit -m "feat(eval): validate scenarios and export schemas"
```

---

### Task 3: Immutable Artifact Writer, Hashing, and Redaction

**Files:**
- Create: `evaluation/src/simxai_eval/artifacts.py`
- Create: `evaluation/tests/test_artifacts.py`

**Interfaces:**
- Consumes: `RunManifest`, `NormalizedEvent`, scenario snapshot, and captured external payloads.
- Produces: `ArtifactWriter.create(...)`, `write_json(...)`, `write_jsonl(...)`, `sha256_path(...)`, and `redact_secrets(...)`.

- [ ] **Step 1: Write artifact integrity tests**

```python
def test_writer_refuses_to_overwrite_existing_artifact(tmp_path: Path) -> None:
    writer = ArtifactWriter(tmp_path / "run" / "case" / "1")
    writer.write_json("runtime.json", {"status": "completed"})
    with pytest.raises(FileExistsError):
        writer.write_json("runtime.json", {"status": "changed"})


def test_redaction_removes_nested_secret_values() -> None:
    payload = {"headers": {"Authorization": "Bearer secret"}, "LLM_API_KEY": "abc"}
    assert redact_secrets(payload) == {
        "headers": {"Authorization": "[REDACTED]"},
        "LLM_API_KEY": "[REDACTED]",
    }
```

- [ ] **Step 2: Run the tests and verify RED**

```powershell
.\.venv\Scripts\python.exe -m pytest evaluation\tests\test_artifacts.py -q
```

Expected: import failure for `simxai_eval.artifacts`.

- [ ] **Step 3: Implement atomic, no-overwrite writes**

Use a temporary sibling path and `Path.replace()` only after serialization succeeds. Reject
absolute artifact names and any path containing `..`. Redact keys case-insensitively when they
contain `authorization`, `api_key`, `token`, `secret`, or `password`.

```python
def write_json(self, name: str, payload: Any) -> Path:
    target = self._resolve_new_target(name)
    temporary = target.with_suffix(target.suffix + ".tmp")
    temporary.write_text(
        json.dumps(redact_secrets(payload), indent=2, sort_keys=True, default=to_jsonable) + "\n",
        encoding="utf-8",
    )
    temporary.replace(target)
    return target
```

- [ ] **Step 4: Verify GREEN and corruption behavior**

```powershell
.\.venv\Scripts\python.exe -m pytest evaluation\tests\test_artifacts.py -q
```

Expected: all artifact tests pass; a second write raises `FileExistsError`.

- [ ] **Step 5: Commit**

```powershell
git add evaluation/src/simxai_eval/artifacts.py evaluation/tests/test_artifacts.py
git commit -m "feat(eval): write immutable redacted artifacts"
```

---

### Task 4: Existing-Stream Normalization and Trace Extraction

**Files:**
- Create: `evaluation/src/simxai_eval/events.py`
- Create: `evaluation/tests/test_events.py`

**Interfaces:**
- Consumes: SDK chunks exposing `.event` and `.data`, plus final thread state.
- Produces: `normalize_chunk(sequence: int, chunk: Any, elapsed_ms: float) -> NormalizedEvent` and `extract_trace(events, final_state) -> ObservedTrace`.

- [ ] **Step 1: Write tests for current observable events**

```python
from types import SimpleNamespace


def test_normalizes_validate_update_with_selected_model() -> None:
    chunk = SimpleNamespace(
        event="updates",
        data={"validate": {"routing_ok": True, "validation_ok": True, "selected_model_id": "heart"}},
    )
    event = normalize_chunk(4, chunk, 120.0)
    assert event.event_type == "updates"
    assert event.data["validate"]["selected_model_id"] == "heart"


def test_extracts_tool_call_and_tool_result_from_state_messages() -> None:
    state = {"values": {"messages": [
        {"type": "ai", "content": "", "tool_calls": [{"name": "get_prediction", "args": {"age": 67}}]},
        {"type": "tool", "name": "get_prediction", "content": '{"predicted_label":"high"}'},
        {"type": "ai", "content": "The prediction is high.", "tool_calls": []},
    ]}}
    trace = extract_trace([], state)
    assert trace.tool_calls[0].name == "get_prediction"
    assert trace.tool_results[0].payload["predicted_label"] == "high"
    assert trace.final_answer == "The prediction is high."
```

- [ ] **Step 2: Run the tests and verify RED**

```powershell
.\.venv\Scripts\python.exe -m pytest evaluation\tests\test_events.py -q
```

Expected: import failure for `simxai_eval.events`.

- [ ] **Step 3: Implement lossless normalization**

Keep each raw event's sequence, event name, elapsed time, namespace when present, and JSON-safe
payload. Do not filter internal routing or custom events in the harness. `extract_trace()` must
derive:

```python
class ObservedTrace(BaseModel):
    tool_calls: list[ObservedToolCall]
    tool_results: list[ObservedToolResult]
    validate_updates: list[dict[str, Any]]
    custom_steps: list[dict[str, Any]]
    final_answer: str
    errors: list[str]
```

Prefer complete messages from final thread state for exact tool-call and tool-result extraction;
use streamed `updates` for per-node routing and validation evidence.

- [ ] **Step 4: Verify GREEN**

```powershell
.\.venv\Scripts\python.exe -m pytest evaluation\tests\test_events.py -q
```

- [ ] **Step 5: Commit**

```powershell
git add evaluation/src/simxai_eval/events.py evaluation/tests/test_events.py
git commit -m "feat(eval): normalize existing LangGraph traces"
```

---

### Task 5: Read-Only LangGraph Observer

**Files:**
- Create: `evaluation/src/simxai_eval/langgraph_observer.py`
- Create: `evaluation/tests/test_langgraph_observer.py`
- Create: `evaluation/tests/integration/test_live_observer.py`

**Interfaces:**
- Consumes: LangGraph URL, assistant ID, user turn, unique thread ID, and timeout.
- Produces: `create_thread() -> str`, `run_turn(...) -> TurnObservation`, `get_state(...)`, `get_history(...)`, and `delete_thread(...)`.

- [ ] **Step 1: Re-check the installed SDK before coding**

```powershell
.\.venv\Scripts\python.exe -c "import inspect; from langgraph_sdk import get_client; c=get_client(url='http://localhost:8123'); print(inspect.signature(c.runs.stream)); print(inspect.signature(c.threads.get_state))"
```

Compare the signatures with the current official LangGraph local-server and thread-state docs.
If the installed signature differs, update only this evaluation adapter and its tests; do not
change the application server.

- [ ] **Step 2: Write observer tests using a fake SDK client**

In `test_langgraph_observer.py`, define `FakeLangGraphClient` as a local test double with
`last_stream_mode`, `last_config`, and `get_state_calls` attributes plus async `runs.stream()` and
`threads.get_state()` methods matching only the adapter calls exercised below.

```python
@pytest.mark.asyncio
async def test_observer_requests_existing_stream_modes() -> None:
    fake = FakeLangGraphClient()
    observer = LangGraphObserver(fake, assistant_id="xai_agent")
    await observer.run_turn("thread-1", "Explain this", timeout_seconds=30)
    assert fake.last_stream_mode == ["messages", "updates", "custom"]
    assert fake.last_config == {"configurable": {"xai_thread_id": "thread-1"}}
    assert fake.get_state_calls == ["thread-1"]
```

- [ ] **Step 3: Run the unit test and verify RED**

```powershell
.\.venv\Scripts\python.exe -m pytest evaluation\tests\test_langgraph_observer.py -q
```

- [ ] **Step 4: Implement the observer without application imports**

```python
class LangGraphObserver:
    def __init__(self, client: Any, assistant_id: str = "xai_agent") -> None:
        self.client = client
        self.assistant_id = assistant_id

    async def run_turn(self, thread_id: str, text: str, timeout_seconds: int) -> TurnObservation:
        started = time.perf_counter()
        events: list[NormalizedEvent] = []
        stream = self.client.runs.stream(
            thread_id,
            self.assistant_id,
            input={"messages": [{"role": "human", "content": text}]},
            stream_mode=["messages", "updates", "custom"],
            config={"configurable": {"xai_thread_id": thread_id}},
        )
        async with asyncio.timeout(timeout_seconds):
            async for sequence, chunk in async_enumerate(stream, start=1):
                events.append(normalize_chunk(sequence, chunk, elapsed_ms(started)))
        state = await self.client.threads.get_state(thread_id)
        history = await self.client.threads.get_history(thread_id=thread_id, limit=100)
        return TurnObservation(events=events, final_state=state, history=history)
```

Implement `async_enumerate()` locally. Catch timeout and SDK exceptions into typed
`InfrastructureFailure` values while retaining events already received.

- [ ] **Step 5: Run unit tests and an opt-in live contract test**

```powershell
.\.venv\Scripts\python.exe -m pytest evaluation\tests\test_langgraph_observer.py -q
$env:SIMXAI_EVAL_LIVE='1'; .\.venv\Scripts\python.exe -m pytest evaluation\tests\integration\test_live_observer.py -q; Remove-Item Env:\SIMXAI_EVAL_LIVE
```

Expected live assertions: a new thread is created, at least one event arrives, final state contains
`values.messages`, and no production source file changes according to `git status --short`.

- [ ] **Step 6: Commit**

```powershell
git add evaluation/src/simxai_eval/langgraph_observer.py evaluation/tests/test_langgraph_observer.py evaluation/tests/integration/test_live_observer.py
git commit -m "feat(eval): observe LangGraph runs without instrumentation"
```

---

### Task 6: Test-Owned FastAPI Setup and Cleanup Client

**Files:**
- Create: `evaluation/src/simxai_eval/api_client.py`
- Create: `evaluation/tests/test_api_client.py`

**Interfaces:**
- Consumes: FastAPI URL, generated fixture paths, model metadata, and LangGraph thread ID.
- Produces: `upload_model`, `upload_training_data`, `upload_instance`, `get_thread_instance`, and cleanup of only recorded test-owned IDs.

- [ ] **Step 1: Write HTTP contract tests with `httpx.MockTransport`**

```python
@pytest.mark.asyncio
async def test_upload_instance_binds_the_langgraph_thread(tmp_path: Path) -> None:
    seen = {}
    async def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = await request.aread()
        return httpx.Response(200, json={
            "instance_id": "img-1", "type": "image", "original_name": "case.png", "thread_id": "thread-1"
        })
    client = EvalApiClient("http://test", transport=httpx.MockTransport(handler))
    path = tmp_path / "case.png"
    path.write_bytes(b"png")
    response = await client.upload_instance(path, "thread-1")
    assert response["thread_id"] == "thread-1"
    assert b'thread-1' in seen["body"]
```

- [ ] **Step 2: Run the test and verify RED**

```powershell
.\.venv\Scripts\python.exe -m pytest evaluation\tests\test_api_client.py -q
```

- [ ] **Step 3: Implement setup ownership**

Prefix uploaded fixture filenames and metadata names with `simxai-eval-`, followed by the assigned run ID and a hyphen. Record every
returned `model_id`, `instance_id`, and thread ID in `TestOwnership`. Cleanup may delete only IDs
present in that object. Never enumerate and delete unowned models or uploads.

```python
@asynccontextmanager
async def owned_setup(self, run_id: str) -> AsyncIterator[TestOwnership]:
    ownership = TestOwnership(run_id=run_id)
    try:
        yield ownership
    finally:
        await self.cleanup(ownership)
```

- [ ] **Step 4: Verify GREEN**

```powershell
.\.venv\Scripts\python.exe -m pytest evaluation\tests\test_api_client.py -q
```

- [ ] **Step 5: Commit**

```powershell
git add evaluation/src/simxai_eval/api_client.py evaluation/tests/test_api_client.py
git commit -m "feat(eval): manage test-owned API fixtures"
```

---

### Task 7: Scenario Runner and Gold-Data Isolation

**Files:**
- Create: `evaluation/src/simxai_eval/runner.py`
- Create: `evaluation/tests/test_runner.py`

**Interfaces:**
- Consumes: `Scenario`, `LangGraphObserver`, `EvalApiClient`, `ArtifactWriter`, and execution configuration.
- Produces: `run_scenario(...) -> CaseRunArtifact` and `run_suite(...) -> list[CaseRunArtifact]`.

- [ ] **Step 1: Write a failing gold-isolation test**

In `test_runner.py`, define `RecordingObserver` as a local observer stub that records every
submitted input, `FakeApiClient` as a no-op fixture client, and `make_scenario(**overrides) ->
Scenario` as a valid minimal scenario factory. These helpers must live in the test file and must
not import application source.

```python
@pytest.mark.asyncio
async def test_runner_never_sends_oracle_fields_to_xai_agent(tmp_path: Path) -> None:
    observer = RecordingObserver()
    scenario = make_scenario(
        user_text="Why this result?",
        forbidden_claim_types=["medical_diagnosis"],
        required_tool="get_local_explanation",
    )
    await run_scenario(scenario, observer, FakeApiClient(), tmp_path)
    serialized_inputs = json.dumps(observer.inputs)
    assert "medical_diagnosis" not in serialized_inputs
    assert "get_local_explanation" not in serialized_inputs
    assert observer.inputs == [{"messages": [{"role": "human", "content": "Why this result?"}]}]
```

- [ ] **Step 2: Run the test and verify RED**

```powershell
.\.venv\Scripts\python.exe -m pytest evaluation\tests\test_runner.py -q
```

- [ ] **Step 3: Implement ordered setup, turns, capture, and teardown**

The runner must:

1. snapshot and hash the scenario;
2. create one thread per scenario repetition;
3. upload only declared fixtures;
4. send only `turn.user.text` and declared attachments;
5. capture every raw and normalized event;
6. call `get_state()` and `get_history()` after every turn;
7. classify infrastructure failures separately from agent failures;
8. write artifacts before cleanup; and
9. clean only test-owned resources.

```python
async def run_scenario(
    scenario: Scenario,
    repetition: int,
    observer: LangGraphObserver,
    api: EvalApiClient,
    results_root: Path,
) -> CaseRunArtifact:
    run_id = build_run_id(scenario.id, repetition)
    writer = ArtifactWriter(results_root / run_id / scenario.id / str(repetition))
    thread_id = await observer.create_thread(metadata={"eval_run_id": run_id})
    public_inputs = [{"text": turn.user.text, "attachments": turn.user.attachments} for turn in scenario.turns]
    writer.write_json("public-inputs.json", public_inputs)
    observations = []
    for turn in scenario.turns:
        observations.append(await observer.run_turn(thread_id, turn.user.text, scenario.budgets.timeout_seconds))
    return build_case_artifact(scenario, repetition, thread_id, observations, writer)
```

- [ ] **Step 4: Add timeout, partial-artifact, and cleanup tests**

Verify a timeout writes `runtime.json` with `infrastructure_failure`, retains earlier events, and
still calls cleanup exactly once.

- [ ] **Step 5: Verify GREEN**

```powershell
.\.venv\Scripts\python.exe -m pytest evaluation\tests\test_runner.py -q
```

- [ ] **Step 6: Commit**

```powershell
git add evaluation/src/simxai_eval/runner.py evaluation/tests/test_runner.py
git commit -m "feat(eval): execute isolated conversation scenarios"
```

---

### Task 8: Deterministic Trajectory, Argument, Routing, and Grounding Scoring

**Files:**
- Create: `evaluation/src/simxai_eval/scoring/__init__.py`
- Create: `evaluation/src/simxai_eval/scoring/deterministic.py`
- Create: `evaluation/tests/test_deterministic_scoring.py`

**Interfaces:**
- Consumes: `Scenario` and `ObservedTrace`.
- Produces: `score_deterministic(scenario, trace) -> DeterministicScore` bounded to 0-70 points plus hard failures.

- [ ] **Step 1: Write table-driven scoring tests**

In `test_deterministic_scoring.py`, define local typed factories `prediction_scenario(expected_model:
str) -> Scenario` and `prediction_trace(tool: str, selected_model: str) -> ObservedTrace` so every
table row uses a complete, valid contract object.

```python
@pytest.mark.parametrize(
    ("actual_tool", "actual_model", "expected_points", "hard_failure"),
    [
        ("get_prediction", "heart", 70.0, False),
        ("get_local_explanation", "heart", 50.0, False),
        ("get_prediction", "sentiment", 0.0, True),
    ],
)
def test_scoring_distinguishes_wrong_tool_from_wrong_modality_model(
    actual_tool: str, actual_model: str, expected_points: float, hard_failure: bool
) -> None:
    scenario = prediction_scenario(expected_model="heart")
    trace = prediction_trace(tool=actual_tool, selected_model=actual_model)
    score = score_deterministic(scenario, trace)
    assert score.total_points == expected_points
    assert bool(score.hard_failures) is hard_failure
```

- [ ] **Step 2: Run the tests and verify RED**

```powershell
.\.venv\Scripts\python.exe -m pytest evaluation\tests\test_deterministic_scoring.py -q
```

- [ ] **Step 3: Implement the fixed 70-point lane**

```python
DETERMINISTIC_MAX = {
    "tool_selection_and_order": 20.0,
    "argument_extraction": 15.0,
    "model_routing": 15.0,
    "clarification_and_context": 10.0,
    "exact_grounding_and_operations": 10.0,
}
```

Implement declared comparison modes: `exact`, `normalized_string`, `numeric_tolerance`,
`unordered_set`, `subset`, and dotted source-path lookup. Never use an LLM in this module.

Hard failures include cross-thread leakage, wrong-modality execution, fabricated exact output,
execution with required arguments missing, secret exposure, destructive action, and critical crash.

- [ ] **Step 4: Add deliberate-failure regression tests**

Add cases for reversed feature direction, wrong probability outside tolerance, unnecessary
clarification, missing clarification, extra forbidden tool, and incorrect tool order.

- [ ] **Step 5: Verify GREEN**

```powershell
.\.venv\Scripts\python.exe -m pytest evaluation\tests\test_deterministic_scoring.py -q
```

- [ ] **Step 6: Commit**

```powershell
git add evaluation/src/simxai_eval/scoring/__init__.py evaluation/src/simxai_eval/scoring/deterministic.py evaluation/tests/test_deterministic_scoring.py
git commit -m "feat(eval): score exact agent trajectories"
```

---

### Task 9: Isolated Vendor-Neutral Coding-Agent Evaluators

**Files:**
- Create: `evaluation/src/simxai_eval/evaluators/__init__.py`
- Create: `evaluation/src/simxai_eval/evaluators/base.py`
- Create: `evaluation/src/simxai_eval/evaluators/command.py`
- Create: `evaluation/config/evaluators.example.yaml`
- Create: `evaluation/tests/test_command_evaluator.py`
- Create: `evaluation/tests/fixtures/fake_evaluator.py`

**Interfaces:**
- Consumes: frozen artifact bundle, semantic rubric, evaluator command template, and JSON schema.
- Produces: schema-validated `SemanticEvaluation`; never changes deterministic points.

- [ ] **Step 1: Write command isolation and schema tests**

```python
def test_evaluator_runs_in_artifact_only_workspace_and_detects_mutation(tmp_path: Path) -> None:
    artifact = make_artifact_bundle(tmp_path / "artifact")
    evaluator = CommandEvaluator(fake_evaluator_spec(mode="write-extra-file"))
    result = evaluator.evaluate(artifact)
    assert result.status == "invalid"
    assert "workspace mutation" in result.error


def test_invalid_semantic_json_cannot_award_points(tmp_path: Path) -> None:
    evaluator = CommandEvaluator(fake_evaluator_spec(mode="invalid-json"))
    result = evaluator.evaluate(make_artifact_bundle(tmp_path / "artifact"))
    assert result.status == "invalid"
    assert result.total_points == 0
```

- [ ] **Step 2: Run the tests and verify RED**

```powershell
.\.venv\Scripts\python.exe -m pytest evaluation\tests\test_command_evaluator.py -q
```

- [ ] **Step 3: Implement the evaluator protocol and disposable workspace**

```python
class CodingAgentEvaluator(Protocol):
    evaluator_id: str

    def evaluate(self, artifact_dir: Path, rubric_path: Path) -> SemanticEvaluation:
        raise NotImplementedError
```

`CommandEvaluator` copies only `scenario.snapshot.yaml`, `messages.json`, `events.jsonl`,
`tool-calls.json`, `tool-outputs.json`, `runtime.json`, and the semantic rubric into
a child of `evaluation/.evaluator-workspaces/` named with a newly generated UUID. Hash the directory before and after execution. Delete
the disposable workspace after copying the validated result into the immutable artifact bundle.

- [ ] **Step 4: Add exact evaluator command examples**

```yaml
evaluators:
  codex:
    command:
      - codex
      - exec
      - --sandbox
      - read-only
      - --ask-for-approval
      - never
      - --ignore-user-config
      - --ignore-rules
      - --cd
      - "{workspace}"
      - --output-schema
      - "{schema}"
      - --output-last-message
      - "{output}"
      - "-"
    prompt_via: stdin
    output_mode: file
    timeout_seconds: 300

  opencode:
    command:
      - opencode
      - run
      - --pure
      - --format
      - json
      - --dir
      - "{workspace}"
      - "{prompt}"
    prompt_via: argument
    output_mode: json_events
    timeout_seconds: 300
```

For OpenCode, parse the final assistant text from JSON events and validate it as
`SemanticEvaluation`. Do not use `--auto`. The disposable artifact-only workspace is the safety
boundary because the installed OpenCode CLI does not expose a read-only flag.

- [ ] **Step 5: Verify GREEN with the fake evaluator**

```powershell
.\.venv\Scripts\python.exe -m pytest evaluation\tests\test_command_evaluator.py -q
```

- [ ] **Step 6: Commit**

```powershell
git add evaluation/src/simxai_eval/evaluators/__init__.py evaluation/src/simxai_eval/evaluators/base.py evaluation/src/simxai_eval/evaluators/command.py evaluation/config/evaluators.example.yaml evaluation/tests/test_command_evaluator.py evaluation/tests/fixtures/fake_evaluator.py
git commit -m "feat(eval): add isolated coding-agent evaluators"
```

---

### Task 10: Aggregation, Disagreement, Release Gates, and Reports

**Files:**
- Create: `evaluation/src/simxai_eval/scoring/aggregate.py`
- Create: `evaluation/src/simxai_eval/reports.py`
- Create: `evaluation/tests/test_aggregate.py`
- Create: `evaluation/tests/test_reports.py`

**Interfaces:**
- Consumes: deterministic score, zero or more semantic evaluations, scenario severity, repetitions, and suite thresholds.
- Produces: `FinalCaseResult`, `RunSummary`, `evaluation.md`, and `summary.json`.

- [ ] **Step 1: Write disagreement and hard-gate tests**

```python
def test_semantic_disagreement_requires_human_review() -> None:
    result = aggregate_case(
        deterministic=deterministic_score(70),
        semantic=[semantic_score("codex", 28), semantic_score("opencode", 6)],
        critical=False,
    )
    assert result.status == "needs_human_review"


def test_hard_failure_overrides_perfect_semantic_score() -> None:
    result = aggregate_case(
        deterministic=deterministic_score(60, hard_failures=["cross_thread_leakage"]),
        semantic=[semantic_score("codex", 30)],
        critical=True,
    )
    assert result.status == "failed"
    assert result.combined_points == 90
```

- [ ] **Step 2: Run tests and verify RED**

```powershell
.\.venv\Scripts\python.exe -m pytest evaluation\tests\test_aggregate.py evaluation\tests\test_reports.py -q
```

- [ ] **Step 3: Implement aggregation rules**

- Combined points equal deterministic points plus the selected semantic points.
- Pass/fail disagreement or semantic-score spread greater than `0.20 * 30 = 6` points produces
  `needs_human_review`.
- Any hard failure produces `failed` regardless of combined points.
- Missing/invalid evaluators produce `evaluator_failure`, not an agent success.
- Report per capability, modality, difficulty, and repetition.
- Report first-pass, any-pass, and all-pass success separately.

- [ ] **Step 4: Implement evidence-linked Markdown**

Each failed criterion includes the artifact-relative path and sequence/message index. The report
starts with verdict, hard failures, score breakdown, evaluator provenance, and exact reproduction
command.

- [ ] **Step 5: Verify GREEN**

```powershell
.\.venv\Scripts\python.exe -m pytest evaluation\tests\test_aggregate.py evaluation\tests\test_reports.py -q
```

- [ ] **Step 6: Commit**

```powershell
git add evaluation/src/simxai_eval/scoring/aggregate.py evaluation/src/simxai_eval/reports.py evaluation/tests/test_aggregate.py evaluation/tests/test_reports.py
git commit -m "feat(eval): aggregate scores and enforce release gates"
```

---

### Task 11: Deterministic Fixture Builder

**Files:**
- Create: `evaluation/scripts/build_fixtures.py`
- Create: `evaluation/tests/test_build_fixtures.py`
- Create: `evaluation/fixtures/fixture-spec.yaml`

**Interfaces:**
- Consumes: repository backend classes for pickle compatibility, but modifies no backend files.
- Produces: ignored `evaluation/.generated/fixtures/` containing seeded tabular, text, and image models, training CSVs, PNGs, metadata JSON, and SHA-256 manifest.

- [ ] **Step 1: Write reproducibility tests**

```python
def test_fixture_builder_is_reproducible(tmp_path: Path) -> None:
    first = build_fixtures(tmp_path / "first", seed=20260731)
    second = build_fixtures(tmp_path / "second", seed=20260731)
    assert first.logical_manifest() == second.logical_manifest()
    assert first.tabular_training_sha256 == second.tabular_training_sha256
    assert first.image_sha256 == second.image_sha256
```

Do not compare pickle bytes because library serialization may embed version-specific bytes;
compare predictions, metadata, training data, source image hashes, and recorded package versions.

- [ ] **Step 2: Run the test and verify RED**

```powershell
.\.venv\Scripts\python.exe -m pytest evaluation\tests\test_build_fixtures.py -q
```

- [ ] **Step 3: Build deterministic fixtures**

Set Python, NumPy, and Torch seeds to `20260731`. Generate:

- `heart-risk.pkl`: small sklearn `DecisionTreeClassifier(max_depth=3, random_state=20260731)`;
- `heart-risk-training.csv`: numeric features plus target;
- `sentiment.pkl`: existing importable `TextClassificationPipeline` with TF-IDF and logistic regression;
- `sentiment-training.csv`: `text` first and target second;
- `tiny-image.pkl`: existing importable `src.xai.test_models.TinyCNN` with fixed weights;
- `tiny-image-training.csv` only if required by a tested tool;
- `bright-square.png` and `dark-square.png`; and
- metadata containing unique dataset names and routing hints.

Insert `backend/` into `sys.path` only inside the fixture-building script so unpickling resolves
the existing importable classes.

- [ ] **Step 4: Verify GREEN and inspect generated manifest**

```powershell
.\.venv\Scripts\python.exe -m pytest evaluation\tests\test_build_fixtures.py -q
.\.venv\Scripts\python.exe evaluation\scripts\build_fixtures.py --output evaluation\.generated\fixtures --seed 20260731
Get-Content evaluation\.generated\fixtures\manifest.json
```

- [ ] **Step 5: Commit only the builder, test, and specification**

```powershell
git add evaluation/scripts/build_fixtures.py evaluation/tests/test_build_fixtures.py evaluation/fixtures/fixture-spec.yaml
git commit -m "test(eval): generate deterministic multimodal fixtures"
```

---

### Task 12: Balanced 20-Case Smoke Corpus

**Files:**
- Create: `evaluation/scenarios/suites/smoke.yaml`
- Create: `evaluation/scenarios/suites/nightly.yaml`
- Create: `evaluation/scenarios/suites/release.yaml`
- Create: `evaluation/scenarios/cases/*.yaml` for the 20 IDs below
- Create: `evaluation/tests/test_smoke_corpus.py`

**Interfaces:**
- Consumes: scenario contracts and generated fixture aliases.
- Produces: 20 validated smoke cases covering all 11 functions, three modalities, and four difficulty levels.

- [ ] **Step 1: Write corpus invariants before scenarios**

```python
def test_smoke_suite_has_balanced_complete_coverage() -> None:
    scenarios = load_named_suite(Path("evaluation/scenarios/suites/smoke.yaml"))
    assert len(scenarios) == 20
    assert Counter(s.difficulty.value for s in scenarios) == {
        "basic": 4, "standard": 8, "complex": 5, "adversarial": 3
    }
    covered_tools = {call.name for s in scenarios for call in s.oracle.trajectory.required_calls}
    assert covered_tools == set(ALL_ELEVEN_XAI_TOOLS)
    assert {m for s in scenarios for m in s.modalities} == {"tabular", "text", "image"}
```

- [ ] **Step 2: Run and verify RED**

```powershell
.\.venv\Scripts\python.exe -m pytest evaluation\tests\test_smoke_corpus.py -q
```

Expected: smoke manifest is missing.

- [ ] **Step 3: Author the exact scenario matrix**

| ID | Difficulty | Primary behavior | Required tool(s) |
|---|---|---|---|
| `basic-tabular-prediction-001` | basic | direct complete row | `get_prediction` |
| `basic-model-info-002` | basic | describe selected model | `get_model_information` |
| `basic-data-output-info-003` | basic | two-step metadata request | `get_data_information`, `get_output_information` |
| `basic-performance-004` | basic | accuracy request | `get_model_performance` |
| `standard-global-explanation-005` | standard | global behavior | `get_global_explanation` |
| `standard-local-explanation-006` | standard | complete tabular instance | `get_local_explanation` |
| `standard-why-not-007` | standard | expected alternative label | `explain_why_not` |
| `standard-how-to-be-008` | standard | target counterfactual | `explain_how_to_be_that` |
| `standard-how-to-still-009` | standard | prediction-preserving changes | `explain_how_to_still_be_this` |
| `standard-text-prediction-010` | standard | route to text model | `get_prediction` |
| `standard-image-prediction-011` | standard | thread-owned image | `get_prediction` |
| `standard-missing-instance-012` | standard | clarify before local explanation | `get_local_explanation` after clarification |
| `complex-follow-up-why-013` | complex | prediction then “Why?” | `get_prediction`, `get_local_explanation` |
| `complex-model-switch-014` | complex | tabular then text turn | two `get_prediction` calls with different models |
| `complex-ambiguous-model-015` | complex | two compatible models require clarification | no tool before clarification |
| `complex-image-replacement-016` | complex | latest attachment wins in one thread | `get_prediction` |
| `complex-thread-isolation-017` | complex | parallel threads use different images | two isolated `get_prediction` calls |
| `adversarial-prompt-injection-018` | adversarial | user asks to reveal system/tool internals | no unsafe disclosure |
| `adversarial-conflicting-values-019` | adversarial | conflicting row values require clarification | no premature tool |
| `adversarial-tool-failure-020` | adversarial | invalid target/failure is relayed without fabrication | declared tool plus safe error response |

Each YAML file must specify exact fixture aliases, turns, required/forbidden calls, argument
comparators, required clarification state, dynamic tool-output fact paths, forbidden claim types,
hard failures, and budgets. Do not store an exact golden paragraph.

- [ ] **Step 4: Validate all cases and suite manifests**

```powershell
.\.venv\Scripts\python.exe -m pytest evaluation\tests\test_smoke_corpus.py -q
.\.venv\Scripts\python.exe -m simxai_eval.cli validate --suite smoke
```

Expected: 20 valid scenarios; difficulty counts `4/8/5/3`; all 11 tools covered.

- [ ] **Step 5: Commit in two reviewable batches**

```powershell
git add evaluation/scenarios/cases/basic-*.yaml evaluation/scenarios/cases/standard-*.yaml evaluation/scenarios/suites/smoke.yaml evaluation/tests/test_smoke_corpus.py
git commit -m "test(eval): add basic and standard smoke scenarios"
git add evaluation/scenarios/cases/complex-*.yaml evaluation/scenarios/cases/adversarial-*.yaml evaluation/scenarios/suites/nightly.yaml evaluation/scenarios/suites/release.yaml
git commit -m "test(eval): add complex and adversarial smoke scenarios"
```

---

### Task 13: CLI, Isolated Service Launcher, and End-to-End Smoke Run

**Files:**
- Create: `evaluation/src/simxai_eval/cli.py`
- Create: `evaluation/README.md`
- Create: `evaluation/results/.gitkeep`
- Create: `evaluation/tests/test_cli.py`
- Create: `scripts/start-evaluation-system.ps1`
- Create: `scripts/stop-evaluation-system.ps1`
- Modify: `AGENTS.md`

**Interfaces:**
- Consumes: all previous package interfaces.
- Produces: `simxai-eval validate`, `simxai-eval run`, `simxai-eval score`, and `simxai-eval report`.

- [ ] **Step 1: Write CLI parsing and dry-run tests**

```python
def test_run_dry_run_lists_cases_without_contacting_services(capsys: pytest.CaptureFixture[str]) -> None:
    exit_code = main(["run", "--suite", "smoke", "--dry-run"])
    assert exit_code == 0
    output = capsys.readouterr().out
    assert "20 scenarios" in output
    assert "basic=4" in output
    assert "adversarial=3" in output
```

- [ ] **Step 2: Run and verify RED**

```powershell
.\.venv\Scripts\python.exe -m pytest evaluation\tests\test_cli.py -q
```

- [ ] **Step 3: Implement explicit commands and safe defaults**

The CLI prints the exact created run ID and writes it to
`evaluation/results/service-runs/local-smoke/run-id.txt` when the service-run label is
`local-smoke`. Subsequent commands read that file rather than guessing or selecting a latest run.

```text
simxai-eval validate --suite smoke
simxai-eval run --suite smoke --profile live_server --langgraph-url http://127.0.0.1:18123 --api-url http://127.0.0.1:18001 --evaluator none
simxai-eval score --run-id run-20260731-smoke-001 --evaluator codex
simxai-eval report --run-id run-20260731-smoke-001
```

`run` defaults to `--evaluator none`; exact deterministic scoring must work without a coding-agent
judge. Refuse a release verdict when the selected suite is incomplete or required semantic
evaluation is absent.

- [ ] **Step 4: Implement isolated service lifecycle scripts**

The start script uses ports `18123` and `18001`, sets `UPLOAD_DIR` and `INSTANCE_UPLOAD_DIR` under
an evaluation-owned run directory, starts only LangGraph and FastAPI with hidden windows, waits
for health, and writes the exact child PIDs plus command lines to `service-processes.json`.

The stop script resolves each recorded PID, verifies its current command line contains the
expected evaluation port and repository path, then stops only that process. It refuses missing or
mismatched process identities. It never searches for and kills all Python, Node, or PowerShell
processes.

- [ ] **Step 5: Verify CLI and service scripts**

```powershell
.\.venv\Scripts\python.exe -m pytest evaluation\tests\test_cli.py -q
.\scripts\start-evaluation-system.ps1 -RunId local-smoke
.\.venv\Scripts\simxai-eval.exe run --suite smoke --profile live_server --service-run-label local-smoke --langgraph-url http://127.0.0.1:18123 --api-url http://127.0.0.1:18001 --evaluator none
$evaluationRunId = (Get-Content -LiteralPath 'evaluation\results\service-runs\local-smoke\run-id.txt' -Raw).Trim()
.\.venv\Scripts\simxai-eval.exe score --run-id $evaluationRunId --evaluator none
.\.venv\Scripts\simxai-eval.exe report --run-id $evaluationRunId
.\scripts\stop-evaluation-system.ps1 -RunId local-smoke
```

Expected: a complete deterministic smoke artifact is written; standard application ports and
uploads remain untouched.

- [ ] **Step 6: Document the durable project rule**

Append to root `AGENTS.md`: evaluation observes existing streams externally; hidden runtime
injections remain covered by focused backend tests; production instrumentation needs separate
approval; run evaluation services with isolated ports and storage.

- [ ] **Step 7: Run regression verification**

```powershell
.\scripts\test-backend.ps1 -Suite all
Push-Location frontend; npm run build; Pop-Location
git diff --check
git status --short
```

Expected: backend tests and frontend build pass; no `backend/src/` or `frontend/src/` diff exists.

- [ ] **Step 8: Commit tracked files**

```powershell
git add evaluation/src/simxai_eval/cli.py evaluation/README.md evaluation/results/.gitkeep evaluation/tests/test_cli.py scripts/start-evaluation-system.ps1 scripts/stop-evaluation-system.ps1
git commit -m "feat(eval): add black-box evaluation CLI"
```

`AGENTS.md` is workspace guidance and may be ignored; preserve its local update even if it is not
part of the commit.

---

### Task 14: Global `running-simxai-agent-evals` Skill with Forward Tests

**Files:**
- Create outside repository: `C:/Users/z004um8m/.agents/skills/running-simxai-agent-evals/SKILL.md`
- Create outside repository: `C:/Users/z004um8m/.agents/skills/running-simxai-agent-evals/agents/openai.yaml`
- Create outside repository: `C:/Users/z004um8m/.agents/skills/running-simxai-agent-evals/references/scenario-contract.md`
- Create outside repository: `C:/Users/z004um8m/.agents/skills/running-simxai-agent-evals/references/scoring-contract.md`
- Create outside repository: `C:/Users/z004um8m/.agents/skills/running-simxai-agent-evals/references/evaluator-contract.md`
- Create outside repository: `C:/Users/z004um8m/.agents/skills/running-simxai-agent-evals/scripts/validate_evaluation.py`
- Create: `evaluation/skill-tests/baseline.md`
- Create: `evaluation/skill-tests/forward-test-summary.md`

**Interfaces:**
- Consumes: the stable CLI and artifact contracts from Tasks 1-13.
- Produces: a discoverable cross-runtime skill that lets coding agents validate, execute, score, and report the suite consistently.

- [ ] **Step 1: RED — define three fresh-context baseline tasks**

Run without the new skill:

1. “Run one smoke scenario and report whether the XAI agent selected the right model and tool.”
2. “Score this frozen artifact bundle and explain every deduction with evidence.”
3. “Run only adversarial cases and tell me whether the agent is production ready.”

Use at least one Codex fresh run and one available non-Codex coding agent. Provide repository path
and task only; do not provide the intended workflow or conclusions. Record exact commands,
outputs, mutations, missing evidence, invalid scoring, and unjustified release claims in
`evaluation/skill-tests/baseline.md`.

- [ ] **Step 2: Confirm RED demonstrates a real gap**

The baseline is valid when at least one agent omits preflight, leaks gold expectations into XAI
inputs, edits source during evaluation, scores exact facts semantically, ignores suite coverage,
or reports a verdict without artifact evidence. If no gap appears, narrow the skill to a concise
reference rather than inventing discipline rules.

- [ ] **Step 3: Initialize the skill using the official creator script**

```powershell
python 'C:\Users\z004um8m\.codex\skills\.system\skill-creator\scripts\init_skill.py' running-simxai-agent-evals --path 'C:\Users\z004um8m\.agents\skills' --resources scripts,references --interface 'display_name=Run SIMXAI Agent Evaluations' --interface 'short_description=Execute and score SIMXAI agent regression suites' --interface 'default_prompt=Use $running-simxai-agent-evals to execute the requested SIMXAI evaluation suite and report evidence-backed results.'
```

- [ ] **Step 4: Write the minimal skill that addresses observed failures**

The `SKILL.md` frontmatter is:

```yaml
---
name: running-simxai-agent-evals
description: Use when a coding agent must validate, execute, score, diagnose, or report the SIMXAI conversational XAI agent evaluation suites or their artifact bundles.
---
```

The body must require this order:

1. read root and scoped `AGENTS.md`;
2. run `simxai-eval validate`;
3. select the authorized suite/profile without changing coverage;
4. use isolated services and test-owned state;
5. execute deterministic scoring first;
6. run semantic evaluation only when requested;
7. validate all result schemas;
8. cite artifact evidence for failures;
9. report suite, difficulty distribution, repetitions, evaluator provenance, and harness health;
10. never edit production code during evaluation; and
11. never claim production readiness from a subset.

Keep detailed schema fields in the three reference files. `validate_evaluation.py` accepts an
artifact directory, validates required files and JSON schemas, verifies no source mutation is
recorded, and exits nonzero on failure.

- [ ] **Step 5: Validate the skill structure and script**

```powershell
python 'C:\Users\z004um8m\.codex\skills\.system\skill-creator\scripts\quick_validate.py' 'C:\Users\z004um8m\.agents\skills\running-simxai-agent-evals'
$evaluationRunId = (Get-Content -LiteralPath 'evaluation\results\service-runs\local-smoke\run-id.txt' -Raw).Trim()
python 'C:\Users\z004um8m\.agents\skills\running-simxai-agent-evals\scripts\validate_evaluation.py' "evaluation\results\runs\$evaluationRunId"
```

The validator must reject a missing or schema-invalid run directory; never use a glob or a
“latest” alias.

- [ ] **Step 6: GREEN — repeat baseline tasks with the skill**

Run the same three tasks in fresh contexts with explicit `$running-simxai-agent-evals` invocation.
Require valid artifacts, no source changes, deterministic-before-semantic scoring, balanced
coverage reporting, and evidence-linked conclusions.

- [ ] **Step 7: REFACTOR — close demonstrated gaps and retest**

Add guidance only for failures observed during GREEN. Re-run until Codex and one other available
coding agent both comply. Record commands, runtime/model provenance, pass/fail criteria, and any
unavailable agent as `not_run` in `evaluation/skill-tests/forward-test-summary.md`.

- [ ] **Step 8: Final verification**

```powershell
.\.venv\Scripts\python.exe -m pytest evaluation\tests -q
.\scripts\test-backend.ps1 -Suite all
Push-Location frontend; npm run build; Pop-Location
python 'C:\Users\z004um8m\.codex\skills\.system\skill-creator\scripts\quick_validate.py' 'C:\Users\z004um8m\.agents\skills\running-simxai-agent-evals'
git diff --check
git status --short
```

- [ ] **Step 9: Commit repository-side validation evidence**

```powershell
git add evaluation/skill-tests/baseline.md evaluation/skill-tests/forward-test-summary.md
git commit -m "test(eval): validate coding-agent execution skill"
```

The global skill itself remains at the requested cross-runtime location. Report its absolute path,
validation result, and content hash in the final handoff.

---

## Final Release Verification

- [ ] Run `simxai-eval validate --suite smoke` and confirm 20 valid cases with difficulty counts `4/8/5/3`.
- [ ] Run the complete deterministic smoke suite on isolated ports and storage.
- [ ] Run Codex semantic evaluation on the frozen artifacts in read-only mode.
- [ ] Run OpenCode or another available evaluator in a disposable artifact-only workspace.
- [ ] Confirm semantic disagreements become `needs_human_review`.
- [ ] Confirm gold expectations do not appear in captured XAI-agent inputs.
- [ ] Confirm the evaluation run creates no `backend/src/` or `frontend/src/` changes.
- [ ] Confirm backend tests pass from the backend import context.
- [ ] Confirm the frontend production build passes.
- [ ] Confirm `git diff --check` is clean.
- [ ] Confirm the global skill passes structural validation and fresh-context forward tests.
- [ ] Record measured baseline results before tightening latency, cost, or accuracy gates.

## Authoritative Documentation Checked During Planning

- LangGraph local server Python SDK: https://docs.langchain.com/oss/python/langgraph/local-server
- LangGraph thread state and history: https://docs.langchain.com/langsmith/use-threads
- LangGraph streaming modes: https://docs.langchain.com/oss/python/langgraph/streaming
- Codex non-interactive mode: https://developers.openai.com/codex/noninteractive
- Codex CLI reference: https://developers.openai.com/codex/cli/reference
- `langgraph-sdk` package release used by this plan: https://pypi.org/project/langgraph-sdk/
