# Multi-User VPS Deployment — Feasibility & Security Analysis

Date: 2026-10-25 · Branch analysed: `dev-long` @ `70130ac`

**Proposed feature:** host SIMXAI on a VPS for everyone. Users request access
with their email, the admin approves them, they log in, enter an LLM model and
API key, and start uploading models and asking for explanations. Supabase is a
candidate for authentication and storage.

> **Verification note:** web lookups were unavailable in this session. Claims
> about third-party products are marked **[unverified]** and must be checked
> against current docs before implementation, as `AGENTS.md` requires.
> Everything about this repository was read directly from the code.

---

## 1. Short answer

**The idea is good. Building it as described is not safe yet.**

Approval-gated access with "bring your own LLM key" is the right shape for a
research demo. But the app currently has **no authentication, no ownership,
and a single global model catalog**. Its core feature, uploading a `.pkl`
file, **runs arbitrary code on the server by design**.

Adding a login screen in front of that does not make it multi-user safe. It
only decides who gets to run code on your VPS.

Recommended path: start with **invite-only, trusted users**, then add proper
multi-tenancy, and only open sign-ups once model execution is sandboxed.
Use **Supabase for authentication only** (optionally also its Postgres for
user and approval tables). **Keep uploaded model files on the VPS**, because
they must be loaded and executed there anyway.

`AGENTS.md` already says this: *"public multi-user exposure requires a separate
authentication, ownership, and quota design."* This document is that design
analysis.

---

## 2. Current state (from the code)

| Area | What exists today | Evidence |
|------|-------------------|----------|
| Auth | None. All FastAPI routes and the LangGraph server are open. Nginx proxies `/api/` and `/langgraph/` publicly with no auth. | `backend/src/api/app.py`, `docker/nginx.conf` |
| Model upload | `pickle.load` / `joblib.load` / `torch.jit.load` on user files. The docstring says *"pickle/joblib artifacts execute arbitrary Python on load."* | `models/loader.py:300-315`, `api/routes/upload.py:75` |
| Upload inspection | `/upload/inspect` **also deserializes** the file (`inspect_model → load_model`). Merely previewing an upload executes it. | `api/routes/upload.py:19`, `models/inspection.py:45` |
| Model catalog | One global `_REGISTRY` + `_ACTIVE_MODEL_ID`, persisted to one `registry.json`. Any client can list, activate, rename, or delete any model. | `models/loader.py:62-206`, `api/routes/models.py` |
| Instances (uploaded images/rows) | Keyed by LangGraph `thread_id`, with no user owner. `GET /threads/{id}/instance/content` returns the file to anyone holding the UUID. | `api/routes/instance.py:128-155` |
| Chat threads | LangGraph in-memory runtime with file persistence and no auth. Its standard thread search/history endpoints expose **all users' conversations** to anyone. **[unverified: exact endpoint behaviour without an auth handler]** | `deploy/compose.yaml`, `langgraph.json` |
| LLM config | One global `LLM_PROVIDER/BASE_URL/API_KEY/AGENT_MODEL` from env. Read in **three separate places**: `agent/llm_factory.py`, `agent/nodes.py:80-94` (its own OpenAI client), `api/routes/title.py:27-41` (its own factory). | grep `settings.llm_` |
| `/title` | Unauthenticated endpoint that calls the LLM. Anyone can spend your LLM quota. | `api/routes/title.py:77` |
| Quotas | Only per-file size limits (200 MB model, 10 MB instance). No per-user count, no CPU/time budget for SHAP/LIME/DiCE. | `config/settings.py` |
| Runtime | Exactly one agent container (in-memory LangGraph). No horizontal scaling. | root `AGENTS.md` |

---

## 3. Threat model for the proposed feature

Ranked by severity.

### 3.1 Remote code execution through model upload — critical

A `.pkl` file can contain `__reduce__` payloads that run shell commands during
`pickle.load`. Any approved user can therefore:

- read `/app` and the env vars, including **your server LLM key** and the
  Supabase service key if it's present;
- read or alter every other user's models, instances, and LangGraph
  checkpoints (shared volumes);
- pivot to the university/private network the VPS can reach, such as the
  GPU LLM host;
- mine crypto or send spam from your VPS IP.

`torch.jit.load` (TorchScript) is safer than pickle but **still not a security
boundary** **[unverified: current PyTorch guidance]**.

**Approval does not fix this.** It turns the question into "do I trust every
approved person with a shell on this VPS?" For a lab group or course you might
say yes. For "everyone", no.

Mitigations, in order of strength:

1. **Policy:** only approve people you would give SSH access to. Put nothing
   else on the VPS. Keep no secrets in the app containers that you aren't
   willing to lose.
2. **Sandboxed model worker:** load and run user models in a separate
   per-request or per-user container with no network, read-only rootfs,
   non-root user, seccomp/AppArmor, CPU/RAM/time limits, and access only to
   that user's files. Talk to it over a narrow RPC (predict / predict_proba /
   explain).
   - Tools: gVisor or Firecracker give stronger isolation than plain Docker
     **[unverified: VPS kernel support]**.
   - This is the real fix, but it's a large refactor of `xai/` call paths.
3. **Safe formats:** accept only non-executable formats (ONNX, `skops` for
   sklearn, safetensors + a known architecture) for public users. Keep
   `.pkl` for the admin.
   - `skops.io` has a trusted-types allowlist **[unverified: current API]**.
   - Limitation: SHAP/LIME/DiCE need a callable model, so ONNX runtime
     wrappers would be needed.

### 3.2 Cross-user data exposure — high

The global registry, unscoped instances, and an open LangGraph thread API mean
user A can see, use, or delete user B's models, images, and chats. Required
changes:

- `owner_id` on every model record, instance record, and LangGraph thread
  (stored in thread metadata).
- Replace `loader.get_active()` / `_ACTIVE_MODEL_ID` (global) with a
  per-user active model.
- LangGraph **custom auth**: `langgraph.json` → `"auth": {"path": "./backend/src/agent/auth.py:auth"}`,
  with `@auth.authenticate` verifying the Supabase JWT and `@auth.on` handlers
  that stamp and filter `owner` metadata on threads/runs.
  **[unverified: availability and exact API on the self-hosted in-memory
  runtime and current `langgraph-api` version; check
  https://langchain-ai.github.io/langgraph/ before building]**.
- FastAPI dependency `current_user = Depends(verify_jwt)` on every route.
  Ownership checks on `/models/*`, `/threads/{id}/instance*`, `/upload*`,
  and `/title`.
- Per-user directories: `uploads/<user_id>/models/...`,
  `uploads/<user_id>/instances/...`, with path checks.

### 3.3 Bring-your-own LLM key handling — high

- **Never put the key in LangGraph `configurable` or in state.** Run config and
  state are persisted in checkpoints and run records, so the key would end up
  on disk in plaintext and could be returned by thread/run APIs.
  **[unverified: which config fields langgraph-api persists]**.
  Instead, store only `user_id` in the run context and fetch the key
  server-side inside the LLM factory.
- Store keys encrypted at rest:
  - Fernet/AES-GCM with a master key held outside the DB (env var or a
    Docker secret file), or
  - Supabase Vault **[unverified: features and pricing]**.
  - Return only a masked suffix to the UI; never send the key back.
- **SSRF:** a user-provided `base_url` makes your server send HTTP requests
  anywhere, including `http://169.254.169.254/`, internal Docker services
  (`backend:8001`), or the university LLM. Mitigations:
  - offer a provider dropdown (OpenAI, Anthropic-compatible, OpenRouter,
    your university endpoint) with fixed URLs, **or**
  - resolve custom URLs and reject private/link-local/loopback IPs, and
    re-check after DNS resolution.
- Unify the three LLM construction paths into one
  `create_llm(user_llm_config)` before adding BYOK. Otherwise one path will
  silently keep using the server key.
- Decide policy explicitly. Options: **BYOK only**, **admin-assigned shared
  key with a per-user budget**, or both. A shared server key needs per-user
  token/rate limits, or one user can exhaust it.

### 3.4 Resource abuse — medium

SHAP, DiCE, Polyjuice, and transformer attention are CPU/RAM-heavy, and one
agent process serves everyone. Needed:

- per-user limits on models, storage, and requests per minute;
- timeouts on each tool call;
- a work queue, or at least a global concurrency semaphore;
- rate limiting at the reverse proxy (`limit_req` in nginx, or Caddy) on
  auth and upload routes.

### 3.5 Account and auth flows — medium

- Signup spam: the request-access form needs a rate limit and CAPTCHA, or
  email confirmation before the request reaches you.
- Approval must be enforced **server-side**, not just by hiding UI. Check a
  verified `approved` claim or DB flag on every request; an unapproved but
  email-confirmed user still has a valid JWT.
- Email deliverability: use a real SMTP provider (Resend, Postmark, SES).
  Supabase's built-in mailer is heavily rate-limited and meant for testing
  **[unverified: current limits]**.

### 3.6 Privacy / compliance — medium (EU context)

Emails, uploaded datasets (which may contain personal data), and chat logs are
personal data under GDPR. You need:

- a privacy notice;
- a deletion path ("delete my account" removes models, instances, threads,
  and the key);
- EU data residency (Supabase EU region, an EU VPS);
- a retention policy for LangGraph checkpoints.

If this runs under a university or employer name, check their hosting policy.

---

## 4. Supabase vs alternatives

| Option | Auth (email + approval) | Where files live | Pros | Cons |
|--------|-------------------------|------------------|------|------|
| **A. Supabase Auth + VPS storage (recommended)** | Supabase magic-link/OTP or password; `profiles(approved bool, role)` table; admin page or Supabase dashboard to approve; FastAPI + LangGraph verify the JWT | VPS disk, per-user dirs; metadata in Supabase Postgres or a local DB | Email flows, password reset, and JWT done for you; free tier is fine for a demo; little code | External dependency; JWT verification code in two servers; free projects may pause when inactive **[unverified]** |
| B. Supabase Auth + Supabase Storage | Same | Supabase Storage buckets with RLS | Managed backups; storage RLS | Models must be **downloaded to the VPS to run anyway**: extra latency, egress, and a second copy. Per-file upload limits on the free tier (~50 MB) **[unverified]** vs your 200 MB limit. Adds no security against pickle RCE. |
| C. Fully self-hosted | `fastapi-users` or `authlib` + Postgres on the VPS + SMTP provider | VPS disk | No third party; all data on one EU box | You own password hashing, reset flows, email verification, and session security; more code to get right |
| D. Gate only (fastest) | Caddy/nginx + `oauth2-proxy` (GitHub/Google login) with an **email allowlist** you edit | VPS disk (unchanged) | Near-zero app changes; good for weeks 1–2 | No per-user data isolation and no BYOK; everyone shares one catalog. Only OK for a trusted group. |

**Recommendation:** use **A**.

- Supabase gives you the "request with email → I approve → they log in" flow
  with very little code.
- Keep model files on the VPS. Supabase Storage solves a problem you don't
  have (durable blob storage) and adds a download hop for every model load.
- Back up the VPS upload volume with `restic` or a provider snapshot.
- If you want zero external services, C is fine, but budget more time for
  auth correctness.

---

## 5. Target architecture

```
Browser ── HTTPS ──► Caddy/Nginx (TLS, rate limits, request-size limits)
   │  Supabase JS (login, JWT)          │
   │                                    ├─► /api/*       FastAPI   (verify JWT, check approved, owner checks)
   │                                    └─► /langgraph/* LangGraph (custom auth: JWT → user, owner-filtered threads)
   │                                                      │
   │                                                      ├─ LLM factory: loads user's encrypted key by user_id
   │                                                      └─ Model worker (sandbox): runs user .pkl, no network
   │
Supabase: auth.users, profiles(approved, role), llm_credentials(user_id, provider, model, enc_key)
VPS volumes: uploads/<user_id>/..., langgraph checkpoints (owner in metadata), backups
```

Admin approval flow:

1. The user signs up with email and confirms it. `profiles.approved = false`.
2. You get a notification (a Supabase webhook or DB trigger → email, or just
   check an admin page).
3. You flip `approved = true` on the admin page (role-checked server-side).
4. On next login, the user is sent to the **LLM settings** page: pick a
   provider, model, and key. Save stores only the encrypted key.
5. The chat and upload UI unlock only when `approved` is true **and** an LLM
   config exists (or a shared admin key is assigned).

---

## 6. Phased plan

| Phase | Goal | Work | Safe for |
|-------|------|------|----------|
| **0. Harden the box** (~1 day) | VPS baseline | Dedicated VPS (≥8 GB RAM for torch/transformers), firewall with only 80/443/SSH, SSH keys only, unattended upgrades, Caddy auto-TLS, ports 8001/8123 bound to localhost (already done), backups, no unrelated secrets on the host | — |
| **1. Invite-only gate** (1–2 days) | Get people using it | Option D *or* Supabase login in the frontend + JWT check in nginx/FastAPI/LangGraph; shared admin LLM key; rate limits; `/title` behind auth | **A few trusted users** (you'd give them SSH) |
| **2. Multi-tenancy** (1–2 weeks) | Isolation between users | `owner_id` everywhere; per-user active model; per-user upload dirs; LangGraph custom auth with owner filters; admin approval page; quotas; delete-my-account; tests for cross-user access (A can't read B) | **Approved, semi-trusted users** |
| **3. BYOK** (3–5 days) | Users bring their own LLM | Unify the 3 LLM factories; encrypted credential table; provider allowlist / SSRF guard; key never in LangGraph config/state; masked display; per-user LLM name in message metadata | Same as Phase 2 |
| **4. Safe execution** (2–4 weeks) | Open sign-up | Sandboxed model worker or safe-format-only uploads for non-admins; `/upload/inspect` inside the sandbox; resource limits; abuse monitoring | **Public users** |

Do **not** skip Phase 4 if "everyone" really means the public internet.

---

## 7. Gotchas specific to this codebase

- `/upload/inspect` executes the uploaded file. It must be sandboxed or gated
  the same way `/upload` is.
- LLM settings are read in **three** places (`llm_factory.py`, `nodes.py`
  `_invoke_openai_compatible`, `title.py` `_create_llm`). BYOK must replace
  all three.
- `selected_model_id` is injected into tool calls before `ToolNode` (root
  `AGENTS.md`). With multi-tenancy, the tool must also verify that the
  resolved model belongs to the run's user. Otherwise a prompt like "use
  model <other UUID>" crosses tenants.
- The evaluation harness assumes an open `/models` catalog on 8001/8123. It
  will need a service token or test user once auth exists. Update
  `evaluation/` and `scripts/staging-smoke.sh`.
- One agent container in the in-memory runtime caps concurrency. Moving to the
  Postgres-backed LangGraph runtime may require a license key for self-hosted
  production **[unverified: current LangGraph licensing for self-hosted
  servers]**. Check this before planning on scale-out.
- The frontend builds the LangGraph URL at build time
  (`VITE_LANGGRAPH_API_URL`). The SDK `Client` must send the Supabase JWT as
  a header on every call (`defaultHeaders` / `onRequest`)
  **[unverified: @langchain/langgraph-sdk option name]**.

---

## 8. Verdict

| Question | Answer |
|----------|--------|
| Is approval-gated email login a good idea? | **Yes.** It's the right control for a research demo and cheap with Supabase Auth. |
| Is BYOK a good idea? | **Yes**, it removes your LLM cost. But only with encrypted storage, keys kept out of LangGraph state, and an SSRF guard on base URLs. |
| Supabase for storing uploaded XAI models? | **No.** Use Supabase for auth (and optionally user tables); keep model files on the VPS. |
| Can "everyone" use it safely after these steps? | **Only after Phase 4.** Until then, every approved user effectively has code execution on the VPS. Approve accordingly. |
| Smallest safe first step? | Phase 0 + Phase 1 with a short list of trusted users, then Phase 2 before inviting anyone you don't know personally. |
