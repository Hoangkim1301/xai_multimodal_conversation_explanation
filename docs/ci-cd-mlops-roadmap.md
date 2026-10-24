# CI/CD and MLOps Roadmap

## Purpose

Make the SIMXAI repository releasable through a measurable, secure, and recoverable software and ML delivery process.

This roadmap is intentionally sized for the current limited-user, single-node deployment. It does not require Kubernetes, horizontal scaling, or a platform rewrite.

## Current baseline

The existing GitHub Actions workflow:

- runs on pull requests, pushes to `main`, and `v*` tags;
- runs backend tests, frontend tests/build, and evaluation tests;
- builds and publishes backend/frontend images to GHCR;
- publishes commit-based image tags and `latest`.

The current workflow does not yet provide all of the following:

- enforced branch protection and review gates;
- formatting, lint, type, and static-analysis gates;
- dependency, secret, and code-security scanning;
- container vulnerability scanning;
- SBOM and image provenance attestations;
- automated staging deployment;
- authenticated browser/SSE release smoke testing;
- tested production rollback and release evidence.

### Current implementation step

Validation is defined once in `.github/workflows/reusable-validation.yml`
(Python quality, frontend quality, backend tests, evaluation tests). The
`Container Images` workflow calls it as `validate`, and image builds depend on
it. `quality-security.yml` keeps the full-history Gitleaks scan.

- Python quality: dependency install, `pip check`, compilation, and
  repository-wide Ruff lint and formatting checks for `backend/`,
  `evaluation/`, and `scripts/`;
- frontend quality: ESLint, tests, build, and a production dependency audit
  with `npm audit --omit=dev --audit-level=high`;
- full-history Gitleaks scanning and immutable SHA-pinned actions in the
  reusable workflow.

Staging deployment (`deploy-staging.yml`) first runs `verify-required-ci`,
which uses `scripts/ci/verify-required-workflows.sh` to require successful
`container-images.yml` and `quality-security.yml` runs for the exact commit SHA
(waiting up to 20 minutes for in-progress runs).

Python and frontend type checks, full Python/npm dependency audits, CodeQL,
and pull-request dependency review are not yet wired into CI. A full npm audit
currently reports high-severity advisories in the development dependency tree;
the proposed fixes require major Vite/Tailwind upgrades and must be compatibility
tested before that broader audit becomes a merge gate. Automatic Dependabot
update PRs are intentionally out of scope; this does not remove the need for
vulnerability scanning.

GitHub repository settings still need to require the relevant checks on
`main`, enable code-owner/review and conversation-resolution rules, and enable
secret-scanning push protection where available. These controls are not
represented by workflow YAML alone.

The deployment issues already covering authentication, HTTPS, secrets, backup/restore, rollback, LLM readiness, monitoring, and admin configuration should remain separate and are referenced from the parent issue.

## Target delivery flow

```
Pull request
  -> quality/tests/security checks
  -> Docker build and vulnerability scan without publish
  -> required reviews and required status checks

main
  -> build once
  -> scan + SBOM + provenance
  -> publish immutable image digest
  -> deploy staging
  -> health/API/browser/SSE/XAI smoke tests

release tag or approved manual run
  -> promote the tested digest
  -> protected production approval
  -> deploy
  -> post-deploy smoke test
  -> documented rollback if unhealthy

nightly
  -> full deterministic evaluation
  -> live staging LLM evaluation
  -> representative multimodal XAI checks
  -> performance/resource/backup verification
```

## Workstreams

### A. PR quality and security gates

- Keep repository-wide Python Ruff lint and formatting checks; add strict type
  checks after existing typing debt is resolved without behavior changes.
- Add JavaScript linting and dependency checks.
- Keep backend, frontend, evaluation, and contract tests as required checks.
- Enable CodeQL, secret scanning, dependency review, and vulnerability audits.
  Automatic dependency-update PRs are not configured.
- Pin third-party GitHub Actions to reviewed immutable references where practical.
- Configure `main` branch protection, code-owner review, conversation resolution, and no direct bypass.

### B. Container supply chain

- Build backend and frontend images without publishing on pull requests.
- Scan images for OS and application dependency vulnerabilities.
- Generate an SBOM for each image.
- Generate build provenance/attestations.
- Record image digest, source commit, workflow run, and release metadata.
- Use immutable `sha-<commit>` or release tags for deployment; keep `latest` for convenience only.

### C. Staging and release verification

- Deploy the exact published image digest to a staging environment.
- Verify frontend, FastAPI, and LangGraph health endpoints.
- Verify authenticated browser/SSE behavior through the real proxy.
- Verify the configured LLM endpoint, provider protocol, model ID, streaming, and tool calling.
- Run representative tabular, text, and image XAI cases using the declared model catalog.
- Publish a release report containing test results, image digests, evaluation run IDs, and known limitations.
- Require approval before production deployment.
- Test forward deployment and rollback while preserving persistent volumes.

### D. Evaluation and MLOps evidence

- Run deterministic agent/tool-contract evaluation on every pull request.
- Run the release evaluation suite against staging before production.
- Run full and extreme diagnostic suites on a schedule, outside normal PR gating.
- Record tool selection, routing, arguments, grounding, clarification, errors, latency, and coverage.
- Track the distinction between agent behavior, classifier/XAI correctness, and deployment health.
- Add model/data/version identifiers to evaluation artifacts.
- Add regression checks for representative supported model families and modalities.

### E. Operations and recovery

Coordinate with the existing deployment issues for:

- authentication and server-side ownership checks;
- HTTPS and secure ingress;
- protected secret handling and rotation;
- resource limits, log retention, monitoring, and alerting;
- backup and restore of persistent volumes;
- external LLM readiness;
- immutable image selection and rollback;
- admin-only deployment/model configuration.

## Suggested acceptance criteria

The roadmap is complete when:

- pull requests cannot merge with failed required quality, test, or security gates;
- every released image has a traceable commit, digest, SBOM, and provenance record;
- staging verification proves the real application path, not only container health;
- the release report contains exact evaluation IDs and per-suite results;
- production deployment requires explicit approval;
- rollback and volume-preserving recovery have been exercised;
- scheduled checks detect dependency, evaluation, performance, or operational regressions.

## MLOps learning outcome

This roadmap covers important MLOps foundations:

- reproducible builds and releases;
- model/data/version traceability;
- automated evaluation;
- deployment promotion;
- monitoring and rollback;
- security and governance.

It is not the entire MLOps discipline. Later MLOps work may include model registry/versioning, dataset lineage, drift monitoring, experiment tracking, model quality monitoring, approval workflows, and retraining pipelines. Those should be added only when the product has real model-update and production-data requirements.
