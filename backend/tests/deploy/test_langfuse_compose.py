"""Guards for the local Langfuse stack: localhost-only, pinned, telemetry off."""

import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[3]
COMPOSE = ROOT / "langfuse" / "compose.yaml"
ENV_EXAMPLE = ROOT / "langfuse" / ".env.example"
INIT_SCRIPT = ROOT / "scripts" / "langfuse-init-env.ps1"


@pytest.fixture(scope="module")
def compose() -> dict:
    return yaml.safe_load(COMPOSE.read_text(encoding="utf-8"))


def test_stack_has_the_expected_services_and_no_ai_gateway(compose):
    assert compose["name"] == "simxai-langfuse"
    assert set(compose["services"]) == {
        "langfuse-worker",
        "langfuse-web",
        "clickhouse",
        "minio",
        "redis",
        "postgres",
    }


def test_every_published_port_is_bound_to_localhost(compose):
    for name, service in compose["services"].items():
        for port in service.get("ports", []):
            assert str(port).startswith("127.0.0.1:"), f"{name} publishes {port} on all interfaces"


def test_images_are_pinned_and_skip_the_adoption_measuring_registry(compose):
    images = {name: service["image"] for name, service in compose["services"].items()}
    assert not any("docker.langfuse.com" in image for image in images.values())
    for name in ("minio", "redis", "postgres"):
        assert re.search(r"@sha256:[0-9a-f]{64}$", images[name]), f"{name} is not pinned by digest"
    assert re.search(r":\d+(\.\d+)+$", images["clickhouse"])
    for name in ("langfuse-web", "langfuse-worker"):
        match = re.search(r"\$\{LANGFUSE_IMAGE_TAG:-(\d+)\.(\d+)\.(\d+)\}$", images[name])
        assert match, f"{name} must default to an exact release tag"
        assert tuple(int(part) for part in match.groups()) >= (4, 59, 0), (
            f"{name} must be at least 4.59.0, the minimum self-hosted server for Python SDK v5"
        )


@pytest.mark.parametrize("service", ["langfuse-web", "langfuse-worker"])
def test_telemetry_defaults_to_off(compose, service):
    environment = compose["services"][service]["environment"]
    assert environment["TELEMETRY_ENABLED"] == "${TELEMETRY_ENABLED:-false}"


def test_env_example_lists_every_key_the_generator_writes():
    generated = set(re.findall(r'"([A-Z][A-Z0-9_]*)=', INIT_SCRIPT.read_text(encoding="utf-8")))
    documented = set(
        re.findall(r"^([A-Z][A-Z0-9_]*)=", ENV_EXAMPLE.read_text(encoding="utf-8"), flags=re.M)
    )
    assert generated
    assert generated == documented
