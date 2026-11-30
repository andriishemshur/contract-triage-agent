"""Shared fixtures. No test here ever calls a real LLM.

Typical use in a test:

    def test_something(run_agent, sandbox):
        answer, asked = run_agent(
            script=[[("move_document", {"document": "doc_001.json", "target_folder": "rentals"})]],
            answers=[False],
        )
        assert ...

`script` is the list of model turns. Each turn is a list of (skill_name, args) tool calls;
a turn with no calls (or the end of the script) means the model gives its final answer.
`answers` are the human's replies to confirmations, in order (missing -> False).
`asked` is the list of confirmation requests the human saw: {"skill", "trust_level", "args"}.
"""

import json
import shutil
from pathlib import Path
from typing import Any

import pytest
import yaml
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

import triage.llm
import triage.runlog
import triage.skills
from triage.graph import build_graph, run_task
from triage.registry import SkillRegistry

ROOT = Path(__file__).resolve().parents[1]

Turn = list[tuple[str, dict[str, Any]]]


class FakeModel(BaseChatModel):
    """Chat model that replays a fixed script of tool calls instead of calling an API."""

    script: list[Turn]

    @property
    def _llm_type(self) -> str:
        return "fake"

    def bind_tools(self, tools: Any, **kwargs: Any) -> "FakeModel":
        return self

    def _generate(self, messages: Any, stop: Any = None, run_manager: Any = None, **kwargs: Any) -> ChatResult:
        calls = self.script.pop(0) if self.script else []
        msg = AIMessage(
            content="" if calls else "done",
            tool_calls=[{"name": n, "args": a, "id": f"call_{len(messages)}_{i}"} for i, (n, a) in enumerate(calls)],
        )
        return ChatResult(generations=[ChatGeneration(message=msg)])


@pytest.fixture(autouse=True)
def sandbox(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Every test works on a copy of data/inbox in tmp_path; the real repo files are never touched."""
    shutil.copytree(ROOT / "data" / "inbox", tmp_path / "data" / "inbox")
    monkeypatch.setattr(triage.skills, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(triage.skills, "OUTBOX_DIR", tmp_path / "outbox")
    monkeypatch.setattr(triage.runlog, "LOG_PATH", tmp_path / "logs" / "run.jsonl")

    def no_llm() -> None:
        raise AssertionError("a test tried to call the real LLM")

    monkeypatch.setattr(triage.llm, "get_model", no_llm)
    monkeypatch.setattr(triage.skills, "get_model", no_llm)
    return tmp_path


@pytest.fixture
def registry() -> SkillRegistry:
    return SkillRegistry.from_yaml(ROOT / "skills.yaml")


@pytest.fixture
def run_agent(registry: SkillRegistry):
    def run(script: list[Turn], answers: list[Any] | None = None) -> tuple[str, list[dict[str, Any]]]:
        pending = list(answers or [])
        asked: list[dict[str, Any]] = []

        def confirm(request: dict[str, Any]) -> Any:
            asked.append(request)
            return pending.pop(0) if pending else False

        graph = build_graph(registry, model=FakeModel(script=list(script)))
        return run_task(graph, "test task", confirm), asked

    return run


@pytest.fixture
def skills_config() -> dict[str, Any]:
    """The real skills.yaml as a dict, to mutate into invalid variants."""
    return yaml.safe_load((ROOT / "skills.yaml").read_text(encoding="utf-8"))


@pytest.fixture
def write_skills(tmp_path: Path):
    """Write a (mutated) config dict to a YAML file and return its path."""

    def write(config: dict[str, Any]) -> Path:
        path = tmp_path / "skills_test.yaml"
        path.write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")
        return path

    return write


def files_under(root: Path) -> list[str]:
    """Sorted relative paths of all files, to compare 'before' and 'after'."""
    return sorted(str(p.relative_to(root)) for p in root.rglob("*") if p.is_file())


def log_events(sandbox: Path) -> list[dict[str, Any]]:
    path = sandbox / "logs" / "run.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []
