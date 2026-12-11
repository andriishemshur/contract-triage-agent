"""Skill library: load skills.yaml once at startup and fail fast on any mistake."""

import inspect
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from triage.models import SkillSpec
from triage.skills import TOOLS


class RegistryError(Exception):
    """skills.yaml is invalid. Raised at startup, never mid-run."""


class Skill:
    """A validated skill: its YAML spec plus the Python function that implements it."""

    def __init__(self, spec: SkillSpec, func: Callable[..., Any]) -> None:
        self.spec = spec
        self.func = func

    @property
    def name(self) -> str:
        return self.spec.name

    def run(self, args: dict[str, Any]) -> Any:
        return self.func(**args)

    def as_tool(self) -> dict[str, Any]:
        """Anthropic tool definition, passed to model.bind_tools()."""
        return {"name": self.name, "description": self.spec.description, "input_schema": self.spec.args_schema}


class SkillRegistry:
    def __init__(self, skills: list[Skill]) -> None:
        self._skills = {s.name: s for s in skills}

    @classmethod
    def from_yaml(
        cls, path: str | Path = "skills.yaml", tools: dict[str, Callable[..., Any]] | None = None
    ) -> "SkillRegistry":
        """`tools` is the allow-list this file may reference; default: the contract-triage TOOLS."""
        tools = TOOLS if tools is None else tools
        try:
            raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError) as e:
            raise RegistryError(f"{path}: cannot read: {e}") from e
        if not isinstance(raw, dict) or not isinstance(raw.get("skills"), list) or not raw["skills"]:
            raise RegistryError(f"{path}: expected a non-empty top-level 'skills:' list")

        skills: list[Skill] = []
        for i, entry in enumerate(raw["skills"], start=1):
            try:
                spec = SkillSpec.model_validate(entry)
            except ValidationError as e:
                raise RegistryError(f"{path}: skill #{i}: {e}") from e
            if spec.tool not in tools:
                raise RegistryError(f"{path}: skill '{spec.name}': unknown tool '{spec.tool}', known: {sorted(tools)}")
            if any(s.name == spec.name for s in skills):
                raise RegistryError(f"{path}: duplicate skill name '{spec.name}'")
            _check_args(spec, tools[spec.tool])
            skills.append(Skill(spec, tools[spec.tool]))
        return cls(skills)

    def get(self, name: str) -> Skill | None:
        return self._skills.get(name)

    def __iter__(self) -> Iterator[Skill]:
        return iter(self._skills.values())


def _check_args(spec: SkillSpec, func: Callable[..., Any]) -> None:
    """args_schema must describe exactly the function's parameters."""
    params = inspect.signature(func).parameters
    props = set(spec.args_schema.get("properties", {}))
    if props != set(params):
        raise RegistryError(
            f"skill '{spec.name}': args_schema properties {sorted(props)} "
            f"do not match {spec.tool}() parameters {sorted(params)}"
        )
    required = set(spec.args_schema.get("required", []))
    func_required = {n for n, p in params.items() if p.default is inspect.Parameter.empty}
    if required != func_required:
        raise RegistryError(
            f"skill '{spec.name}': args_schema required {sorted(required)} "
            f"!= {spec.tool}() required parameters {sorted(func_required)}"
        )
