"""Skill-selection eval: for each task, does the real model pick the expected FIRST skill?

Calls the real LLM (costs money, needs ANTHROPIC_API_KEY). Not run in CI.
Only the first router decision is evaluated, so no skill is ever executed.

Usage (from the repository root):
    python evals/run_evals.py [--cases evals/cases.yaml] [--skills skills.yaml]
"""

import argparse
import os
import sys
from pathlib import Path

import yaml
from langchain_core.messages import HumanMessage

from triage.graph import route, router_llm
from triage.llm import DEFAULT_MODEL, get_model
from triage.registry import SkillRegistry

NONE = "none"  # expected_skill for tasks where the agent should call no tool at all


def load_cases(path: Path, skill_names: set[str]) -> list[dict[str, str]]:
    """Fail fast on a broken case file, before any paid model call."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    cases = raw.get("cases") if isinstance(raw, dict) else None
    if not isinstance(cases, list) or not cases:
        sys.exit(f"{path}: expected a non-empty top-level 'cases:' list")
    allowed = skill_names | {NONE}
    for i, case in enumerate(cases, start=1):
        if not isinstance(case, dict) or set(case) != {"task", "expected_skill"}:
            sys.exit(f"{path}: case #{i} must have exactly the keys 'task' and 'expected_skill'")
        if case["expected_skill"] not in allowed:
            sys.exit(f"{path}: case #{i}: unknown expected_skill '{case['expected_skill']}', allowed: {sorted(allowed)}")
    return cases


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cases", type=Path, default=Path("evals/cases.yaml"))
    parser.add_argument("--skills", type=Path, default=Path("skills.yaml"))
    args = parser.parse_args()

    registry = SkillRegistry.from_yaml(args.skills)
    cases = load_cases(args.cases, {s.name for s in registry})
    get_model()  # loads .env, so TRIAGE_MODEL below reflects the model actually used
    llm = router_llm(registry)
    print(f"model: {os.environ.get('TRIAGE_MODEL', DEFAULT_MODEL)}, cases: {len(cases)}\n")

    errors = []
    for i, case in enumerate(cases, start=1):
        ai = route(llm, [HumanMessage(case["task"])])
        got = ai.tool_calls[0]["name"] if ai.tool_calls else NONE
        ok = got == case["expected_skill"]
        print(f"[{'ok' if ok else 'FAIL'}] #{i} expected={case['expected_skill']} got={got}")
        if not ok:
            errors.append((i, case, got))

    correct = len(cases) - len(errors)
    print(f"\nSkill-selection accuracy: {correct}/{len(cases)} = {correct / len(cases):.0%}")
    if errors:
        print("\nErrors:")
        for i, case, got in errors:
            print(f"  #{i} {case['task']!r}\n      expected {case['expected_skill']}, got {got}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
