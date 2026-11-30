"""CLI: python -m triage "task" — runs the agent and asks for confirmation in the terminal."""

import argparse
import sys
from typing import Any

from triage.graph import build_graph, run_task
from triage.registry import RegistryError, SkillRegistry

YES = {"y", "yes", "д", "да"}


def confirm_in_terminal(request: dict[str, Any]) -> bool:
    """Show the exact skill and arguments; only an explicit yes approves."""
    print(f"\n=== Confirmation required: {request['skill']} (trust level: {request['trust_level']}) ===")
    for name, value in request["args"].items():
        text = str(value)
        if "\n" in text:
            print(f"  {name}:")
            print("    " + text.replace("\n", "\n    "))
        else:
            print(f"  {name}: {text}")
    try:
        answer = input("Approve? [y/N]: ")
    except EOFError:  # no terminal input (closed stdin) -> treat as "no"
        answer = ""
    approved = answer.strip().lower() in YES
    print("-> approved" if approved else "-> rejected")
    return approved


def main() -> int:
    parser = argparse.ArgumentParser(prog="python -m triage", description="Contract triage agent")
    parser.add_argument("task", help='task in natural language, e.g. "move Alfa rental contracts to rentals"')
    parser.add_argument("--skills", default="skills.yaml", help="path to the skill library (default: skills.yaml)")
    args = parser.parse_args()

    try:
        registry = SkillRegistry.from_yaml(args.skills)  # fail fast before any model call
    except RegistryError as e:
        print(f"Invalid skill library: {e}", file=sys.stderr)
        return 2

    answer = run_task(build_graph(registry), args.task, confirm_in_terminal)
    print(f"\n{answer}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
