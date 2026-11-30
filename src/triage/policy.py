"""What the agent may do is decided here, in code. The model only proposes."""

from typing import Literal

from triage.registry import Skill

Verdict = Literal["allow", "confirm", "deny"]


class Policy:
    def check(self, skill: Skill | None) -> Verdict:
        if skill is None:
            return "deny"  # the model asked for a skill that is not in the registry
        spec = skill.spec
        # Hard rule: external actions always need a human, whatever skills.yaml says.
        if spec.trust_level == "external":
            return "confirm"
        # Second line of defence: the registry already rejects write without
        # confirmation, but policy does not trust the config either.
        if spec.trust_level == "write" or spec.requires_confirmation:
            return "confirm"
        return "allow"
