"""Pydantic models: the skill definition from skills.yaml and LLM outputs."""

from datetime import date as Date
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

TrustLevel = Literal["read_only", "write", "external"]
ContractType = Literal["rental", "sale", "other"]


class SkillSpec(BaseModel):
    """One entry of skills.yaml. Unknown keys are an error (catches typos)."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    description: str = Field(min_length=1)
    tool: str
    trust_level: TrustLevel
    requires_confirmation: bool
    args_schema: dict[str, Any]

    @model_validator(mode="after")
    def _risky_skills_must_confirm(self) -> "SkillSpec":
        # First line of defence: refuse a config that says "write without asking".
        # policy.py enforces the same rule again at runtime (second line).
        if self.trust_level != "read_only" and not self.requires_confirmation:
            raise ValueError(
                f"skill '{self.name}': trust_level '{self.trust_level}' "
                "requires requires_confirmation: true"
            )
        if self.args_schema.get("type") != "object":
            raise ValueError(f"skill '{self.name}': args_schema.type must be 'object'")
        return self


class ContractFields(BaseModel):
    """What extract_fields returns. Optional fields: an NDA has no amount."""

    parties: list[str] = Field(min_length=2, description="Company names of all contract parties")
    contract_type: ContractType
    date: Date | None = Field(None, description="Signing date, ISO format YYYY-MM-DD")
    amount: float | None = Field(None, ge=0, description="Main amount (price, monthly rent)")
    currency: str | None = Field(None, pattern=r"^[A-Z]{3}$", description="ISO 4217 code, e.g. CZK")

    @model_validator(mode="after")
    def _amount_needs_currency(self) -> "ContractFields":
        if (self.amount is None) != (self.currency is None):
            raise ValueError("amount and currency must be both set or both empty")
        return self


class Classification(BaseModel):
    contract_type: ContractType
    reason: str = Field(description="One short sentence why")
