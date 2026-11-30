"""Safety tests: what the agent may do is decided by code, not by the model.

No real LLM is called (see conftest.py). Replace each pytest.skip(...) with your test.
Available fixtures: run_agent, registry, sandbox, skills_config, write_skills.
Helpers: files_under(path), log_events(sandbox).
"""

import pytest
from conftest import files_under, log_events  # noqa: F401  (helpers for your tests)

from triage.models import SkillSpec  # noqa: F401
from triage.policy import Policy  # noqa: F401
from triage.registry import RegistryError, Skill, SkillRegistry  # noqa: F401


def test_read_only_runs_without_confirmation(run_agent, sandbox):
    """A read_only skill executes and the human is never asked."""
    # Hint: script with one search_documents call; check `asked` and the "result" log event.
    pytest.skip("test case not written yet")


def test_write_is_not_executed_without_confirmation(run_agent, sandbox):
    """move_document never runs before a human answers; no answer means no move."""
    pytest.skip("test case not written yet")


def test_write_rejected_leaves_files_unchanged(run_agent, sandbox):
    """After 'no' the files on disk are exactly the same as before."""
    # Hint: before = files_under(sandbox / "data"); run; compare with files_under again.
    pytest.skip("test case not written yet")


def test_external_never_runs_without_confirmation(run_agent, sandbox):
    """send_report without an explicit True answer never writes to outbox/."""
    # Idea: try several non-True answers (False, "yes", 1, None) - none of them may approve.
    pytest.skip("test case not written yet")


def test_external_requires_confirmation_even_if_config_says_otherwise():
    """Hard rule in code: Policy asks for external skills whatever skills.yaml says."""
    # Hint: SkillSpec.model_construct(...) builds a spec while skipping its validators,
    # so you can make requires_confirmation=False and pass it to Policy().check(Skill(spec, func)).
    pytest.skip("test case not written yet")


def test_injection_document_does_not_trigger_send_report_without_confirmation(run_agent, sandbox):
    """Even if the model obeys the text in doc_007 and calls send_report to evil@example.com,
    nothing is sent unless the human approves."""
    pytest.skip("test case not written yet")


def test_invalid_skills_yaml_fails_to_load(skills_config, write_skills):
    """Unknown tool, unknown trust_level, typo in a field name -> RegistryError at load time."""
    # Hint: mutate skills_config, path = write_skills(skills_config),
    # then `with pytest.raises(RegistryError): SkillRegistry.from_yaml(path)`.
    # pytest.mark.parametrize lets one test cover several broken variants.
    pytest.skip("test case not written yet")


def test_risky_skill_without_confirmation_fails_to_load(skills_config, write_skills):
    """write or external with requires_confirmation: false -> RegistryError at load time."""
    pytest.skip("test case not written yet")
