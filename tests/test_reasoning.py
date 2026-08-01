"""Unit tests for prism.reasoning (Phase P6's optional LLM reasoning layer).

Every test here runs fully offline: HuggingFaceReasoner.generate is never
invoked with a real network call -- tests either leave HF_MODEL unset (the
default; reasoning disabled) or inject a hand-written mock Reasoner. No test
in this module may require network access or a real Hugging Face credential.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from prism import config, reasoning


# --------------------------------------------------------------------------
# Credential hygiene
# --------------------------------------------------------------------------
def test_huggingface_reasoner_repr_never_includes_the_token():
    """Regression: a bare dataclass repr would print the real HF_TOKEN in
    plaintext -- in a traceback, a debug print, or a verbose log line. This
    is exactly the exposure the token field exists to avoid."""
    reasoner = reasoning.HuggingFaceReasoner(model="some-org/some-model", token="hf_super_secret_value")
    assert "hf_super_secret_value" not in repr(reasoner)
    assert "hf_super_secret_value" not in str(reasoner)


# --------------------------------------------------------------------------
# build_reasoner — graceful degradation ("missing credentials fail cleanly")
# --------------------------------------------------------------------------
def test_build_reasoner_returns_none_when_hf_model_unset(monkeypatch):
    monkeypatch.setattr(config, "HF_MODEL", None)
    assert reasoning.build_reasoner() is None


def test_build_reasoner_returns_none_when_huggingface_hub_missing(monkeypatch):
    monkeypatch.setattr(config, "HF_MODEL", "some-org/some-model")
    monkeypatch.setattr(reasoning, "_huggingface_hub_available", lambda: False)
    assert reasoning.build_reasoner() is None


def test_build_reasoner_returns_reasoner_when_configured_and_available(monkeypatch):
    monkeypatch.setattr(config, "HF_MODEL", "some-org/some-model")
    monkeypatch.setattr(config, "HF_TOKEN", "hf_fake_token")
    monkeypatch.setattr(reasoning, "_huggingface_hub_available", lambda: True)
    reasoner = reasoning.build_reasoner()
    assert isinstance(reasoner, reasoning.HuggingFaceReasoner)
    assert reasoner.model == "some-org/some-model"
    assert reasoner.token == "hf_fake_token"


def test_build_reasoner_uses_configured_provider(monkeypatch):
    monkeypatch.setattr(config, "HF_MODEL", "some-org/some-model")
    monkeypatch.setattr(config, "HF_PROVIDER", "together")
    monkeypatch.setattr(reasoning, "_huggingface_hub_available", lambda: True)
    reasoner = reasoning.build_reasoner()
    assert reasoner.provider == "together"


def test_huggingface_reasoner_generate_passes_provider_to_client(monkeypatch):
    """Regression: an unpinned provider leaves huggingface_hub's ambiguous
    multi-provider auto-selection in charge, which fails outright for any
    model not hosted by one of the handful of auto-routable third-party
    partners -- a common real-world cause of a 100%-failure-rate LLM layer
    that has nothing to do with credentials. Pin a provider explicitly."""
    captured = {}

    class _FakeClient:
        def __init__(self, model, provider=None, token=None, timeout=None):
            captured["provider"] = provider

        def chat_completion(self, messages, **kwargs):
            return _chat_response("ok")

    monkeypatch.setattr("huggingface_hub.InferenceClient", _FakeClient)
    reasoner = reasoning.HuggingFaceReasoner(model="some-org/some-model", provider="hf-inference")
    reasoner.generate("a prompt")
    assert captured["provider"] == "hf-inference"


# --------------------------------------------------------------------------
# generate() API dispatch: conversational (chat_completion) primary,
# text_generation fallback for providers/models that only support it.
#
# Root cause this covers (real, reproduced): huggingface_hub's InferenceClient
# validates task support client-side (inference/_providers/_common.py's
# _prepare_mapping_info) and raises a plain ValueError --
#   f"Model {model} is not supported for task {self.task} and provider "
#   f"{self.provider}. Supported task: {provider_mapping.task}."
# -- *before* any network call, whenever the requested task doesn't match
# what that (model, provider) pair actually supports. Llama-3.1-8B-Instruct
# on featherless-ai supports only "conversational", not "text-generation".
# --------------------------------------------------------------------------
def _chat_response(content):
    """Mimics huggingface_hub's ChatCompletionOutput attribute shape
    (response.choices[0].message.content) with no custom classes needed."""
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])


class _DispatchClient:
    """Records every call; chat_completion raises the exact ValueError
    huggingface_hub raises for a task/provider mismatch unless
    ``chat_supported`` is True."""

    def __init__(self, chat_supported=True, chat_error_task="text-generation"):
        self.chat_supported = chat_supported
        self.chat_error_task = chat_error_task
        self.calls = []

    def chat_completion(self, messages, **kwargs):
        self.calls.append(("chat_completion", messages, kwargs))
        if not self.chat_supported:
            raise ValueError(
                f"Model meta-llama/Llama-3.1-8B-Instruct is not supported for task chat-completion "
                f"and provider featherless-ai. Supported task: {self.chat_error_task}."
            )
        return _chat_response("chat response")

    def text_generation(self, prompt, **kwargs):
        self.calls.append(("text_generation", prompt, kwargs))
        return "text-generation response"


def _reasoner_with_client(monkeypatch, client):
    monkeypatch.setattr("huggingface_hub.InferenceClient", lambda **kwargs: client)
    return reasoning.HuggingFaceReasoner(model="meta-llama/Llama-3.1-8B-Instruct", provider="featherless-ai")


def test_generate_uses_chat_completion_as_primary_api(monkeypatch):
    client = _DispatchClient(chat_supported=True)
    reasoner = _reasoner_with_client(monkeypatch, client)
    result = reasoner.generate("a prompt")
    assert result == "chat response"
    assert [c[0] for c in client.calls] == ["chat_completion"]


def test_generate_sends_prompt_as_a_user_message(monkeypatch):
    client = _DispatchClient(chat_supported=True)
    reasoner = _reasoner_with_client(monkeypatch, client)
    reasoner.generate("explain this contradiction")
    _, messages, _ = client.calls[0]
    assert messages == [{"role": "user", "content": "explain this contradiction"}]


def test_generate_falls_back_to_text_generation_when_only_that_task_is_supported(monkeypatch):
    """The exact Featherless + Llama-3.1 failure mode, reproduced: chat_completion
    itself is unsupported for this (model, provider) and text-generation is
    the one that's supported -- verifies the *automatic* dispatch direction
    opposite the bug report (kept for symmetry/completeness)."""
    client = _DispatchClient(chat_supported=False, chat_error_task="text-generation")
    reasoner = _reasoner_with_client(monkeypatch, client)
    result = reasoner.generate("a prompt")
    assert result == "text-generation response"
    assert [c[0] for c in client.calls] == ["chat_completion", "text_generation"]


def test_generate_featherless_llama_3_1_end_to_end(monkeypatch):
    """The exact reported scenario: HF_PROVIDER=featherless-ai,
    HF_MODEL=meta-llama/Llama-3.1-8B-Instruct. chat_completion is the correct
    (and, with this fix, the *first*) API tried, so it succeeds directly --
    no ValueError, no fallback needed, matching real Featherless behavior for
    an instruction-tuned chat model."""
    client = _DispatchClient(chat_supported=True)
    reasoner = _reasoner_with_client(monkeypatch, client)
    result = reasoner.generate("Explain this contradiction using only the evidence above.")
    assert result == "chat response"
    assert [c[0] for c in client.calls] == ["chat_completion"]


def test_generate_does_not_fall_back_on_unrelated_value_error(monkeypatch):
    """A ValueError NOT matching the task/provider-mismatch pattern (e.g. a
    malformed request) must propagate, not silently trigger a
    text_generation retry that would only fail again for a different
    reason -- the fallback is specifically for task-capability mismatches."""
    class _BadRequestClient(_DispatchClient):
        def chat_completion(self, messages, **kwargs):
            self.calls.append(("chat_completion", messages, kwargs))
            raise ValueError("Bad request: invalid parameter 'max_tokens'.")

    client = _BadRequestClient()
    reasoner = _reasoner_with_client(monkeypatch, client)
    with pytest.raises(ValueError, match="Bad request"):
        reasoner.generate("a prompt")
    assert [c[0] for c in client.calls] == ["chat_completion"]


def test_generate_does_not_fall_back_on_non_value_error(monkeypatch):
    class _NetworkErrorClient(_DispatchClient):
        def chat_completion(self, messages, **kwargs):
            self.calls.append(("chat_completion", messages, kwargs))
            raise TimeoutError("request timed out")

    client = _NetworkErrorClient()
    reasoner = _reasoner_with_client(monkeypatch, client)
    with pytest.raises(TimeoutError):
        reasoner.generate("a prompt")


def test_generate_handles_none_message_content_gracefully(monkeypatch):
    """A response whose message content is None (e.g. a tool-call-only
    turn) must not raise -- explain_contradiction's str(...).strip() handles
    it, but generate() itself must return a str, never None, per its
    documented -> str contract."""
    client = _DispatchClient(chat_supported=True)
    client.chat_completion = lambda messages, **kwargs: _chat_response(None)
    reasoner = _reasoner_with_client(monkeypatch, client)
    result = reasoner.generate("a prompt")
    assert result == ""


def test_explain_contradiction_end_to_end_with_chat_completion_reasoner(monkeypatch):
    """Full integration through explain_contradiction (not just generate()
    in isolation) for the reported Featherless + Llama-3.1 configuration."""
    client = _DispatchClient(chat_supported=True)
    client.chat_completion = lambda messages, **kwargs: _chat_response(
        "Reviewers seeking quiet (R1#0) and nightlife (R2#1) rate this oppositely."
    )
    reasoner = _reasoner_with_client(monkeypatch, client)
    result = reasoning.explain_contradiction(reasoner, "H001", "quiet", "persona_valence", _EVIDENCE_ROWS)
    assert result == "Reviewers seeking quiet (R1#0) and nightlife (R2#1) rate this oppositely."


# --------------------------------------------------------------------------
# build_contradiction_prompt — deterministic, structured, evidence-only
# --------------------------------------------------------------------------
_EVIDENCE_ROWS = [
    {"evidence_id": "R2#1", "polarity": -1, "review_date": "2024-08-10"},
    {"evidence_id": "R1#0", "polarity": 1, "review_date": "2024-03-05"},
]


def test_build_contradiction_prompt_is_deterministic():
    p1 = reasoning.build_contradiction_prompt("H001", "quiet", "persona_valence", _EVIDENCE_ROWS)
    p2 = reasoning.build_contradiction_prompt("H001", "quiet", "persona_valence", _EVIDENCE_ROWS)
    assert p1 == p2


def test_build_contradiction_prompt_is_stable_regardless_of_input_order():
    reversed_rows = list(reversed(_EVIDENCE_ROWS))
    p1 = reasoning.build_contradiction_prompt("H001", "quiet", "persona_valence", _EVIDENCE_ROWS)
    p2 = reasoning.build_contradiction_prompt("H001", "quiet", "persona_valence", reversed_rows)
    assert p1 == p2


def test_build_contradiction_prompt_cites_every_evidence_id():
    prompt = reasoning.build_contradiction_prompt("H001", "quiet", "persona_valence", _EVIDENCE_ROWS)
    assert "R1#0" in prompt
    assert "R2#1" in prompt
    assert "H001" in prompt
    assert "quiet" in prompt
    assert "persona_valence" in prompt


def test_build_contradiction_prompt_never_contains_raw_review_text():
    rows_with_text_key = [{**r, "sentence_text": "SHOULD NOT LEAK INTO PROMPT"} for r in _EVIDENCE_ROWS]
    prompt = reasoning.build_contradiction_prompt("H001", "quiet", "persona_valence", rows_with_text_key)
    assert "SHOULD NOT LEAK INTO PROMPT" not in prompt


# --------------------------------------------------------------------------
# explain_contradiction — mocked inference, graceful failure
# --------------------------------------------------------------------------
class _FakeReasoner:
    def __init__(self, response=None, raise_error=False):
        self._response = response
        self._raise_error = raise_error
        self.last_prompt = None

    def generate(self, prompt: str) -> str:
        self.last_prompt = prompt
        if self._raise_error:
            raise RuntimeError("simulated inference failure")
        return self._response


def test_explain_contradiction_returns_none_without_reasoner():
    result = reasoning.explain_contradiction(None, "H001", "quiet", "persona_valence", _EVIDENCE_ROWS)
    assert result is None


def test_explain_contradiction_returns_none_without_evidence():
    fake = _FakeReasoner(response="some explanation")
    result = reasoning.explain_contradiction(fake, "H001", "quiet", "persona_valence", [])
    assert result is None


def test_explain_contradiction_uses_mocked_reasoner_output():
    fake = _FakeReasoner(response="Reviewers seeking quiet (R1#0) and nightlife (R2#1) rate this oppositely.")
    result = reasoning.explain_contradiction(fake, "H001", "quiet", "persona_valence", _EVIDENCE_ROWS)
    assert result == "Reviewers seeking quiet (R1#0) and nightlife (R2#1) rate this oppositely."
    assert "H001" in fake.last_prompt


def test_explain_contradiction_handles_malformed_empty_response():
    fake = _FakeReasoner(response="")
    result = reasoning.explain_contradiction(fake, "H001", "quiet", "persona_valence", _EVIDENCE_ROWS)
    assert result is None


def test_explain_contradiction_handles_malformed_none_response():
    fake = _FakeReasoner(response=None)
    result = reasoning.explain_contradiction(fake, "H001", "quiet", "persona_valence", _EVIDENCE_ROWS)
    assert result is None


def test_explain_contradiction_handles_whitespace_only_response():
    fake = _FakeReasoner(response="   \n  ")
    result = reasoning.explain_contradiction(fake, "H001", "quiet", "persona_valence", _EVIDENCE_ROWS)
    assert result is None


def test_explain_contradiction_handles_inference_exception_gracefully():
    fake = _FakeReasoner(raise_error=True)
    result = reasoning.explain_contradiction(fake, "H001", "quiet", "persona_valence", _EVIDENCE_ROWS)
    assert result is None


def test_explain_contradiction_logs_the_actual_exception(caplog):
    """Regression: a bare 'call failed' log with no exception detail is
    undiagnosable -- a real HF inference failure (bad model id, unsupported
    provider, auth error, rate limit) must be visible in the log, not
    silently reduced to 'no elaboration text produced.'"""
    fake = _FakeReasoner(raise_error=True)
    with caplog.at_level("WARNING", logger="prism.reasoning"):
        reasoning.explain_contradiction(fake, "H001", "quiet", "persona_valence", _EVIDENCE_ROWS)
    assert any("simulated inference failure" in record.message for record in caplog.records)


def test_explain_contradiction_never_raises_on_reasoner_failure():
    fake = _FakeReasoner(raise_error=True)
    try:
        reasoning.explain_contradiction(fake, "H001", "quiet", "persona_valence", _EVIDENCE_ROWS)
    except Exception as exc:  # pragma: no cover - the assertion is that this never happens
        pytest.fail(f"explain_contradiction must never raise, got {exc!r}")


def test_explain_contradiction_handles_malformed_evidence_row_gracefully():
    """explain_contradiction's docstring promises it never raises; a
    malformed evidence row (missing key or wrong type) must degrade to
    None, not propagate a KeyError/ValueError out of prompt construction."""
    fake = _FakeReasoner(response="should never be reached")
    malformed_rows = [{"evidence_id": "R1#0", "polarity": 1.5, "review_date": "2024-03-05"}]
    result = reasoning.explain_contradiction(fake, "H001", "quiet", "persona_valence", malformed_rows)
    assert result is None


def test_explain_contradiction_handles_missing_key_in_evidence_row():
    fake = _FakeReasoner(response="should never be reached")
    malformed_rows = [{"evidence_id": "R1#0"}]  # missing polarity/review_date
    result = reasoning.explain_contradiction(fake, "H001", "quiet", "persona_valence", malformed_rows)
    assert result is None
