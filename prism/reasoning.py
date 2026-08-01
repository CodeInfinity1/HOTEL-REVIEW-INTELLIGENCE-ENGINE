"""Optional LLM reasoning layer.

Produces a natural-language elaboration of the deterministic contradiction
tag that :mod:`prism.decision` already computes; never overrides, re-ranks,
or replaces that tag, and never sees raw review text.

Public surface:
    build_reasoner()                     -> Reasoner | None
    build_contradiction_prompt(...)      -> str
    explain_contradiction(reasoner, ...) -> str | None
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Protocol

from prism import config
from prism.logging_utils import get_logger

logger = get_logger(__name__)


class Reasoner(Protocol):
    """Anything with a ``generate(prompt) -> str`` method satisfies this protocol."""

    def generate(self, prompt: str) -> str: ...


def _huggingface_hub_available() -> bool:
    try:
        import huggingface_hub  # noqa: F401
    except ImportError:
        return False
    return True


@dataclass
class HuggingFaceReasoner:
    """Thin wrapper over ``huggingface_hub.InferenceClient``."""

    model: str
    token: Optional[str] = field(default=None, repr=False)
    provider: str = config.HF_PROVIDER

    def generate(self, prompt: str) -> str:
        """Chat-completions API first, falling back to legacy text-generation if the model/provider doesn't support it."""
        from huggingface_hub import InferenceClient

        client = InferenceClient(
            model=self.model, provider=self.provider, token=self.token,  # type: ignore[arg-type]
            timeout=config.HF_TIMEOUT_SECONDS,
        )
        try:
            return self._generate_chat(client, prompt)
        except ValueError as exc:
            if "Supported task: text-generation" not in str(exc):
                raise
            logger.info(
                "%s on provider %s only supports the legacy text-generation task; falling back.",
                self.model, self.provider,
            )
            return self._generate_text_completion(client, prompt)

    def _generate_chat(self, client: Any, prompt: str) -> str:
        response = client.chat_completion(
            messages=[{"role": "user", "content": prompt}],
            max_tokens=config.HF_MAX_NEW_TOKENS,
            temperature=config.HF_TEMPERATURE if config.HF_TEMPERATURE > 0 else None,
        )
        return str(response.choices[0].message.content or "")

    def _generate_text_completion(self, client: Any, prompt: str) -> str:
        response = client.text_generation(
            prompt,
            max_new_tokens=config.HF_MAX_NEW_TOKENS,
            do_sample=config.HF_TEMPERATURE > 0,
        )
        return str(response)


def build_reasoner() -> Optional[Reasoner]:
    """``None`` if ``config.HF_MODEL`` is unset or ``huggingface_hub`` is unavailable. Never raises."""
    if not config.HF_MODEL:
        logger.info("HF_MODEL not configured; LLM contradiction elaboration disabled.")
        return None
    if not _huggingface_hub_available():
        logger.warning("huggingface_hub not installed; LLM contradiction elaboration disabled.")
        return None
    return HuggingFaceReasoner(model=config.HF_MODEL, token=config.HF_TOKEN, provider=config.HF_PROVIDER)


_PROMPT_TEMPLATE = (
    "Hotel {hotel_id}, aspect '{aspect}'. Evidence:\n"
    "{evidence_lines}\n"
    "Deterministic contradiction category: {tag}.\n"
    "In one sentence, explain this contradiction using only the evidence "
    "above and cite the evidence ids in parentheses."
)


def build_contradiction_prompt(
    hotel_id: str, aspect: str, tag: str, evidence_rows: list[dict[str, Any]]
) -> str:
    """Deterministic prompt built only from structured evidence fields, sorted by ``evidence_id``."""
    ordered = sorted(evidence_rows, key=lambda r: r["evidence_id"])
    evidence_lines = "\n".join(
        f"  - {r['evidence_id']}: polarity={r['polarity']:+d}, date={r['review_date']}"
        for r in ordered
    )
    return _PROMPT_TEMPLATE.format(hotel_id=hotel_id, aspect=aspect, evidence_lines=evidence_lines, tag=tag)


def explain_contradiction(
    reasoner: Optional[Reasoner],
    hotel_id: str,
    aspect: str,
    tag: str,
    evidence_rows: list[dict[str, Any]],
) -> Optional[str]:
    """Best-effort elaboration text, or ``None`` on any failure. Never raises."""
    if reasoner is None or not evidence_rows:
        return None
    try:
        prompt = build_contradiction_prompt(hotel_id, aspect, tag, evidence_rows)
        text = reasoner.generate(prompt)
    except Exception as exc:
        logger.warning(
            "LLM reasoning call failed for %s/%s; no elaboration text produced. %s: %s",
            hotel_id, aspect, type(exc).__name__, exc,
        )
        return None
    text = (text or "").strip()
    return text or None
