"""Grounded answer generation. The model may only use the numbered sources it is given and
must cite them; citations are then validated against what was actually retrieved."""

import logging
import re
from dataclasses import dataclass

import anthropic
from django.conf import settings
from opentelemetry import trace

from .retrieval import Hit

log = logging.getLogger(__name__)
tracer = trace.get_tracer(__name__)

NOT_FOUND = "I couldn't find that in the documents."
_CITE = re.compile(r"\[(\d+)\]")

SYSTEM_PROMPT = f"""You answer questions for a team using only the numbered sources provided in each request.

Rules:
- Use only facts stated in the sources. Do not add outside knowledge, even if you are confident.
- Cite every claim with the source number in square brackets, like [2]. Cite multiple sources as [1][3].
- If the sources do not contain the answer, reply with exactly: {NOT_FOUND}
- If sources conflict, say so and cite both.
- Be concise: a few sentences or a short list. No preamble."""


class GenerationError(Exception):
    """The answer backend failed in a way the caller should surface as 503."""


@dataclass
class Answer:
    text: str
    cited: list[int]  # 1-based source numbers that appear in the text and exist
    grounded: bool  # True if the answer cites at least one real source or correctly abstains
    model: str


def format_sources(hits: list[Hit]) -> str:
    parts = []
    for i, h in enumerate(hits, start=1):
        page = f' page="{h.chunk.page}"' if h.chunk.page else ""
        parts.append(f'<source id="{i}" title="{h.chunk.document.title}"{page}>\n{h.chunk.text}\n</source>')
    return "\n\n".join(parts)


def validate_citations(text: str, n_sources: int) -> tuple[str, list[int]]:
    """Drop citation markers that point at sources we never provided (a classic hallucination)."""
    valid: list[int] = []

    def keep(m):
        n = int(m.group(1))
        if 1 <= n <= n_sources:
            if n not in valid:
                valid.append(n)
            return m.group(0)
        return ""

    return _CITE.sub(keep, text).strip(), valid


class ClaudeGenerator:
    def __init__(self):
        cfg = settings.SANAD
        self.model, self.effort = cfg["CLAUDE_MODEL"], cfg["CLAUDE_EFFORT"]
        self.client = anthropic.Anthropic()

    def generate(self, question: str, hits: list[Hit]) -> str:
        try:
            response = self.client.beta.messages.create(
                model=self.model,
                max_tokens=16000,
                # If the model declines on safety grounds, the API retries on a fallback model in the
                # same call instead of returning nothing.
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
                output_config={"effort": self.effort},
                # The instructions never change, so they're cached across every question.
                system=[{"type": "text", "text": SYSTEM_PROMPT, "cache_control": {"type": "ephemeral"}}],
                messages=[
                    {
                        "role": "user",
                        "content": f"<sources>\n{format_sources(hits)}\n</sources>\n\nQuestion: {question}",
                    }
                ],
            )
        except anthropic.RateLimitError as exc:
            raise GenerationError("The answer service is busy; try again shortly.") from exc
        except (anthropic.APIStatusError, anthropic.APIConnectionError) as exc:
            log.warning("claude request failed: %s", exc)
            raise GenerationError("The answer service is unavailable.") from exc
        if response.stop_reason == "refusal":
            return NOT_FOUND
        return "".join(b.text for b in response.content if b.type == "text").strip()


class ExtractiveGenerator:
    """No-LLM fallback: quotes the top passage. Keeps the API usable without an API key."""

    model = "extractive"

    def generate(self, question: str, hits: list[Hit]) -> str:
        top = hits[0].chunk.text
        return f"{top[:600]}{'…' if len(top) > 600 else ''} [1]"


def get_generator():
    return ClaudeGenerator() if settings.SANAD["GENERATOR"] == "claude" else ExtractiveGenerator()


def answer(question: str, hits: list[Hit], generator=None) -> Answer:
    if not hits:
        # Nothing relevant retrieved: abstain without spending a model call.
        return Answer(text=NOT_FOUND, cited=[], grounded=True, model="none")
    generator = generator or get_generator()
    with tracer.start_as_current_span("rag.generate") as span:
        span.set_attribute("rag.model", generator.model)
        span.set_attribute("rag.sources", len(hits))
        raw = generator.generate(question, hits)
    text, cited = validate_citations(raw, len(hits))
    abstained = text.strip() == NOT_FOUND
    return Answer(text=text, cited=cited, grounded=abstained or bool(cited), model=generator.model)
