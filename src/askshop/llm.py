"""LLM port. The agents only know `complete(role, system, user, model, max_tokens)`; the Anthropic adapter and the scripted
fake behind it are swappable, so every agent is unit-tested with no network. Token usage is recorded; dollar cost is NOT
computed here because prices are configuration, not code."""
import json
import re
import time
from dataclasses import dataclass


@dataclass
class LLMResult:
    text: str
    in_tokens: int = 0
    out_tokens: int = 0
    model: str = ""
    seconds: float = 0.0
    stop_reason: str = ""


def parse_json(text: str):
    """Models sometimes wrap JSON in prose or code fences. Take the outermost object; return None if it is not valid."""
    if not text:
        return None
    a, b = text.find("{"), text.rfind("}")
    if a < 0 or b <= a:
        return None
    try:
        return json.loads(text[a:b + 1])
    except json.JSONDecodeError:
        return None


class AnthropicLLM:
    def __init__(self, key: str | None = None, retries: int = 2):
        import anthropic

        from .config import api_key

        self._c = anthropic.Anthropic(api_key=key or api_key(), max_retries=retries, timeout=60)

    def complete(self, role, system, user, model, max_tokens=1200) -> LLMResult:
        t = time.time()
        extra = {"thinking": {"type": "disabled"}} if "haiku" in model else {}  # Haiku 5.5 reasons by default and those tokens
        # count against max_tokens: on bounded JSON tasks (route, judge) that truncated the output before any JSON was written.
        r = self._c.messages.create(model=model, max_tokens=max_tokens, system=system, messages=[{"role": "user", "content": user}], **extra)
        text = "".join(b.text for b in r.content if getattr(b, "type", "") == "text")
        return LLMResult(text, r.usage.input_tokens, r.usage.output_tokens, model, time.time() - t, r.stop_reason or "")


class OpenAILLM:
    """Same port, GPT behind it. `client` is injectable so the adapter is unit-tested with no network and no key."""

    def __init__(self, key: str | None = None, retries: int = 2, client=None):
        if client is None:
            import openai

            from .config import openai_key

            client = openai.OpenAI(api_key=key or openai_key(), max_retries=retries, timeout=60)
        self._c = client

    def complete(self, role, system, user, model, max_tokens=1200) -> LLMResult:
        t = time.time()
        r = self._c.chat.completions.create(
            model=model, max_completion_tokens=max_tokens,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
        ch = r.choices[0]
        u = getattr(r, "usage", None)
        return LLMResult(ch.message.content or "", getattr(u, "prompt_tokens", 0) or 0, getattr(u, "completion_tokens", 0) or 0,
                         model, time.time() - t, ch.finish_reason or "")


def make_llm(provider: str | None = None):
    """Pick the model vendor by name (ASKSHOP_PROVIDER): 'anthropic' (default) or 'openai'."""
    from .config import PROVIDER

    p = (provider or PROVIDER).lower()
    if p == "anthropic":
        return AnthropicLLM()
    if p == "openai":
        return OpenAILLM()
    raise ValueError(f"unknown provider {p!r}: use 'anthropic' or 'openai'")


class FakeLLM:
    """Scripted responses per role: a string, a list (consumed in order, last one repeats) or a callable(system, user)."""

    def __init__(self, **scripts):
        self.scripts, self.calls = scripts, []

    def complete(self, role, system, user, model, max_tokens=1200) -> LLMResult:
        self.calls.append((role, user))
        s = self.scripts.get(role)
        if s is None:
            raise AssertionError(f"unexpected LLM call for role {role!r}")
        if callable(s):
            s = s(system, user)
        elif isinstance(s, list):
            s = s.pop(0) if len(s) > 1 else s[0]
        return LLMResult(s, 100, 50, model, 0.0)


NUM = re.compile(r"\d+(?:[.,]\d+)?")
