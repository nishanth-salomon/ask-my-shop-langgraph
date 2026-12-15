"""Settings. The API key is read from the environment, or from an env file named by ASKSHOP_ENV_FILE. It is never logged,
never written to disk by this project, and never part of a prompt."""
import os
import re
from pathlib import Path

PG_DSN = os.environ.get("ASKSHOP_PG_DSN", "postgresql://askshop:askshop_dev@127.0.0.1:5433/askshop")
DOMAIN = os.environ.get("ASKSHOP_DOMAIN", "a small business that sells digital products (listing rules, product copy, build specs, research notes, pipelines)")
SCHEMA = os.environ.get("ASKSHOP_SCHEMA", "askshop")  # which index (a Postgres schema): e.g. "demo" for the public demo corpus
MODEL_FAST = os.environ.get("ASKSHOP_MODEL_FAST", "claude-haiku-5-5")      # router, verifier
MODEL_ANSWER = os.environ.get("ASKSHOP_MODEL_ANSWER", "claude-sonnet-5-5")  # answerer
PROVIDER = os.environ.get("ASKSHOP_PROVIDER", "anthropic")  # "anthropic" or "openai"; for openai also set the two ASKSHOP_MODEL_* names
MODELS_DIR =Path(__file__).resolve().parents[2] / "data" / "models"


def openai_key() -> str:
    if os.environ.get("OPENAI_API_KEY"):
        return os.environ["OPENAI_API_KEY"]
    f = os.environ.get("ASKSHOP_ENV_FILE")
    if f and Path(f).is_file():
        m = re.search(r"^\s*OPENAI_API_KEY\s*=\s*(.+)$", Path(f).read_text(encoding="utf-8"), re.M)
        if m:
            return m.group(1).strip().strip("'\"")
    raise RuntimeError("No OpenAI key: set OPENAI_API_KEY or ASKSHOP_ENV_FILE")


def api_key() -> str:
    for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_KEY"):
        if os.environ.get(name):
            return os.environ[name]
    f = os.environ.get("ASKSHOP_ENV_FILE")
    if f and Path(f).is_file():
        for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_KEY"):
            m = re.search(rf"^\s*{name}\s*=\s*(.+)$", Path(f).read_text(encoding="utf-8"), re.M)
            if m:
                return m.group(1).strip().strip("'\"")
    raise RuntimeError("No Anthropic key: set ANTHROPIC_API_KEY or ASKSHOP_ENV_FILE")
