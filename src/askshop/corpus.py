"""Corpus loader: turns a working tree of .md/.txt files into typed documents.

Production concerns handled here, not later:
- an allow-list of text extensions and a deny-list of build/backup/vendor directories;
- a secret scan that EXCLUDES a file (and reports it) rather than embedding a key;
- a stable content hash per document, so re-ingestion can skip unchanged files;
- doc_type / product metadata, so retrieval can filter and answers can cite precisely.
"""
import hashlib
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

TEXT_EXT = {".md", ".txt"}
# "_archive" holds superseded copies, which would make the bot answer from stale text, so it is denied (a staleness guard, not just a
# size guard). Do not deny a directory like "output" by reflex: in the real corpus it held the live product copy.
DENY_DIRS = {"node_modules", ".git", "_backups", "_archive", ".playwright-mcp", ".netlify", ".pytest_cache", ".remember",
             "__pycache__", ".claude", "dist", "build", "renders", "logs"}
# Generated or non-prose files only add retrieval noise (code-transform dumps, interaction logs, image-prompt banks, ledgers).
# Which ones depend on your corpus, so they are configurable: ASKSHOP_NOISE_DIRS="pilots,tests" ASKSHOP_NOISE_NAMES="transforms,ledger".
NOISE_PARTS = {x.strip().lower() for x in os.environ.get("ASKSHOP_NOISE_DIRS", "tests").split(",") if x.strip()}
NOISE_NAMES = tuple(x.strip().lower() for x in os.environ.get("ASKSHOP_NOISE_NAMES", "").split(",") if x.strip())
# Superseded copies sitting next to the live file (the eval work found 20 listing-copy.bak.txt files in the index).
STALE_NAME = re.compile(r"\.(bak|old|orig)(\.|$)|backup|~$", re.I)
MAX_BYTES = 600_000  # a single file larger than this is almost certainly generated data, not prose

SECRET_PATTERNS = [
    re.compile(r"(?<![A-Za-z0-9])sk-[A-Za-z0-9_\-]{20,}"),
    re.compile(r"(?i)\b(api[_-]?key|secret|token|password|passwd)\b\s*[:=]\s*['\"]?[A-Za-z0-9_\-/+=]{16,}"),
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"(?i)bearer\s+[A-Za-z0-9_\-\.]{20,}"),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
]


@dataclass
class Document:
    doc_id: str          # stable path-relative id
    path: str
    text: str
    doc_type: str        # listing_copy | ebook | spec_brief | project_doc | notes
    product: str         # product folder or file stem
    content_hash: str
    meta: dict = field(default_factory=dict)


def find_secret(text: str) -> str | None:
    for p in SECRET_PATTERNS:
        m = p.search(text)
        if m:
            return p.pattern[:40]
    return None


def classify(rel: Path) -> tuple[str, str]:
    parts = [p.lower() for p in rel.parts]
    name = rel.name.lower()
    stem = rel.stem
    if name == "listing-copy.txt":
        return "listing_copy", rel.parent.name
    if parts[0] == "output" and len(parts) >= 3:
        return "product_asset", rel.parts[2] if len(parts) > 3 else rel.parts[1]
    if "ebooks" in parts or name.startswith("ebook") or name.startswith("e-book"):
        return "ebook", stem
    if any(k in name for k in ("brief", "spec", "strategy", "plan")):
        return "spec_brief", stem
    if name in ("claude.md", "readme.md") or "master-context" in name:
        return "project_doc", rel.parent.name if rel.parent.name else stem
    return "notes", stem


def iter_documents(root: str | Path, skipped: list | None = None):
    root = Path(root)
    skipped = skipped if skipped is not None else []
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in TEXT_EXT:
            continue
        rel = p.relative_to(root)
        if any(part in DENY_DIRS for part in rel.parts):
            continue
        if STALE_NAME.search(rel.name):
            skipped.append((str(rel), "stale_backup"))
            continue
        if any(part.lower() in NOISE_PARTS for part in rel.parts) or any(n in rel.name.lower() for n in NOISE_NAMES):
            skipped.append((str(rel), "noise"))
            continue
        try:
            if p.stat().st_size > MAX_BYTES:
                skipped.append((str(rel), "too_large"))
                continue
            text = p.read_text(encoding="utf-8", errors="replace").strip()
        except OSError as e:
            skipped.append((str(rel), f"read_error:{type(e).__name__}"))
            continue
        if len(text) < 80:
            skipped.append((str(rel), "too_short"))
            continue
        hit = find_secret(text)
        if hit:
            skipped.append((str(rel), "secret_pattern"))
            continue
        dtype, product = classify(rel)
        yield Document(
            doc_id=rel.as_posix(), path=str(p), text=text, doc_type=dtype, product=product,
            content_hash=hashlib.sha256(text.encode("utf-8")).hexdigest()[:16],
        )
