import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from askshop.chunker import MAX_CHARS, chunk_document  # noqa: E402
from askshop.corpus import Document, find_secret, iter_documents  # noqa: E402


def doc(text, dtype="ebook"):
    return Document("ebooks/x.md", "x", text, dtype, "x", "h")


def test_secret_scan_catches_keys_but_not_the_word_ask():
    assert find_secret("key " + "sk-" + "ant-api03-" + "A" * 24)  # built at runtime so this file never contains a key-shaped literal
    assert find_secret("API_KEY = 'abcdef0123456789abcdef'")
    assert find_secret('"visual_type": "ask-versus-non-ask-comparison"') is None  # regression: matched 'sk-versus...'


def test_chunks_never_cross_headings_and_carry_heading_path():
    t = "# Guide\n\n## Pricing\n" + "Price is 5 dollars for the planner bundle. " * 4 + "\n\n## Refunds\n" + "Digital goods are not refundable. " * 4
    cs = chunk_document(doc(t))
    heads = [c.heading for c in cs]
    assert "Guide > Pricing" in heads and "Guide > Refunds" in heads
    assert all("Refunds" not in c.text for c in cs if c.heading == "Guide > Pricing")


def test_long_section_is_split_with_bounded_size_and_overlap():
    body = "\n\n".join(f"Paragraph {i}. " + "word " * 120 for i in range(12))
    cs = chunk_document(doc("# Big\n" + body))
    assert len(cs) > 3 and all(len(c.text) <= MAX_CHARS + 250 for c in cs)
    # overlap: the start of a chunk repeats the tail of the previous one
    tail = cs[0].text[-60:].split(" ", 1)[-1]
    assert tail[:20] in cs[1].text


def test_embed_text_prefixes_product_and_heading():
    c = chunk_document(Document("a.md", "a", "# T\n\n## Pricing\n" + "x " * 60, "ebook", "Budget Planner", "h"))[0]
    assert c.embed_text.startswith("Budget Planner | T > Pricing")


def test_iter_documents_skips_secrets_noise_and_archive(tmp_path):
    (tmp_path / "ok").mkdir()
    (tmp_path / "ok" / "listing-copy.txt").write_text("TITLE\n" + "Great planner for budgeting. " * 10)
    (tmp_path / "_archive").mkdir()
    (tmp_path / "_archive" / "listing-copy.txt").write_text("stale " * 40)
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "a.txt").write_text("noise " * 40)
    (tmp_path / "leak.md").write_text("config\n" + "token = 'abcdefghijklmnopqrstuvwx'\n" * 3)
    skipped = []
    docs = list(iter_documents(tmp_path, skipped))
    assert [d.doc_id for d in docs] == ["ok/listing-copy.txt"] and docs[0].doc_type == "listing_copy"
    assert {r for _, r in skipped} == {"noise", "secret_pattern"}


def test_block_without_sentence_edges_is_still_bounded():
    table = "\n".join("| row %d | " % i + "x" * 70 + " |" for i in range(200)) + "\n" + "y" * 6000  # table + one unbroken line
    cs = chunk_document(doc("# Data\n" + table))
    assert len(cs) > 5 and max(len(c.text) for c in cs) <= MAX_CHARS + 250


def test_backup_named_files_are_excluded_as_stale(tmp_path):
    (tmp_path / "p").mkdir()
    (tmp_path / "p" / "listing-copy.txt").write_text("Live listing copy for the planner. " * 6)
    (tmp_path / "p" / "listing-copy.bak.txt").write_text("Old superseded listing copy for the planner. " * 6)
    skipped = []
    assert [d.doc_id for d in iter_documents(tmp_path, skipped)] == ["p/listing-copy.txt"]
    assert [r for _, r in skipped] == ["stale_backup"]
