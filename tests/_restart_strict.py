"""Helper run in a FRESH process by test_graph_parity.py: `pause <dir>` parks a review, `resume <dir> <thread>` resumes it in a new
process. Run under LANGGRAPH_STRICT_MSGPACK=true (LangGraph refuses to rebuild types that are not on the serializer allowlist)."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "src"), str(HERE)]
from test_agents_pipeline import EMB, OK_JUDGE, PRICE, RULE, TITLE, build, j, route  # noqa: E402
from askshop.chunker import Chunk  # noqa: E402
from askshop.graph import GraphAskMyShop, durable_checkpointer  # noqa: E402
from askshop.llm import FakeLLM  # noqa: E402
from askshop.store import MemoryStore  # noqa: E402

phase, d = sys.argv[1], Path(sys.argv[2])
kb = MemoryStore()
for i, (dt, prod, text) in enumerate([("project_doc", "Master Context", RULE), ("listing_copy", "Budget Planner", PRICE), ("notes", "SEO Research", TITLE)]):
    c = [Chunk(f"d{i}#0", f"d{i}.md", 0, "H", text, dt, prod, "h")]
    kb.upsert_doc(f"d{i}.md", "h", c, EMB.embed([c[0].embed_text]))
llm = FakeLLM(router=route(), judge=OK_JUDGE, answerer=j(answer="", citations=[], conflicts=[], insufficient=True))
app = GraphAskMyShop(build(kb, llm, d), human_review=True, checkpointer=durable_checkpointer(d / "cp.sqlite"))
if phase == "pause":
    print(app.ask("what is the warranty on the moon base").thread_id)
else:
    assert app.pending_review(sys.argv[3])["reasons"] == ["insufficient_context"]
    print(app.resume(sys.argv[3], {"action": "add_to_kb"})["action"])
