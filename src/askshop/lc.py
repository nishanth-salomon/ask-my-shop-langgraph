"""LangChain adapter. Exposes the hybrid (keyword + meaning) Retriever as a standard LangChain `BaseRetriever`, so it drops
into any LangChain chain or agent (`retriever | prompt | llm`). Every returned Document carries the file name, heading and
score in its metadata, which is what makes citations possible downstream."""
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import ConfigDict


class AskShopRetriever(BaseRetriever):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    retriever: object  # askshop.retrieval.Retriever
    k: int = 6

    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun) -> list[Document]:
        return [Document(page_content=h.text, metadata={"source": h.doc_id, "heading": h.heading, "doc_type": h.doc_type,
                                                        "chunk_id": h.chunk_id, "score": h.score})
                for h in self.retriever.search(query, k=self.k)]
