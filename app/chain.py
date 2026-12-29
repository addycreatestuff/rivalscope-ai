from typing import Any, Callable

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.retrievers import BaseRetriever
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, ConfigDict, Field


class FollowUpQuestion(BaseModel):
    category: str = Field(
        description="One of: pricing, features, faqs, good_reviews, bad_reviews, traffic, improvements"
    )
    question: str = Field(description="Specific follow-up question tailored to this project and competitor")
    why: str = Field(description="Concise rationale for how this question improves the report or product")
    tip: str = Field(default="", description="Optional data-collection hint if sources lack this info")


class MarketScoutHybridRetriever(BaseRetriever):
    """LangChain BaseRetriever wrapping MarketScout's SQLite + fastembed hybrid search."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    project_id: str
    search_fn: Callable[..., list[dict[str, Any]]]
    k: int = 8
    per_url_balance: bool = True

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        hits = self.search_fn(
            self.project_id,
            query,
            k=self.k,
            per_url_balance=self.per_url_balance,
        )
        return [
            Document(
                page_content=h["text"],
                metadata={
                    "source_id": h.get("source_id", h["url"]),
                    "url": h["url"],
                    "source_type": h.get("source_type", "web"),
                    "label": h.get("label", h["url"]),
                    "score": h.get("score", 0.0),
                    "vec_score": h.get("vec_score", 0.0),
                    "lex_score": h.get("lex_score", 0.0),
                },
            )
            for h in hits
        ]


def format_docs(docs: list[Document]) -> str:
    return "\n\n".join(
        f"[{i}] [{doc.metadata['source_type'].upper()}] {doc.metadata['label']} "
        f"({doc.metadata['url']}, relevance {doc.metadata['score']})\n{doc.page_content}"
        for i, doc in enumerate(docs, 1)
    )


def docs_to_sources(docs: list[Document]) -> list[dict[str, Any]]:
    return [
        {
            "source_id": doc.metadata.get("source_id", doc.metadata["url"]),
            "url": doc.metadata["url"],
            "text": doc.page_content,
            "source_type": doc.metadata["source_type"],
            "label": doc.metadata["label"],
            "score": doc.metadata["score"],
            "vec_score": doc.metadata["vec_score"],
            "lex_score": doc.metadata["lex_score"],
        }
        for doc in docs
    ]


def build_llm(base_url: str, api_key: str, model: str, temperature: float = 0.1) -> ChatOpenAI:
    return ChatOpenAI(
        base_url=base_url,
        api_key=api_key,
        model=model,
        temperature=temperature,
        timeout=45,
        max_retries=1,
    )


def build_qa_chain(llm: ChatOpenAI, system_prompt: str):
    prompt = ChatPromptTemplate.from_messages([
        ("system", "{system_prompt}"),
        ("human", "{user_message}"),
    ]).partial(system_prompt=system_prompt)
    return prompt | llm


def extract_api_error(exc: Exception) -> str:
    """Format OpenAI/OpenRouter SDK errors cleanly for the UI."""
    status = getattr(exc, "status_code", None)
    body = getattr(exc, "body", None)
    detail = ""
    if isinstance(body, dict):
        err_obj = body.get("error") or {}
        if isinstance(err_obj, dict):
            meta = err_obj.get("metadata") or {}
            detail = meta.get("raw") or err_obj.get("message") or ""
        elif isinstance(err_obj, str):
            detail = err_obj
    if status:
        return f"LLM API returned HTTP {status}: {detail if detail else repr(exc)}"
    return f"LLM request failed: {detail if detail else repr(exc)}"
