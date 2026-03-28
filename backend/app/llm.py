"""LLM integration via LangChain supporting OpenAI and Ollama."""

from langchain_openai import ChatOpenAI
from langchain_community.llms import Ollama
from langchain.prompts import ChatPromptTemplate
from langchain.schema.output_parser import StrOutputParser
from app.config import settings


RAG_PROMPT_TEMPLATE = """You are a helpful research assistant. Answer the user's question
based ONLY on the provided context. If the context does not contain enough information,
say so clearly. Cite which source chunks support your answer.

Context:
{context}

Question: {question}

Answer:"""


def get_llm(provider: str | None = None):
    """Get the appropriate LLM based on provider config."""
    provider = provider or settings.LLM_PROVIDER

    if provider == "openai":
        return ChatOpenAI(
            model="gpt-4",
            temperature=0.1,
            api_key=settings.OPENAI_API_KEY,
            max_tokens=1024,
        )
    elif provider == "local" or provider == "ollama":
        return Ollama(
            base_url=settings.OLLAMA_BASE_URL,
            model=settings.OLLAMA_MODEL,
            temperature=0.1,
        )
    else:
        raise ValueError(f"Unsupported LLM provider: {provider}")


def build_rag_chain(provider: str | None = None):
    """Build a LangChain RAG chain."""
    llm = get_llm(provider)
    prompt = ChatPromptTemplate.from_template(RAG_PROMPT_TEMPLATE)
    chain = prompt | llm | StrOutputParser()
    return chain
