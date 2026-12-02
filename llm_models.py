import os
from dotenv import load_dotenv
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI

load_dotenv()
openai_api_key = os.getenv("OPENAI_API_KEY")
BASE_URL = os.getenv("LLM_BASE_URL", "http://localhost:11434/v1")
CHAT_MODEL = os.getenv("CHAT_MODEL", "llama3.2:3b")


def get_llm():
    """Use OpenAI's gpt-5-nano when OPENAI_API_KEY is set, otherwise the local Ollama model."""
    if openai_api_key:
        return ChatOpenAI(api_key=openai_api_key, model="gpt-5-nano")
    # Native Ollama API (no /v1) so num_ctx can be raised; the default silently truncates long pages.
    return ChatOllama(
        model=CHAT_MODEL,
        base_url=BASE_URL.removesuffix("/v1"),
        num_ctx=8192,
        temperature=0,
    )
