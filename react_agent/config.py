"""Environment, Langfuse client and the shared LLM."""

import os

from dotenv import load_dotenv

from tools import *

if not os.getenv("SKIP_DOTENV"):
    load_dotenv()

load_dotenv()

from langchain_google_genai import ChatGoogleGenerativeAI
from langfuse import Langfuse
from langfuse.span_filter import is_default_export_span

NOISE_SPANS = {
    "__start__",
    "tools_condition",
    "route_agent",
    "ChatPromptTemplate",
    "dispatcher",
    "route_verdict",
    "collect",
}

ALL_TOOLS = [
    search_web,
    fetch_page,
    read_stored,  # web
    search_wiki,
    wikipedia_tables,  # wikipedia
    get_youtube_transcript,  # video
    transcribe_audio,
    read_excel,
    read_file,  # files
    run_python,  # code
]


def should_export(span) -> bool:
    return is_default_export_span(span) and span.name not in NOISE_SPANS


langfuse = Langfuse(should_export_span=should_export)

llm_gemini = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", temperature=0)
