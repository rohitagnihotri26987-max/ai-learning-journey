"""
Essay Writer Agent
==================
A multi-step AI agent built with LangGraph that plans, researches,
writes, and self-critiques essays before producing a final draft.

Architecture:
    Plan -> Research -> Write -> Reflect -> Research(critique) -> Write ...
    (loops until max revisions reached)

Author: Rohit Sharma
"""

import os
import logging
from typing import TypedDict, List

from dotenv import load_dotenv
from langchain_ollama import ChatOllama
from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

# ----------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------
load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("essay_writer")

LLM_MODEL = os.getenv("LLM_MODEL", "llama3.2:3b")
TEMPERATURE = float(os.getenv("TEMPERATURE", "0"))
MAX_REVISIONS = int(os.getenv("MAX_REVISIONS", "2"))
MAX_SEARCH_RESULTS = int(os.getenv("MAX_SEARCH_RESULTS", "3"))
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")


# ----------------------------------------------------------------------
# Search backend: Tavily if key present, otherwise DuckDuckGo (free)
# ----------------------------------------------------------------------
def build_search_fn():
    """Return a search function. Falls back to DuckDuckGo if no Tavily key."""
    if TAVILY_API_KEY:
        try:
            from tavily import TavilyClient

            client = TavilyClient(api_key=TAVILY_API_KEY)

            def tavily_search(query: str) -> str:
                response = client.search(query, max_results=MAX_SEARCH_RESULTS)
                return "\n\n".join(item["content"] for item in response["results"])

            logger.info("Search backend: Tavily")
            return tavily_search
        except Exception as exc:
            logger.warning("Tavily unavailable (%s). Falling back to DuckDuckGo.", exc)

    try:
        from langchain_community.tools import DuckDuckGoSearchRun

        ddg = DuckDuckGoSearchRun()

        def ddg_search(query: str) -> str:
            return ddg.run(query)

        logger.info("Search backend: DuckDuckGo")
        return ddg_search
    except Exception as exc:
        logger.warning("No search backend available (%s). Running without research.", exc)

        def no_search(query: str) -> str:
            return "No search backend configured."

        return no_search


search_fn = build_search_fn()


def safe_search(query: str) -> str:
    """Run a search query, never raising to the caller."""
    try:
        return search_fn(query)
    except Exception as exc:
        logger.error("Search failed for %r: %s", query, exc)
        return "Search unavailable."


# ----------------------------------------------------------------------
# Agent state: the data that flows between nodes
# ----------------------------------------------------------------------
class EssayState(TypedDict):
    task: str            # the essay topic
    plan: str            # outline produced by the planner
    draft: str           # current essay draft
    critique: str        # reviewer feedback on the draft
    content: List[str]   # research snippets gathered so far
    revision: int        # how many drafts written so far
    max_revisions: int   # stop condition


# ----------------------------------------------------------------------
# Prompts — each node has a focused role
# ----------------------------------------------------------------------
PLAN_PROMPT = """You are an expert writer creating an outline for an essay.
Write a clear, high-level outline for the given topic. Include the main
sections and a one-line note on what each section should cover.
Output only the outline."""

RESEARCH_PLAN_PROMPT = """You are a researcher. Given an essay topic, generate
up to 3 short web search queries that would gather useful background information.
Output only the queries, one per line, with no numbering or extra text."""

WRITER_PROMPT = """You are an essay writer. Write a well-structured essay on the
given topic using the outline and the research notes provided.

If the user provides a critique, revise the essay to address every point in it.

Write the full essay in clear prose. Do not include meta commentary about your
process — output only the essay itself."""

REFLECT_PROMPT = """You are a demanding editor reviewing an essay draft.
Provide a short critique covering: structure, depth of argument, use of
evidence, and clarity. Be specific and actionable. Keep it under 200 words."""

RESEARCH_CRITIQUE_PROMPT = """You are a researcher. Given a critique of an essay,
generate up to 2 short web search queries that would help address the gaps
mentioned. Output only the queries, one per line, no numbering."""


# ----------------------------------------------------------------------
# LLM
# ----------------------------------------------------------------------
model = ChatOllama(model=LLM_MODEL, temperature=TEMPERATURE)


def ask_llm(system_prompt: str, user_content: str) -> str:
    """Single LLM call with a system prompt and user content."""
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_content),
    ]
    response = model.invoke(messages)
    return response.content.strip()


def parse_queries(raw: str, limit: int) -> List[str]:
    """Turn the model's multi-line output into a clean list of queries."""
    lines = [line.strip(" -•*0123456789.").strip() for line in raw.split("\n")]
    queries = [line for line in lines if line]
    return queries[:limit]


# ----------------------------------------------------------------------
# Nodes
# ----------------------------------------------------------------------
def plan_node(state: EssayState) -> dict:
    logger.info("Planning outline...")
    plan = ask_llm(PLAN_PROMPT, state["task"])
    return {"plan": plan}


def research_plan_node(state: EssayState) -> dict:
    logger.info("Researching topic...")
    raw = ask_llm(RESEARCH_PLAN_PROMPT, state["task"])
    queries = parse_queries(raw, limit=3)

    content = state.get("content", [])
    for query in queries:
        logger.info("  search: %s", query)
        content.append(safe_search(query))

    return {"content": content}


def write_node(state: EssayState) -> dict:
    revision = state.get("revision", 0) + 1
    logger.info("Writing draft %d...", revision)

    research_notes = "\n\n".join(state.get("content", []))
    critique = state.get("critique", "")

    user_content = (
        f"Topic: {state['task']}\n\n"
        f"Outline:\n{state['plan']}\n\n"
        f"Research notes:\n{research_notes}\n\n"
    )
    if critique:
        user_content += f"Critique of the previous draft (address all points):\n{critique}\n"

    draft = ask_llm(WRITER_PROMPT, user_content)
    return {"draft": draft, "revision": revision}


def reflect_node(state: EssayState) -> dict:
    logger.info("Reflecting on draft...")
    critique = ask_llm(REFLECT_PROMPT, state["draft"])
    return {"critique": critique}


def research_critique_node(state: EssayState) -> dict:
    logger.info("Researching critique points...")
    raw = ask_llm(RESEARCH_CRITIQUE_PROMPT, state["critique"])
    queries = parse_queries(raw, limit=2)

    content = state.get("content", [])
    for query in queries:
        logger.info("  search: %s", query)
        content.append(safe_search(query))

    return {"content": content}


# ----------------------------------------------------------------------
# Conditional edge: keep revising or stop?
# ----------------------------------------------------------------------
def should_continue(state: EssayState) -> str:
    if state["revision"] >= state["max_revisions"]:
        logger.info("Revision limit reached. Finishing.")
        return "end"
    return "reflect"


# ----------------------------------------------------------------------
# Build the graph
# ----------------------------------------------------------------------
def build_agent():
    graph = StateGraph(EssayState)

    graph.add_node("planner", plan_node)
    graph.add_node("research_plan", research_plan_node)
    graph.add_node("writer", write_node)
    graph.add_node("reflect", reflect_node)
    graph.add_node("research_critique", research_critique_node)

    graph.set_entry_point("planner")

    graph.add_edge("planner", "research_plan")
    graph.add_edge("research_plan", "writer")

    graph.add_conditional_edges(
        "writer",
        should_continue,
        {"reflect": "reflect", "end": END},
    )

    graph.add_edge("reflect", "research_critique")
    graph.add_edge("research_critique", "writer")

    memory = MemorySaver()
    return graph.compile(checkpointer=memory)


# ----------------------------------------------------------------------
# Public API
# ----------------------------------------------------------------------
def write_essay(topic: str, max_revisions: int = MAX_REVISIONS, thread_id: str = "1") -> dict:
    """Run the agent end to end and return the final state."""
    agent = build_agent()
    config = {"configurable": {"thread_id": thread_id}}

    initial_state = {
        "task": topic,
        "plan": "",
        "draft": "",
        "critique": "",
        "content": [],
        "revision": 0,
        "max_revisions": max_revisions,
    }

    final_state = None
    for event in agent.stream(initial_state, config=config):
        for node_name, node_output in event.items():
            logger.info("Completed node: %s", node_name)
            final_state = node_output

    return agent.get_state(config).values


# ----------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------
def main():
    print("=" * 60)
    print("ESSAY WRITER AGENT")
    print("=" * 60)

    topic = input("\nEssay topic: ").strip()
    if not topic:
        print("No topic provided. Exiting.")
        return

    result = write_essay(topic)

    print("\n" + "=" * 60)
    print("OUTLINE")
    print("=" * 60)
    print(result.get("plan", ""))

    print("\n" + "=" * 60)
    print("FINAL ESSAY")
    print("=" * 60)
    print(result.get("draft", ""))

    critique = result.get("critique", "")
    if critique:
        print("\n" + "=" * 60)
        print("LAST CRITIQUE (applied to the draft above)")
        print("=" * 60)
        print(critique)

    print(f"\nDrafts written: {result.get('revision', 0)}")


if __name__ == "__main__":
    main()
