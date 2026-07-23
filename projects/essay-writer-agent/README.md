# Essay Writer Agent

Multi-step AI agent that plans, researches, writes, and 
self-critiques essays using LangGraph.

## What it does
Give it a topic → it produces a researched, revised essay.

## Architecture
Plan → Research → Write → Reflect → Revise (loop)

[diagram ya flow yahan]

## Tech Stack
- LangGraph (agent orchestration)
- Ollama (local LLM — llama3.2)
- Tavily (web search)
- Python 3.11+

## Key Features
- Multi-node state graph with conditional routing
- Self-reflection loop (agent critiques own draft)
- Persistent conversation state (checkpointing)
- Streaming output

## Setup
​```bash
pip install -r requirements.txt
cp .env.example .env   # apni keys daalo
python essay_writer.py
​```

## Sample Output
[ek example essay ya screenshot]

## What I learned
Brief note on design decisions/challenges