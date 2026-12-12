# Tri-Model RAG & Speech Gradio App

A standalone Gradio web application orchestrating a three-stage local model pipeline (**Query Planner → Drafter → Refiner**) with DuckDuckGo RAG web search, session context clearing, and automatic speech synthesis via `gTTS`.

## Features

* **Three Selectable Models:** Configure independent models for each pipeline stage (Query Planner, Drafter, and Refiner) from local Ollama models (`/api/tags`) or custom model names.
* **RAG Web Search:** Generates a search query in Stage 1, retrieves web results via DuckDuckGo (`DDGS`), displays source links/snippets in the UI, and injects grounded context into generation.
* **Clear Context:** Resets conversation history, retrieved web sources, audio output, and the prompt box in one click.
* **Automatic Speech Output:** Cleans Markdown formatting from the final response and renders spoken audio via Google Text-to-Speech (`gTTS`) with autoplay enabled.

## Prerequisites & Installation

Install the required Python packages:

```bash
pip install --break-system-packages gradio requests duckduckgo-search gTTS
```

If running local models through Ollama, ensure the Ollama daemon is running and your target models are available locally:

```bash
ollama serve
ollama pull gemma4:12b llama3.2:3b qwen2.5:7b
```

## Running the App

Save the application script (for example, `3-model-web-search.py`) and run it:

```bash
python3 3-model-web-search.py
```

Open the local Gradio interface at:

```text
[http://127.0.0.1:7860](http://127.0.0.1:7860)
```

## Environment Variables

| Variable | Default | Description |
| :--- | :--- | :--- |
| `OLLAMA_BASE_URL` | `http://127.0.0.1:11434` | Base URL for the local Ollama server |

## Troubleshooting

* **ImportError / SyntaxError inside `gradio/mcp.py` on import:** Ensure no local file in your working or script directory shadows third-party packages (for example, rename a local `mcp.py` file so Python imports the installed `mcp` package rather than your local script).
* **Ollama unreachable:** Verify `OLLAMA_BASE_URL` and confirm `ollama serve` is active before sending prompts.
