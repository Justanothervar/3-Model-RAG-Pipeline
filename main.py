import os
import re
import tempfile
from typing import Any

import gradio as gr
import requests
from duckduckgo_search import DDGS
from gtts import gTTS

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
OLLAMA_CHAT_ENDPOINT = f"{OLLAMA_BASE_URL.rstrip('/')}/api/chat"
OLLAMA_TAGS_ENDPOINT = f"{OLLAMA_BASE_URL.rstrip('/')}/api/tags"

DEFAULT_MODEL_CANDIDATES = [
    "gemma4:12b",
    "llama3.2:3b",
    "qwen2.5:7b",
    "mistral:7b",
    "gemma4:e4b",
    "gemma4:e2b",
]


def discover_local_models() -> list[str]:
    """Fetch installed Ollama model names if available, otherwise return defaults."""
    try:
        resp = requests.get(OLLAMA_TAGS_ENDPOINT, timeout=2.5)
        resp.raise_for_status()
        data = resp.json()
        names = [m.get("name") for m in data.get("models", []) if m.get("name")]
        if names:
            return names
    except Exception:
        pass
    return DEFAULT_MODEL_CANDIDATES.copy()


def call_ollama_chat(model: str, messages: list[dict[str, str]], temperature: float = 0.4) -> str:
    """Send a chat completion request to Ollama with graceful error reporting."""
    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "options": {"temperature": temperature},
    }
    try:
        resp = requests.post(OLLAMA_CHAT_ENDPOINT, json=payload, timeout=99999)
        resp.raise_for_status()
        body = resp.json()
        content = body.get("message", {}).get("content", "").strip()
        return content or "[Empty model response]"
    except requests.ConnectionError:
        return (
            f"[Ollama unreachable at {OLLAMA_BASE_URL}] Ensure `ollama serve` is running "
            f"and model '{model}' is pulled."
        )
    except Exception as exc:
        return f"[Model '{model}' error]: {exc}"


def web_search_rag(query: str, max_results: int = 5) -> tuple[str, str]:
    """Run DuckDuckGo web search and format retrieved snippets for RAG context."""
    cleaned_query = query.strip()
    if not cleaned_query:
        return "", "_No search query entered._"

    results: list[dict[str, str]] = []
    try:
        with DDGS() as ddgs:
            for item in ddgs.text(cleaned_query, max_results=max_results):
                results.append(
                    {
                        "title": item.get("title", "Untitled"),
                        "href": item.get("href", ""),
                        "body": item.get("body", ""),
                    }
                )
    except Exception as exc:
        return "", f"**Web search error:** {exc}"

    if not results:
        return "", "_No web results returned._"

    context_blocks: list[str] = []
    markdown_lines: list[str] = []
    for idx, r in enumerate(results, start=1):
        context_blocks.append(
            f"[Source {idx}] {r['title']}\nURL: {r['href']}\nSnippet: {r['body']}"
        )
        link_md = f"[{r['title']}]({r['href']})" if r["href"] else r["title"]
        markdown_lines.append(f"{idx}. {link_md} — {r['body']}")

    return "\n\n".join(context_blocks), "\n".join(markdown_lines)


def clean_text_for_speech(text: str) -> str:
    """Strip markdown syntax/code blocks so TTS reads natural prose."""
    no_code = re.sub(r"```.*?```", " ", text, flags=re.DOTALL)
    no_links = re.sub(r"\[([^\]]+)\]\([^\)]+\)", r"\1", no_code)
    no_md = re.sub(r"[#*_`>~-]+", " ", no_links)
    return re.sub(r"\s+", " ", no_md).strip()


def synthesize_speech(text: str, lang: str = "en") -> str | None:
    """Generate an MP3 file via Google TTS (gTTS) and return its path."""
    spoken = clean_text_for_speech(text)
    if not spoken:
        return None
    # Keep speech chunking reasonable for responsive playback
    spoken = spoken[:2500]
    tmp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3")
    tmp_path = tmp_file.name
    tmp_file.close()
    try:
        tts = gTTS(text=spoken, lang=lang, slow=False)
        tts.save(tmp_path)
        return tmp_path
    except Exception:
        return None


def _extract_history_text(history: list[Any]) -> list[dict[str, str]]:
    """Convert Gradio Chatbot messages into role/content dicts."""
    formatted: list[dict[str, str]] = []
    for msg in history or []:
        if isinstance(msg, dict):
            role = msg.get("role", "user")
            content = msg.get("content", "")
            if isinstance(content, list):
                text_parts = [
                    p.get("text", "") if isinstance(p, dict) else str(p)
                    for p in content
                ]
                content = " ".join(text_parts)
            formatted.append({"role": role, "content": str(content)})
    return formatted


def run_pipeline(
    user_message: str,
    chat_history: list[dict[str, Any]],
    retriever_model: str,
    drafter_model: str,
    refiner_model: str,
    use_rag: bool,
    max_results: int,
    auto_tts: bool,
    tts_lang: str,
) -> tuple[list[dict[str, str]], str, str | None, str]:
    """Execute 3-model pipeline (query plan -> draft -> refine) with optional RAG & auto-TTS."""
    prompt = (user_message or "").strip()
    history = _extract_history_text(chat_history)

    if not prompt:
        return history, "", None, ""

    rag_context = ""
    sources_md = "_RAG web search disabled for this turn._"

    if use_rag:
        # Stage 1: Retriever / Search Query Refiner
        query_plan_messages = [
            {
                "role": "system",
                "content": (
                    "You are a search query optimizer. Given a user question, output a concise, "
                    "high-signal web search query on a single line. No quotes or extra commentary."
                ),
            },
            {"role": "user", "content": prompt},
        ]
        planned_query = call_ollama_chat(retriever_model, query_plan_messages, temperature=0.2).strip()
        search_query = planned_query if not planned_query.startswith("[") else prompt
        rag_context, sources_md = web_search_rag(search_query, max_results=int(max_results))

    # Stage 2: Drafter Model (uses conversation history + retrieved RAG context)
    recent_turns = history[-8:]
    draft_system = (
        "You are a helpful technical assistant. Answer the user's request accurately. "
        "When web search context is provided, ground claims in those sources and cite source numbers like [Source 1]."
    )
    if rag_context:
        draft_system += f"\n\nRetrieved Web Context:\n{rag_context}"

    draft_messages = [{"role": "system", "content": draft_system}] + recent_turns + [
        {"role": "user", "content": prompt}
    ]
    draft_reply = call_ollama_chat(drafter_model, draft_messages, temperature=0.4)

    # Stage 3: Refiner / Auditor Model
    refine_messages = [
        {
            "role": "system",
            "content": (
                "You are a precision editor and verifier. Tighten clarity, fix inaccuracies or contradictions "
                "against the provided sources, and return the final polished answer directly."
            ),
        },
        {
            "role": "user",
            "content": (
                f"User Question:\n{prompt}\n\n"
                f"Sources:\n{rag_context or 'None'}\n\n"
                f"Draft Answer:\n{draft_reply}"
            ),
        },
    ]
    final_reply = call_ollama_chat(refiner_model, refine_messages, temperature=0.2)

    updated_history = history + [
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": final_reply},
    ]

    audio_path = synthesize_speech(final_reply, lang=tts_lang) if auto_tts else None
    return updated_history, sources_md, audio_path, ""


def clear_all_context() -> tuple[list[dict[str, str]], str, None, str]:
    """Reset conversation context, RAG sources, audio output, and input box."""
    return [], "_Context cleared._", None, ""


def build_app() -> gr.Blocks:
    models = discover_local_models()
    m1 = models[0] if len(models) > 0 else "gemma4:e4b"
    m2 = models[1] if len(models) > 1 else m1
    m3 = models[2] if len(models) > 2 else m1

    with gr.Blocks(title="Tri-Model RAG + Speech Gradio App") as demo:
        gr.Markdown("## Tri-Model Pipeline • RAG Web Search • Clear Context • Auto Speech")

        with gr.Row():
            model_1 = gr.Dropdown(
                label="Model 1 (Query Planner)",
                choices=models,
                value=m1,
                allow_custom_value=True,
            )
            model_2 = gr.Dropdown(
                label="Model 2 (Drafter)",
                choices=models,
                value=m2,
                allow_custom_value=True,
            )
            model_3 = gr.Dropdown(
                label="Model 3 (Refiner)",
                choices=models,
                value=m3,
                allow_custom_value=True,
            )

        with gr.Row():
            use_rag = gr.Checkbox(label="Enable RAG Web Search", value=True)
            max_results = gr.Slider(
                label="Search Results", minimum=1, maximum=10, step=1, value=5
            )
            auto_tts = gr.Checkbox(label="Auto Speech Output (gTTS)", value=True)
            tts_lang = gr.Dropdown(
                label="Speech Language",
                choices=["en", "es", "fr", "de", "ja"],
                value="en",
            )

        chatbot = gr.Chatbot(label="Conversation", height=380)

        with gr.Row():
            msg_input = gr.Textbox(
                label="Prompt",
                placeholder="Ask a question or request research...",
                scale=5,
            )
            send_btn = gr.Button("Send", variant="primary", scale=1)
            clear_btn = gr.Button("Clear Context", variant="secondary", scale=1)

        audio_output = gr.Audio(
            label="Speech Output",
            type="filepath",
            autoplay=True,
            interactive=False,
        )

        with gr.Accordion("Retrieved RAG Web Sources", open=False):
            sources_box = gr.Markdown("_No search run yet._")

        outputs = [chatbot, sources_box, audio_output, msg_input]
        inputs = [
            msg_input,
            chatbot,
            model_1,
            model_2,
            model_3,
            use_rag,
            max_results,
            auto_tts,
            tts_lang,
        ]

        send_btn.click(fn=run_pipeline, inputs=inputs, outputs=outputs)
        msg_input.submit(fn=run_pipeline, inputs=inputs, outputs=outputs)
        clear_btn.click(fn=clear_all_context, inputs=None, outputs=outputs)

    return demo


if __name__ == "__main__":
    app = build_app()
    app.launch(server_name="127.0.0.1", server_port=7860)
