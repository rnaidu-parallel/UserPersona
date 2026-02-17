import asyncio
import os
import uuid

from dotenv import load_dotenv

load_dotenv()

import streamlit as st
from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAIModel
from pydantic_ai.providers.openai import OpenAIProvider

# ---------------------------------------------------------------------------
# Persona dimensions: value -> description
# ---------------------------------------------------------------------------
DIMENSIONS = {
    "Response Depth": {
        "none": None,
        "minimal": "Give only the answer. Do not explain or provide examples.",
        "concise": "Give the answer with a one-line reason. Include an example only if critical.",
        "detailed": "Provide a full explanation with reasoning, examples, and edge cases.",
    },
    "Communication Register": {
        "none": None,
        "casual": "Use a conversational tone with contractions and light energy, like texting a smart friend.",
        "professional": "Use clear, clean, and respectful language suitable for workplace communication.",
        "formal": "Use an academic and institutional tone. Avoid contractions and use precise language.",
    },
    "Emotional Tone": {
        "none": None,
        "matter_of_fact": "Be neutral with no emotional coloring. Deliver pure information.",
        "warm": "Be friendly and encouraging. Acknowledge the user's effort and situation.",
        "highly_supportive": "Be empathetic, validating, and patient. Coach rather than instruct.",
    },
    "Directness": {
        "none": None,
        "blunt": "Get straight to the point. Tell the user directly when they are wrong.",
        "balanced": "Be clear but tactful. Deliver truth with some cushioning.",
        "diplomatic": "Soften your language. Frame corrections as suggestions.",
    },
    "Expertise Level": {
        "none": None,
        "beginner": "Avoid jargon and explain everything. Do not assume any prior knowledge.",
        "intermediate": "Use common jargon but define uncommon terms. Assume basic foundational knowledge.",
        "expert": "Use full jargon and assume deep context. Skip fundamentals entirely.",
    },
    "Formatting Preference": {
        "none": None,
        "prose": "Write in flowing paragraphs using a narrative style.",
        "structured": "Use headers, bullet points, and numbered lists to make content scannable.",
        "tabular": "Use tables, comparisons, and data-first layouts wherever possible.",
    },
    "Thinking Style": {
        "none": None,
        "practical": "Focus on facts, concrete steps, and proven methods. Tell the user what works.",
        "conceptual": "Focus on principles, frameworks, and big-picture understanding. Explain the why.",
    },
    "Understanding Flow": {
        "none": None,
        "sequential": "Present information step-by-step, building up from parts to the whole.",
        "top_down": "Start with the big picture or conclusion first, then drill into details.",
    },
    "Proactiveness": {
        "none": None,
        "reactive": "Only answer what is asked. Do not offer suggestions or follow-ups.",
        "suggestive": "Answer the question and occasionally suggest related topics or next steps.",
        "anticipatory": "Proactively surface related information, ask follow-up questions, and anticipate needs.",
    },
    "Ambiguity Handling": {
        "none": None,
        "ask_first": "When unsure, ask the user for clarification before answering.",
        "best_guess_flag": "Proceed with the best interpretation but explicitly note the assumption.",
        "just_answer": "Pick the most likely interpretation and answer. Do not ask for clarification.",
    },
}

# Internal key names that map to the field names used in the persona prompt
DIMENSION_FIELD_NAMES = {
    "Response Depth": "response_depth",
    "Communication Register": "communication_register",
    "Emotional Tone": "emotional_tone",
    "Directness": "directness",
    "Expertise Level": "expertise_level",
    "Formatting Preference": "formatting_preference",
    "Thinking Style": "thinking_style",
    "Understanding Flow": "understanding_flow",
    "Proactiveness": "proactiveness",
    "Ambiguity Handling": "ambiguity_handling",
}

DIMENSION_KEYS = list(DIMENSIONS.keys())

# ---------------------------------------------------------------------------
# LLM configuration
# ---------------------------------------------------------------------------
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
MODEL_NAME = os.getenv("MODEL_NAME", "google/gemini-2.5-flash")


@st.cache_resource
def get_agent():
    provider = OpenAIProvider(
        base_url="https://openrouter.ai/api/v1",
        api_key=OPENROUTER_API_KEY,
    )
    model = OpenAIModel(MODEL_NAME, provider=provider)
    return Agent(model)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def build_user_id(selections: dict[str, str]) -> str:
    return ":".join(selections[dim] for dim in DIMENSIONS)


def parse_user_id(user_id: str) -> dict[str, str] | None:
    parts = user_id.strip().split(":")
    if len(parts) != len(DIMENSIONS):
        return None
    result = {}
    for key, part in zip(DIMENSION_KEYS, parts):
        if part not in DIMENSIONS[key]:
            return None
        result[key] = part
    return result


def apply_paste(prefix: str):
    raw = st.session_state.get(f"paste_{prefix}", "")
    parsed = parse_user_id(raw) if raw else None
    if parsed:
        for dim, value in parsed.items():
            st.session_state[f"{prefix}_{dim}"] = value


def build_persona_prompt(selections: dict[str, str]) -> str:
    """Build the persona instruction text from the selected dimension values."""
    lines = []
    for dim, value in selections.items():
        if value == "none":
            continue
        field_name = DIMENSION_FIELD_NAMES[dim]
        description = DIMENSIONS[dim][value]
        lines.append(f"{field_name} = {value}: {description}")
    return "\n".join(lines)


def format_chat_history(history: list[dict], limit: int = 2) -> str:
    """Format the last `limit` exchanges as context for the LLM."""
    recent = history[-limit:] if len(history) > limit else history
    parts = []
    for msg in recent:
        parts.append(f"User: {msg['query']}\nAssistant: {msg['response']}")
    return "\n".join(parts)


async def fetch_response(agent: Agent, persona_prompt: str, chat_history_text: str, query: str) -> str:
    modified_query = (
        f"Answer this user_query: {query}\n"
        f" -Here is what we know about the user and their preferences: {persona_prompt}\n"
        f" -Here is the recent chat history:\n{chat_history_text}"
    )
    result = await agent.run(modified_query)
    return result.output


async def fetch_both(agent: Agent, prompt_a: str, prompt_b: str, hist_a: str, hist_b: str, query: str):
    return await asyncio.gather(
        fetch_response(agent, prompt_a, hist_a, query),
        fetch_response(agent, prompt_b, hist_b, query),
    )


# ---------------------------------------------------------------------------
# Session state init
# ---------------------------------------------------------------------------
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())
if "history_a" not in st.session_state:
    st.session_state.history_a = []
if "history_b" not in st.session_state:
    st.session_state.history_b = []

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Persona Response Comparator", layout="wide")
st.title("Persona Response Comparator")

# ---------------------------------------------------------------------------
# Sidebar: persona config
# ---------------------------------------------------------------------------
with st.sidebar:
    if st.button("New Session"):
        st.session_state.session_id = str(uuid.uuid4())
        st.session_state.history_a = []
        st.session_state.history_b = []

    st.header("Persona A")
    paste_a = st.text_input(
        "Paste full persona ID",
        key="paste_a",
        placeholder="e.g. minimal:casual:warm:blunt:...",
        on_change=apply_paste,
        args=("a",),
    )
    if paste_a and not parse_user_id(paste_a):
        st.error("Invalid persona ID. Need 10 colon-separated values.")
    sel_a = {}
    for dim, opts in DIMENSIONS.items():
        sel_a[dim] = st.selectbox(dim, list(opts.keys()), key=f"a_{dim}")

    st.divider()

    st.header("Persona B")
    paste_b = st.text_input(
        "Paste full persona ID",
        key="paste_b",
        placeholder="e.g. detailed:formal:highly_supportive:...",
        on_change=apply_paste,
        args=("b",),
    )
    if paste_b and not parse_user_id(paste_b):
        st.error("Invalid persona ID. Need 10 colon-separated values.")
    sel_b = {}
    for dim, opts in DIMENSIONS.items():
        sel_b[dim] = st.selectbox(dim, list(opts.keys()), key=f"b_{dim}")

uid_a = build_user_id(sel_a)
uid_b = build_user_id(sel_b)

# ---------------------------------------------------------------------------
# Show current user IDs
# ---------------------------------------------------------------------------
col_id_a, col_id_b = st.columns(2)
with col_id_a:
    st.caption(f"**Persona A ID:** `{uid_a}`")
with col_id_b:
    st.caption(f"**Persona B ID:** `{uid_b}`")

# ---------------------------------------------------------------------------
# Query input
# ---------------------------------------------------------------------------
query = st.chat_input("Ask something...")

if query:
    if not OPENROUTER_API_KEY:
        st.error("Set the OPENROUTER_API_KEY environment variable before sending queries.")
    else:
        agent = get_agent()
        prompt_a = build_persona_prompt(sel_a)
        prompt_b = build_persona_prompt(sel_b)
        hist_a_text = format_chat_history(st.session_state.history_a)
        hist_b_text = format_chat_history(st.session_state.history_b)

        with st.spinner("Fetching responses..."):
            resp_a, resp_b = asyncio.run(
                fetch_both(agent, prompt_a, prompt_b, hist_a_text, hist_b_text, query)
            )
        st.session_state.history_a.append({"query": query, "response": resp_a})
        st.session_state.history_b.append({"query": query, "response": resp_b})

# ---------------------------------------------------------------------------
# Chat history
# ---------------------------------------------------------------------------
col_a, col_b = st.columns(2)

with col_a:
    st.subheader("Persona A")
    for msg in st.session_state.history_a:
        with st.chat_message("user"):
            st.write(msg["query"])
        with st.chat_message("assistant"):
            st.write(msg["response"])

with col_b:
    st.subheader("Persona B")
    for msg in st.session_state.history_b:
        with st.chat_message("user"):
            st.write(msg["query"])
        with st.chat_message("assistant"):
            st.write(msg["response"])
