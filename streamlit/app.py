import sys
import json
import time
import uuid
from pathlib import Path

# Add the project root directory to Python path using pathlib
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

import streamlit as st
import pandas as pd

from config import DEFAULT_MODEL, TEXT_COLUMNS, LABEL_COLUMN, OUTPUTS_DIR
from evaluate import calculate_metrics
from llm.client import LLMClient
from llm.prompts import load_prompt
from pipeline.scam_detector.detector import ScamDetector

st.set_page_config(page_title="AI:- Aditya's Intelligence", page_icon="🤖", layout="wide")

STYLE_FILE = Path(__file__).parent / "style.css"
CHATS_FILE = OUTPUTS_DIR / "chats.json"  # Saved conversations, so history survives a page refresh
SECTION_ICONS = {"Chat": "💬", "Scam Detector": "🔍", "Dataset Evaluation": "📊"}
SECTIONS = list(SECTION_ICONS)
USER_AVATAR, ASSISTANT_AVATAR = "🧑", "🤖"
SUGGESTIONS = [
    ("💡", "Explain how large language models work, in simple terms"),
    ("🐍", "Write a Python function to reverse a string"),
    ("✈️", "Plan a 3-day trip to Jaipur"),
    ("✍️", "Help me write a polite leave request email"),
]

# Styling lives in style.css and is re-read on every run, so CSS edits apply on save.
st.markdown(f"<style>{STYLE_FILE.read_text()}</style>", unsafe_allow_html=True)


# ----------- Shared resources (created once, reused across reruns) ----------
@st.cache_resource
def get_detector(model: str) -> ScamDetector:
    return ScamDetector(model=model)


@st.cache_resource
def get_llm(model: str) -> LLMClient:
    return LLMClient(model_name=model)


# ----------- Helpers ----------
def loader(text: str = "Thinking") -> str:
    """Animated 'thinking' indicator shown while the model works."""
    return (f'<div class="thinking"><div class="thinking-orb"></div>'
            f'<span class="thinking-text">{text}</span>'
            f'<span class="thinking-dots"><i></i><i></i><i></i></span></div>')


def error_result(message: str) -> dict:
    return {
        "label": "Uncertain",
        "reasoning": f"Error processing message: {message}",
        "intent": "Could not determine",
        "risk_factors": ["processing_error"],
    }


def show_prediction(label: str) -> None:
    if label == "Scam":
        st.error(f"**PREDICTION: {label}**")
    elif label == "Not Scam":
        st.success(f"**PREDICTION: {label}**")
    else:
        st.warning(f"**PREDICTION: {label}**")


def load_chats() -> dict:
    try:
        return json.loads(CHATS_FILE.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def save_chats() -> None:
    CHATS_FILE.write_text(json.dumps(st.session_state.chats, ensure_ascii=False, indent=2))


def make_title(text: str, length: int = 34) -> str:
    text = " ".join(text.split())
    return text if len(text) <= length else text[:length].rstrip() + "…"


# ----------- Session state ----------
ss = st.session_state
ss.setdefault("chats", load_chats())   # {chat_id: {"title", "messages", "updated"}}
ss.setdefault("current_chat", None)    # None = a new chat that has no messages yet
ss.setdefault("section", SECTIONS[0])
ss.setdefault("last_section", SECTIONS[0])


# ----------- Callbacks (run before the script re-renders) ----------
def new_chat():
    ss.current_chat = None
    ss.section = ss.last_section = SECTIONS[0]


def open_chat(chat_id: str):
    ss.current_chat = chat_id
    ss.section = ss.last_section = SECTIONS[0]


def delete_chat(chat_id: str):
    ss.chats.pop(chat_id, None)
    if ss.current_chat == chat_id:
        ss.current_chat = None
    save_chats()


def clear_all_chats():
    ss.chats = {}
    ss.current_chat = None
    save_chats()


def keep_section():
    # Clicking the active segment would deselect it; keep a section selected instead.
    if ss.section is None:
        ss.section = ss.last_section
    else:
        ss.last_section = ss.section


def ask(prompt: str):
    ss.pending_prompt = prompt


# ----------- Sidebar ----------
with st.sidebar:
    st.button("✏️  New chat", on_click=new_chat, type="primary", use_container_width=True)

    query = st.text_input("Search chats", placeholder="🔍  Search chats", label_visibility="collapsed")

    chats = sorted(ss.chats.items(), key=lambda item: item[1].get("updated", 0), reverse=True)
    if query:
        q = query.lower()
        chats = [(cid, c) for cid, c in chats
                 if q in c["title"].lower() or any(q in m["content"].lower() for m in c["messages"])]

    st.markdown('<p class="sb-label">Recent</p>', unsafe_allow_html=True)
    if not chats:
        st.caption("No matching chats." if query else "Your conversations will appear here.")
    for chat_id, chat in chats:
        title_col, delete_col = st.columns([0.84, 0.16], gap="small", vertical_alignment="center")
        title_col.button(chat["title"], key=f"open_{chat_id}", on_click=open_chat, args=(chat_id,),
                         type="secondary" if chat_id == ss.current_chat else "tertiary",
                         use_container_width=True, help=chat["title"])
        delete_col.button("✕", key=f"del_{chat_id}", on_click=delete_chat, args=(chat_id,),
                          type="tertiary", help="Delete chat")

    # Footer, pinned to the bottom of the sidebar by CSS (.st-key-sb_footer in style.css)
    with st.container(key="sb_footer"):
        if ss.chats:
            st.button("🗑️  Clear all chats", key="clear_all", on_click=clear_all_chats, use_container_width=True)
        st.markdown('<div class="sb-footer"><div class="sb-avatar">AI</div>'
                    '<div><div class="sb-user">AI Assistant</div>'
                    '<div class="sb-sub">Powered by Google Gemini</div></div></div>', unsafe_allow_html=True)


# ----------- Heading and section switcher ----------
# Keep this HTML unindented: Markdown treats 4+ leading spaces as a code block.
st.markdown("""
<div class="hero">
<span class="hero-ai">AI</span><span class="hero-sep">:-</span>
<span class="hero-name"><span class="hl">A</span>ditya's <span class="hl">I</span>ntelligence</span>
</div>
<p class="hero-sub">Chat with the assistant, check a suspicious message, or evaluate the detector on a labelled dataset.</p>
""", unsafe_allow_html=True)

# A segmented control instead of st.tabs: only the active section is rendered, which lets the
# chat input be pinned to the bottom of the screen (st.tabs would show it on every tab).
section = st.segmented_control("Section", SECTIONS, key="section", on_change=keep_section,
                               format_func=lambda name: f"{SECTION_ICONS[name]} {name}",
                               label_visibility="collapsed") or ss.last_section

# ----------- Section 1: Chat ----------
if section == SECTIONS[0]:
    messages = ss.chats[ss.current_chat]["messages"] if ss.current_chat in ss.chats else []

    # Top-level chat input: Streamlit pins it to the bottom of the window. It's read first so the
    # welcome screen can be skipped as soon as the first message is sent.
    prompt = st.chat_input("Ask anything...") or ss.pop("pending_prompt", None)

    if not messages and not prompt:
        st.markdown('<div class="welcome"><div class="welcome-orb"><span>🤖</span></div>'
                    '<h2>How can I <span class="grad-text">help</span> you today?</h2>'
                    '<p>Ask me anything: questions, writing, code, ideas or just a chat.</p></div>',
                    unsafe_allow_html=True)
        with st.container(key="suggestions"):
            # One row of columns per pair, so cards in the same row line up
            for row in range(0, len(SUGGESTIONS), 2):
                for col, (i, (icon, text)) in zip(st.columns(2), enumerate(SUGGESTIONS[row:row + 2], start=row)):
                    col.button(f"{icon}  {text}", key=f"suggest_{i}", on_click=ask, args=(text,),
                               use_container_width=True)

    for msg in messages:
        with st.chat_message(msg["role"], avatar=USER_AVATAR if msg["role"] == "user" else ASSISTANT_AVATAR):
            st.markdown(msg["content"])

    if prompt:
        if ss.current_chat not in ss.chats:
            ss.current_chat = uuid.uuid4().hex[:10]
            ss.chats[ss.current_chat] = {"title": make_title(prompt), "messages": [], "updated": time.time()}
        chat = ss.chats[ss.current_chat]
        chat["messages"].append({"role": "user", "content": prompt})

        with st.chat_message("user", avatar=USER_AVATAR):
            st.markdown(prompt)
        with st.chat_message("assistant", avatar=ASSISTANT_AVATAR):
            box = st.empty()
            box.markdown(loader(), unsafe_allow_html=True)  # shown until the first words arrive
            try:
                reply = ""
                # The prompt file is read on every message so edits to chat.md apply without a restart
                for chunk in get_llm(DEFAULT_MODEL).chat_stream(chat["messages"],
                                                                system_instruction=load_prompt("chat.md")):
                    reply += chunk
                    box.markdown(reply + " ▌")
                if not reply.strip():
                    raise RuntimeError("the model returned an empty reply")
                box.markdown(reply)
            except Exception as e:
                # Drop the unanswered question so the user can simply send it again
                chat["messages"].pop()
                if not chat["messages"]:
                    del ss.chats[ss.current_chat]
                    ss.current_chat = None
                box.error(f"Sorry, I couldn't reply: {e}")
            else:
                chat["messages"].append({"role": "assistant", "content": reply})
                chat["updated"] = time.time()
                save_chats()
                st.rerun()  # refresh the sidebar so the chat appears under Recent

# ----------- Section 2: Scam Detector ----------
elif section == SECTIONS[1]:
    st.subheader("Analyze a Single Message")
    user_input = st.text_area("Enter the message to analyze:", height=150,
                              placeholder="Example: Congratulations! You've won $1000. Click here to claim...")

    if st.button("Analyze Message", type="primary"):
        if user_input.strip() == "":
            st.warning("Please enter a message to analyze.")
        else:
            status = st.empty()
            status.markdown(loader("Analyzing message"), unsafe_allow_html=True)
            try:
                result = get_detector(DEFAULT_MODEL).detect(user_input)
            except Exception as e:
                status.error(f"Analysis failed: {e}")
            else:
                status.empty()
                col1, col2 = st.columns([2, 1])
                with col1:
                    show_prediction(result.get("label", "Uncertain"))
                    st.info(f"**Intent Detected:** {result.get('intent', 'Unknown')}")
                with col2:
                    risk_factors = result.get("risk_factors", [])
                    if risk_factors:
                        st.subheader("Risk Factors")
                        for factor in risk_factors:
                            st.markdown(f"- {factor}")
                with st.expander("AI Reasoning Process", expanded=False):
                    st.write(result.get("reasoning", "No reasoning provided"))

# ----------- Section 3: Dataset Evaluation ----------
else:
    st.subheader("Evaluate the Detector on a Dataset")
    st.write(f"Upload a CSV file with a text column ({', '.join(f'`{c}`' for c in TEXT_COLUMNS)}) "
             f"and a `{LABEL_COLUMN}` column (`Scam` / `Not Scam`).")

    uploaded_file = st.file_uploader("Choose CSV file", type=["csv"])

    if uploaded_file:
        try:
            df = pd.read_csv(uploaded_file)
        except Exception as e:
            st.error(f"Error loading CSV file: {e}")
            st.stop()

        text_col = next((c for c in TEXT_COLUMNS if c in df.columns), None)
        if text_col is None or LABEL_COLUMN not in df.columns:
            st.error(f"CSV must contain one of {TEXT_COLUMNS} and a '{LABEL_COLUMN}' column.")
            st.stop()

        df = df.dropna(subset=[text_col, LABEL_COLUMN])
        unique_count = df[text_col].nunique()
        st.success(f"Dataset loaded: {len(df)} messages ({unique_count} unique)")
        if unique_count < len(df):
            st.caption("This dataset contains duplicate messages, so accuracy is measured on fewer distinct examples "
                       "than the row count suggests.")

        with st.expander("Sample Data", expanded=False):
            st.dataframe(df.head(), use_container_width=True)

        col1, col2 = st.columns([1, 1], vertical_alignment="bottom")
        with col1:
            limit = st.number_input("Limit messages (each one is an API call)",
                                    min_value=1, max_value=len(df), value=min(50, len(df)))
        with col2:
            run = st.button("Evaluate Dataset", type="primary")

        if run:
            subset = df.head(int(limit))
            messages = subset[text_col].astype(str).tolist()
            actual_labels = subset[LABEL_COLUMN].astype(str).tolist()

            detector = get_detector(DEFAULT_MODEL)
            status = st.empty()
            status.markdown(loader("Evaluating messages"), unsafe_allow_html=True)
            progress = st.progress(0.0, text="Starting...")
            predicted = []
            for i, message in enumerate(messages, start=1):
                try:
                    predicted.append(detector.detect(message))
                except Exception as e:
                    predicted.append(error_result(str(e)))
                progress.progress(i / len(messages), text=f"Processed {i} of {len(messages)} messages")
            progress.empty()
            status.empty()

            predicted_labels = [r.get("label", "Uncertain") for r in predicted]
            # Kept in session state so the results survive reruns (e.g. flipping the toggle below)
            ss.eval_results = {
                "file": uploaded_file.name,
                "metrics": calculate_metrics(actual_labels, predicted_labels),
                "table": pd.DataFrame({
                    "Message": messages,
                    "Actual": actual_labels,
                    "Predicted": predicted_labels,
                    "Correct": [a.strip().lower() == p.strip().lower()
                                for a, p in zip(actual_labels, predicted_labels)],
                    "Risk factors": [", ".join(r.get("risk_factors", [])) for r in predicted],
                }),
            }

        evaluation = ss.get("eval_results")
        if evaluation and evaluation["file"] == uploaded_file.name:
            results, results_df = evaluation["metrics"], evaluation["table"]

            st.success("Evaluation completed!")
            m1, m2, m3 = st.columns(3)
            m1.metric("Overall Accuracy", f"{results['accuracy']}%")
            m2.metric("Total Predictions", results["total"])
            m3.metric("Correct Predictions", results["correct"])

            st.subheader("Per-class metrics")
            st.dataframe(
                pd.DataFrame([
                    {"Class": label.title(), "Recall (%)": m["recall"], "F1-score (%)": m["f1_score"]}
                    for label, m in results["class_metrics"].items()
                ]),
                hide_index=True, use_container_width=True,
            )

            st.subheader("Per-message results")
            only_errors = st.toggle("Show only incorrect predictions")
            st.dataframe(results_df[~results_df["Correct"]] if only_errors else results_df,
                         hide_index=True, use_container_width=True)
            st.download_button("Download results as CSV", results_df.to_csv(index=False),
                               file_name="scamguard_results.csv", mime="text/csv")

## streamlit run streamlit/app.py
