"""AI Business Assistant: natural-language questions answered by calling RainBiz's own calculation tools."""
from __future__ import annotations

import json

import streamlit as st

from src.ai.assistant import BusinessAssistant, llm_status
from src.ai.tools import TOOLS
from src.utils import ui

ui.ensure_app(__file__)

ctx = ui.require_ctx()
ui.header("AI Business Assistant", "Ask about ordering, stock-out risk, suppliers, rainfall effects, competitors and launch feasibility")
ui.synthetic_notice(ctx)

session_key = st.session_state.get("session_openai_key")
status = llm_status(session_key)
c1, c2 = st.columns([3, 2])
with c1:
    if status["ready"]:
        st.success(f"OpenAI assistant is active (model `{status['model']}`, key from {status['source']}). Every number it reports comes from RainBiz tools.")
    else:
        why = "no `OPENAI_API_KEY` configured" if not status["configured"] else "the `openai` package is not installed"
        st.info(f"OpenAI is not available ({why}). The assistant still works in **offline mode**: it recognises common questions and answers them by calling the same tools "
                "with templated text. Add a key to `.env` (see README) for free-form conversation.")
with c2:
    with st.expander("Use a key for this session only"):
        k = st.text_input("OpenAI API key", type="password", placeholder="sk-...", help="Kept in memory for this browser session; never written to disk or shown.")
        if st.button("Use key") and k.strip():
            st.session_state["session_openai_key"] = k.strip()
            st.rerun()
        if session_key and st.button("Forget key"):
            st.session_state.pop("session_openai_key", None)
            st.rerun()

EXAMPLES = ["How many umbrellas should I order next week?", "Which products might stock out soon?", "Is the wholesale price favourable for SHP-01?",
            "How does rainfall affect my sales?", "Is NEW-02 feasible to launch?", "What is the break-even quantity for NEW-01?", "Who are the closest competitors to NEW-03?",
            "Which forecasting model performs best?"]
if "chat" not in st.session_state:
    st.session_state["chat"] = []
cols = st.columns(4)
for i, ex in enumerate(EXAMPLES):
    if cols[i % 4].button(ex, key=f"ex{i}", width="stretch"):
        st.session_state["pending"] = ex

for m in st.session_state["chat"]:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("tools"):
            with st.expander(f"Tools used ({len(m['tools'])})"):
                for t in m["tools"]:
                    st.markdown(f"**{t['name']}** `{json.dumps(t['arguments'])}`")
                    st.json(t["result"], expanded=False)

q = st.chat_input("Ask a question about your umbrella business...") or st.session_state.pop("pending", None)
if q:
    st.session_state["chat"].append({"role": "user", "content": q})
    with st.chat_message("user"):
        st.markdown(q)
    with st.chat_message("assistant"):
        with st.spinner("Thinking and calling tools..."):
            bot = BusinessAssistant(ctx, session_key)
            hist = [{"role": m["role"], "content": m["content"]} for m in st.session_state["chat"] if m["role"] in ("user", "assistant")][-12:]
            reply = bot.chat(hist)
        if reply.error and reply.used_llm:
            st.error(reply.error)
            text = "Sorry - I could not complete that request. " + reply.error
        else:
            text = reply.text
            st.markdown(text)
            if reply.error:
                st.caption("Offline mode: " + reply.error)
        if reply.tool_calls:
            with st.expander(f"Tools used ({len(reply.tool_calls)})"):
                for t in reply.tool_calls:
                    st.markdown(f"**{t['name']}** `{json.dumps(t['arguments'])}`")
                    st.json(t["result"], expanded=False)
    st.session_state["chat"].append({"role": "assistant", "content": text, "tools": reply.tool_calls})

with st.sidebar:
    if st.button("Clear conversation"):
        st.session_state["chat"] = []
        st.rerun()
with st.expander("What can the assistant do? (tool list)"):
    for t in TOOLS:
        st.markdown(f"- **{t.name}** - {t.description}")
    st.caption("The model never calculates business numbers itself; it chooses tools, and RainBiz's deterministic engines and trained models produce every figure. "
               "Only tool results (not your database) are sent to OpenAI when a key is configured.")
