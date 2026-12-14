"""Minimal Streamlit UI that handles the pause/resume flow.

Run:  streamlit run app.py
"""
import json
import re
from pathlib import Path

import streamlit as st

from scout.runner import ScoutRunner

st.set_page_config(page_title="Talent Market Scout", page_icon="🔎", layout="centered")
st.title("🔎 Talent Market Scout")
st.caption("Turn a hiring request into an evidence-backed market brief.")


@st.cache_resource
def get_runner() -> ScoutRunner:
    # One runner (graph + checkpointer + memory store) shared across reruns of the script.
    return ScoutRunner()


runner = get_runner()
step = st.session_state.get("step")        # the current Step, or None before the first run


def advance(new_step):
    st.session_state["step"] = new_step
    st.rerun()


# ------------------------------------------------------------ 1. request form
if step is None:
    with st.form("request"):
        role = st.text_input("Role", placeholder="e.g. Data Analyst")
        location = st.text_input("Location", placeholder="e.g. Bangalore")
        col1, col2 = st.columns(2)
        seniority = col1.text_input("Seniority (optional)")
        currency = col2.text_input("Currency (optional)", placeholder="e.g. INR")
        review = st.checkbox("Let me review the search plan before fetching", value=True)
        submitted = st.form_submit_button("Build market brief")
    if submitted:
        if not role.strip() or not location.strip():
            st.error("Please enter both a role and a location.")
        else:
            with st.spinner("Reading your request..."):
                new = runner.start({"role": role, "location": location,
                                    "seniority": seniority or None, "currency": currency or None},
                                   review_plan=review)
            advance(new)

# ------------------------------------------------------------ 2. pause: clarify
elif step.kind == "clarify":
    st.info("I need a little more information before searching.")
    with st.form("clarify"):
        answers = [st.text_input(q, key=f"q{i}") for i, q in enumerate(step.payload["questions"])]
        if st.form_submit_button("Continue"):
            with st.spinner("Updating the request..."):
                new = runner.resume(step.thread_id, answers)
            advance(new)

# ------------------------------------------------------------ 3. pause: approve plan
elif step.kind == "approve_plan":
    st.info("Here is the search I plan to run. Edit it if needed.")
    plan = step.payload["plan"]
    with st.form("plan"):
        titles = st.text_input("Job titles to search (comma separated)", ", ".join(plan["title_variants"]))
        loc = st.text_input("Location", plan["location"])
        days = st.number_input("Only postings from the last N days", 1, 120, plan["max_days_old"])
        if st.form_submit_button("Approve and fetch"):
            edits = {"title_variants": [t.strip() for t in titles.split(",") if t.strip()][:5],
                     "location": loc, "max_days_old": int(days)}
            with st.spinner("Fetching postings and analysing the market (this can take a minute)..."):
                new = runner.resume(step.thread_id, {"approved": True, "plan": edits})
            advance(new)

# ------------------------------------------------------------ 4. done
else:
    values = step.payload
    st.markdown(values["markdown"])
    col1, col2, col3 = st.columns(3)
    col1.download_button("Download JSON", json.dumps(values["brief"], indent=2), "brief.json")
    col2.download_button("Download Markdown", values["markdown"], "brief.md")
    if col3.button("Start over"):
        st.session_state.pop("step")
        st.rerun()

    # Saves the run into samples/<name>/ (used to create the two sample runs for submission).
    with st.expander("Save this run as a sample"):
        name = st.text_input("Folder name", placeholder="clear_data_analyst_bangalore")
        if st.button("Save to samples/") and name.strip():
            folder = Path("samples") / re.sub(r"[^a-zA-Z0-9_-]", "_", name.strip())
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "brief.json").write_text(json.dumps(values["brief"], indent=2), encoding="utf-8")
            (folder / "brief.md").write_text(values["markdown"], encoding="utf-8")
            qa = values["brief"]["run_notes"]["questions_and_answers"]
            (folder / "questions.json").write_text(json.dumps(qa, indent=2), encoding="utf-8")
            st.success(f"Saved to {folder}/")
