import streamlit as st

from message_intel import analyze_message
from ui import chips, hero, inject_theme, pill

st.set_page_config(page_title="Message Intelligence | LinguaScope", page_icon="", layout="wide")
inject_theme()

hero(
    " Message Intelligence",
    "Paste any message and get its language, deadlines, amounts, action items and ready-to-send replies.",
)

EXAMPLES = {
    "College notice": (
        "Hi all, please submit the DBMS assignment by 12 Oct 2026 at 5 pm. "
        "Fee of Rs. 1,500 is due tomorrow. Contact 9876543210 or "
        "exam@college.edu.in for doubts."
    ),
    "Hinglish chat": "Bhai kal ka meeting kab hai? Mujhe jaldi batao, paisa bhejna hai.",
    "Hindi message": "कृपया कल तक फीस जमा करें।",
    "Bill reminder": (
        "Reminder: your electricity bill of ₹2,340 is due on 15 Oct. "
        "Pay before 6 pm to avoid a late fee."
    ),
}

choice = st.radio("Try an example", ["Write my own"] + list(EXAMPLES), index=1, horizontal=True)
default = EXAMPLES.get(choice, "")
message = st.text_area("Message", value=default, height=150, key=f"msg_{choice}",
                       placeholder="Paste a WhatsApp message, email or notice here...")

if st.button("Analyze message", type="primary"):
    try:
        result = analyze_message(message)
    except (TypeError, ValueError) as error:
        st.warning(str(error))
        st.stop()

    urgency = result["urgency"]["level"]
    level_css = {"Low": "low", "Medium": "mid", "High": "high"}[urgency]

    st.markdown(
        pill(f"Urgency: {urgency}", level_css)
        + pill(f"Intent: {result['intent']}", "low")
        + (pill(f"Tone: {result['sentiment']}", "low") if result["sentiment"] else ""),
        unsafe_allow_html=True,
    )

    c1, c2, c3 = st.columns(3)
    c1.metric("Language", result["language"]["language"])
    c2.metric("Words", result["word_count"])
    c3.metric("Reading time", f"{result['reading_seconds']} sec")
    st.caption(f"Language detected using: {result['language']['method']}")

    st.subheader(" Key facts")
    facts = result["facts"]
    left, right = st.columns(2)
    with left:
        st.markdown("**Dates**")
        st.markdown(chips(facts["dates"]), unsafe_allow_html=True)
        st.markdown("**Times**")
        st.markdown(chips(facts["times"]), unsafe_allow_html=True)
        st.markdown("**Amounts**")
        st.markdown(chips(facts["amounts"]), unsafe_allow_html=True)
    with right:
        st.markdown("**Phone numbers**")
        st.markdown(chips(facts["phones"]), unsafe_allow_html=True)
        st.markdown("**Emails**")
        st.markdown(chips(facts["emails"]), unsafe_allow_html=True)
        st.markdown("**Links**")
        st.markdown(chips(facts["links"]), unsafe_allow_html=True)

    st.subheader(" Action items")
    if result["actions"]:
        st.dataframe(
            [{"Task": a["task"], "Due": a["due"]} for a in result["actions"]],
            hide_index=True,
            use_container_width=True,
        )
    else:
        st.info("No requests or tasks were found in this message.")

    st.subheader(" Suggested replies")
    for suggestion in result["replies"]:
        st.markdown(f"**{suggestion['label']}**")
        st.code(suggestion["reply"], language=None)

    if result["urgency"]["signals"]:
        st.caption("Urgency signals found: " + ", ".join(result["urgency"]["signals"]))

st.divider()
st.caption(
    "Works offline using rules and the LinguaScope models. Tone is shown only for "
    "English and is reported as Neutral when the small model is unsure."
)
