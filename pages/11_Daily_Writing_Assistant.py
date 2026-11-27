
import streamlit as st

from writing_assistant import (
    EMAIL_TEMPLATES,
    check_writing,
    create_email,
    improve_tone,
)


st.set_page_config(
    page_title="Daily Writing Assistant | LinguaScope",
    page_icon="️",
    layout="wide",
)

st.title("️ Daily Writing Assistant")
st.write(
    "Draft professional emails, improve everyday messages, "
    "and check common writing issues."
)

st.info(
    "This tool uses simple templates and writing rules. "
    "Always review the result before sending it."
)

email_tab, tone_tab, review_tab = st.tabs(
    [
        " Email Writer",
        " Improve Message",
        " Writing Review",
    ]
)


# ------------------------------------------------------------
# TAB 1: EMAIL WRITER
# ------------------------------------------------------------

with email_tab:
    st.subheader("Create an email draft")

    email_type = st.selectbox(
        "What type of email do you need?",
        list(EMAIL_TEMPLATES.keys()),
    )

    recipient = st.text_input(
        "Recipient or topic",
        placeholder="Example: Professor Sharma or the internship team",
    )

    details = st.text_area(
        "What do you want to say?",
        placeholder=(
            "Explain your request, reason, important dates, "
            "or other details."
        ),
        height=150,
        key="email_details",
    )

    sender = st.text_input(
        "Your name",
        placeholder="Enter your name",
        key="email_sender",
    )

    if st.button("Generate Email", type="primary", key="make_email"):
        try:
            draft = create_email(
                purpose=email_type,
                recipient=recipient,
                key_details=details,
                sender_name=sender or "Your Name",
            )
            st.session_state["writing_email_draft"] = draft
        except ValueError as error:
            st.warning(str(error))

    if st.session_state.get("writing_email_draft"):
        st.markdown("#### Your email draft")

        st.text_area(
            "Review and edit your email",
            value=st.session_state["writing_email_draft"],
            height=300,
            key="email_output",
        )

        st.download_button(
            "⬇️ Download Email",
            data=st.session_state["writing_email_draft"],
            file_name="linguascope_email.txt",
            mime="text/plain",
            key="download_email",
        )


# ------------------------------------------------------------
# TAB 2: IMPROVE MESSAGE TONE
# ------------------------------------------------------------

with tone_tab:
    st.subheader("Make your message clearer")

    original_message = st.text_area(
        "Enter your original message",
        placeholder=(
            "Example: hey sir give me the assignment details "
            "asap thanks"
        ),
        height=150,
        key="original_message",
    )

    tone = st.selectbox(
        "Choose a tone",
        ["Polite", "Professional", "Friendly", "Concise"],
    )

    if st.button(
        "Improve Message",
        type="primary",
        key="improve_message",
    ):
        try:
            improved = improve_tone(original_message, tone=tone)
            st.session_state["writing_improved_message"] = improved
        except ValueError as error:
            st.warning(str(error))

    if st.session_state.get("writing_improved_message"):
        st.markdown("#### Improved message")

        st.text_area(
            "Review and edit the improved text",
            value=st.session_state["writing_improved_message"],
            height=180,
            key="improved_message_output",
        )

        st.download_button(
            "⬇️ Download Message",
            data=st.session_state["writing_improved_message"],
            file_name="linguascope_message.txt",
            mime="text/plain",
            key="download_message",
        )


# ------------------------------------------------------------
# TAB 3: BASIC WRITING REVIEW
# ------------------------------------------------------------

with review_tab:
    st.subheader("Review your writing")

    review_text = st.text_area(
        "Paste text to review",
        placeholder="Enter an assignment paragraph, email, or message.",
        height=180,
        key="review_text",
    )

    if st.button(
        "Check Writing",
        type="primary",
        key="check_writing_button",
    ):
        try:
            st.session_state["writing_review_results"] = check_writing(
                review_text
            )
        except (TypeError, ValueError) as error:
            st.warning(str(error))

    if st.session_state.get("writing_review_results"):
        st.markdown("#### Suggestions")

        for suggestion in st.session_state["writing_review_results"]:
            st.write(f"• {suggestion}")

st.divider()

st.caption(
    "LinguaScope Daily Writing Assistant | "
    "Template-based drafting and basic rule-based suggestions."
)