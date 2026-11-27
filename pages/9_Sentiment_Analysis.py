
import streamlit as st

from sentiment_utils import build_sentiment_model, analyze_sentiment


st.set_page_config(
    page_title="Sentiment Analysis | LinguaScope",
    page_icon="",
    layout="centered",
)


@st.cache_resource
def get_model():
    return build_sentiment_model()


st.title(" Sentiment Analysis")
st.write(
    "Analyze whether a text expresses a positive or negative "
    "sentiment using a machine-learning model."
)

st.info(
    "This is a learning model trained on a small example dataset. "
    "It may not correctly interpret sarcasm, complex negation, "
    "or every sentence."
)

model = get_model()

user_text = st.text_area(
    "Enter your text",
    placeholder="Example: I don't like this product.",
    height=150,
)

if st.button("Analyze Sentiment", type="primary"):
    if not user_text.strip():
        st.warning("Please enter some text first.")
    else:
        try:
            result = analyze_sentiment(user_text, model=model)

            st.subheader("Analysis Result")

            if result["sentiment"] == "Positive":
                st.success("Sentiment: Positive ")
            else:
                st.error("Sentiment: Negative ️")

            st.metric(
                "Model probability for selected label",
                f"{result['confidence'] * 100:.1f}%",
            )

            st.caption(f"Prediction method: {result['method']}")

            st.caption(
                "The probability comes from the machine-learning model. "
                "When phrase detection changes the label, this probability "
                "does not measure the reliability of that correction."
            )

        except (TypeError, ValueError) as error:
            st.warning(str(error))

st.divider()
st.subheader("Try these examples")

examples = [
    "I does not like this",
    "I don't like this product",
    "I hate this product",
    "I really like this",
    "This is wonderful",
]

for index, example in enumerate(examples):
    if st.button(example, key=f"sentiment_example_{index}"):
        result = analyze_sentiment(example, model=model)

        if result["sentiment"] == "Positive":
            st.success(f"Positive: {example}")
        else:
            st.error(f"Negative: {example}")

        st.caption(f"Method: {result['method']}")