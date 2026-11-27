import streamlit as st

from languages import display_name
from linguascope import detect_language, translate_text
from translator import Translator, get_translator, language_choices

st.set_page_config(page_title="Language Converter | LinguaScope", layout="wide")
st.title("Language Converter")
st.write(
    "Convert a sentence into another language. The source language is detected "
    "automatically. Works offline for known everyday sentences; for brand-new "
    "sentences install an optional engine (see the note below)."
)

choices = language_choices()
names = [n for _, n in choices]
label_by_name = {n: l for l, n in choices}

text = st.text_area("Text to convert", height=120, placeholder="Where is the railway station?")
col1, col2, col3 = st.columns(3)
src_mode = col1.selectbox("Source language", ["Detect automatically"] + names)
target_name = col2.selectbox("Convert into", names, index=names.index("English") if "English" in names else 0)
threshold = col3.slider("Minimum match quality", 0.30, 0.95, 0.90, 0.05,
                        help="Higher = fewer answers but more reliable.")

if st.button("Convert", type="primary") and text.strip():
    if src_mode == "Detect automatically":
        det = detect_language(text)
        source = det["code"]
        st.caption(f"Detected source language: **{det['language']}** ({det['confidence']:.0%} confidence)")
    else:
        source = label_by_name[src_mode]
    tr = get_translator()
    tr.threshold = threshold
    res = tr.translate(text, source, label_by_name[target_name])
    if res["text"]:
        st.success(res["text"])
        conf = res.get("confidence")
        c1, c2 = st.columns(2)
        c1.metric("Method", res["method"])
        c2.metric("Match confidence", "n/a" if conf is None else f"{conf:.0%}")
        if res.get("note"):
            st.warning(res["note"])
    else:
        st.error(res.get("note") or "No reliable translation found.")

st.divider()
engine = Translator.engine_available()
st.markdown(
    f"**Optional full-sentence engine:** {engine or 'not installed'}  \n"
    "Install `pip install deep-translator` (online) or `pip install argostranslate` "
    "(offline models) to translate sentences that are not in the built-in memory."
)
with st.expander("How this works"):
    st.write(
        "The offline memory holds tens of thousands of aligned sentence pairs in 100+ "
        "languages. A sentence is matched to the closest known sentence and its "
        "translation is returned together with a confidence score. Any language pair "
        "works through English. If nothing is close enough the app says so instead of guessing."
    )