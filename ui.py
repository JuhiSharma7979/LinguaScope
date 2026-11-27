"""Shared look and feel for LinguaScope pages."""

import streamlit as st

_CSS = """
<style>
.ls-hero {
    background: linear-gradient(135deg, #0B2E3A 0%, #1F8A8A 100%);
    color: #ffffff;
    padding: 2rem 2.2rem;
    border-radius: 18px;
    margin-bottom: 1.4rem;
}
.ls-hero h1 { color: #ffffff; margin: 0 0 .3rem 0; font-size: 2.2rem; }
.ls-hero p  { color: #D6ECEC; margin: 0; font-size: 1.05rem; }
.ls-card {
    border: 1px solid rgba(31,138,138,.25);
    background: rgba(31,138,138,.07);
    border-radius: 14px;
    padding: 1rem 1.1rem;
    min-height: 9.5rem;
}
.ls-card h4 { margin: 0 0 .4rem 0; padding: 0; font-size: 1.15rem; }
.ls-card p  { margin: 0; opacity: .85; font-size: .95rem; }
.ls-pill {
    display: inline-block; padding: .15rem .7rem; border-radius: 999px;
    font-weight: 600; font-size: .85rem; margin-right: .4rem;
}
.ls-low  { background: #DDF3E4; color: #14532D; }
.ls-mid  { background: #FFF1CC; color: #7A4B00; }
.ls-high { background: #FCDADA; color: #7F1D1D; }
.ls-chip {
    display: inline-block; padding: .2rem .65rem; margin: .15rem .25rem .15rem 0;
    border-radius: 8px; background: rgba(31,138,138,.15); font-size: .9rem;
}
</style>
"""


def inject_theme():
    st.markdown(_CSS, unsafe_allow_html=True)


def hero(title, subtitle):
    st.markdown(
        f'<div class="ls-hero"><h1>{title}</h1><p>{subtitle}</p></div>',
        unsafe_allow_html=True,
    )


def card(title, text):
    return f'<div class="ls-card"><h4>{title}</h4><p>{text}</p></div>'


def pill(label, level):
    css = {"low": "ls-low", "mid": "ls-mid", "high": "ls-high"}[level]
    return f'<span class="ls-pill {css}">{label}</span>'


def chips(items):
    from html import escape

    return "".join(f'<span class="ls-chip">{escape(str(i))}</span>' for i in items) or "None found"
