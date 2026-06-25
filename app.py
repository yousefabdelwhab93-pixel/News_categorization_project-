"""
app.py

News Categorization — Streamlit Application
Loads the exported TF-IDF + Linear SVM model and provides an interactive
interface for classifying news articles into 5 categories:
business, entertainment, politics, sport, tech.
"""

import streamlit as st
import pandas as pd
import plotly.graph_objects as go

from model.predict import inference
from model.preprocess import extract_text_from_url

# ----------------------------------------------------------------------
# Page configuration
# ----------------------------------------------------------------------
st.set_page_config(
    page_title="The Categorizer — News Desk",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="expanded",
)

CATEGORY_META = {
    "business":       {"color": "#2E5E4E", "icon": "💼", "label": "BUSINESS"},
    "entertainment":  {"color": "#A63D40", "icon": "🎬", "label": "ENTERTAINMENT"},
    "politics":       {"color": "#3B4A6B", "icon": "🏛️", "label": "POLITICS"},
    "sport":          {"color": "#C97B30", "icon": "🏆", "label": "SPORT"},
    "tech":           {"color": "#5B5F97", "icon": "💻", "label": "TECH"},
}

# ----------------------------------------------------------------------
# Custom CSS — editorial / newsroom aesthetic
# ----------------------------------------------------------------------
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@700;900&family=Source+Serif+Pro:wght@400;600&family=IBM+Plex+Mono:wght@400;500&display=swap');

    html, body, [class*="css"]  {
        font-family: 'Source Serif Pro', Georgia, serif;
    }

    .stApp {
        background-color: #FAF8F3;
    }

    .masthead {
        border-bottom: 4px solid #1A1A1A;
        padding-bottom: 0.6rem;
        margin-bottom: 0.3rem;
    }
    .masthead h1 {
        font-family: 'Playfair Display', serif;
        font-weight: 900;
        font-size: 3.2rem;
        letter-spacing: -0.5px;
        color: #1A1A1A;
        margin-bottom: 0;
        line-height: 1.05;
    }
    .masthead .kicker {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.78rem;
        letter-spacing: 2.5px;
        text-transform: uppercase;
        color: #A63D40;
        margin-bottom: 0.2rem;
    }
    .masthead .dateline {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.75rem;
        color: #6b6b6b;
        letter-spacing: 0.5px;
    }

    .section-label {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.72rem;
        letter-spacing: 2px;
        text-transform: uppercase;
        color: #A63D40;
        border-left: 3px solid #A63D40;
        padding-left: 0.5rem;
        margin: 1.2rem 0 0.6rem 0;
    }

    .verdict-card {
        border: 1px solid #1A1A1A;
        background: #FFFFFF;
        padding: 1.6rem 1.8rem;
        margin-top: 0.5rem;
    }
    .verdict-eyebrow {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.7rem;
        letter-spacing: 2px;
        text-transform: uppercase;
        color: #6b6b6b;
    }
    .verdict-category {
        font-family: 'Playfair Display', serif;
        font-weight: 900;
        font-size: 2.4rem;
        margin: 0.2rem 0 0.3rem 0;
    }
    .verdict-confidence {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.85rem;
        color: #1A1A1A;
    }

    .stButton button {
        font-family: 'IBM Plex Mono', monospace;
        background-color: #1A1A1A;
        color: #FAF8F3;
        border-radius: 0;
        border: none;
        letter-spacing: 1.5px;
        text-transform: uppercase;
        font-size: 0.8rem;
        padding: 0.6rem 1.6rem;
    }
    .stButton button:hover {
        background-color: #A63D40;
        color: #FFFFFF;
    }

    .stTextArea textarea, .stTextInput input {
        font-family: 'Source Serif Pro', Georgia, serif;
        border-radius: 0;
        border: 1px solid #1A1A1A;
    }

    [data-testid="stSidebar"] {
        background-color: #1A1A1A;
    }
    [data-testid="stSidebar"] * {
        color: #FAF8F3 !important;
    }

    hr {
        border-top: 1px solid #1A1A1A;
    }
</style>
""", unsafe_allow_html=True)

# ----------------------------------------------------------------------
# Masthead
# ----------------------------------------------------------------------
st.markdown("""
<div class="masthead">
    <div class="kicker">Machine Learning Desk · Est. Today</div>
    <h1>The Categorizer</h1>
    <div class="dateline">AUTOMATED NEWS DESK — SORTING STORIES INTO BUSINESS · ENTERTAINMENT · POLITICS · SPORT · TECH</div>
</div>
""", unsafe_allow_html=True)

st.write("")

# ----------------------------------------------------------------------
# Sidebar — about / info
# ----------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 📰 About This Desk")
    st.markdown(
        "This newsroom uses a **TF-IDF + Linear SVM** classifier trained on "
        "2,225 BBC News articles to sort any story into one of five beats."
    )
    st.markdown("---")
    st.markdown("### 🗂️ The Five Beats")
    for cat, meta in CATEGORY_META.items():
        st.markdown(f"{meta['icon']} **{meta['label']}**")
    st.markdown("---")
    st.markdown("### 📊 Model Performance")
    st.metric("Test Accuracy", "97.9%")
    st.metric("Macro F1-score", "97.9%")
    st.markdown("---")
    st.caption(
        "Built for the *Route AI/ML Final Projects* — Project 3.11: "
        "News Categorization Model."
    )

# ----------------------------------------------------------------------
# Main input area
# ----------------------------------------------------------------------
st.markdown('<div class="section-label">Submit a Story</div>', unsafe_allow_html=True)

input_mode = st.radio(
    "How would you like to submit the story?",
    ["✍️ Paste text", "🔗 Fetch from URL", "📄 Upload a .txt file"],
    horizontal=True,
    label_visibility="collapsed",
)

article_text = ""

if input_mode == "✍️ Paste text":
    article_text = st.text_area(
        "Article text",
        height=220,
        placeholder=(
            "Paste a news article here... e.g. \"The chancellor announced "
            "today that interest rates will remain unchanged amid concerns "
            "over inflation...\""
        ),
        label_visibility="collapsed",
    )

elif input_mode == "🔗 Fetch from URL":
    url_input = st.text_input(
        "Article URL",
        placeholder="https://www.bbc.com/news/articles/...",
        label_visibility="collapsed",
    )
    if url_input:
        with st.spinner("Fetching article from URL..."):
            try:
                article_text = extract_text_from_url(url_input)
                with st.expander("Preview fetched text"):
                    st.write(article_text[:1500] + ("..." if len(article_text) > 1500 else ""))
            except Exception as e:
                st.error(f"Couldn't fetch that URL: {e}")

else:  # Upload .txt
    uploaded_file = st.file_uploader("Upload article (.txt)", type=["txt"], label_visibility="collapsed")
    if uploaded_file is not None:
        article_text = uploaded_file.read().decode("utf-8", errors="ignore")
        with st.expander("Preview uploaded text"):
            st.write(article_text[:1500] + ("..." if len(article_text) > 1500 else ""))

word_count = len(article_text.split()) if article_text else 0
st.caption(f"Word count: {word_count}")

classify_clicked = st.button("Classify Story →", disabled=(word_count == 0))

# ----------------------------------------------------------------------
# Run inference and display verdict
# ----------------------------------------------------------------------
if classify_clicked and article_text.strip():
    try:
        with st.spinner("Reading the story..."):
            result = inference(article_text)

        category = result["category"]
        confidence = result["confidence"]
        all_probs = result["all_probabilities"]
        meta = CATEGORY_META.get(category, {"color": "#1A1A1A", "icon": "📰", "label": category.upper()})

        st.markdown('<div class="section-label">Editorial Verdict</div>', unsafe_allow_html=True)

        col1, col2 = st.columns([1, 1.4])

        with col1:
            st.markdown(f"""
            <div class="verdict-card">
                <div class="verdict-eyebrow">Filed Under</div>
                <div class="verdict-category" style="color:{meta['color']};">
                    {meta['icon']} {meta['label']}
                </div>
                <div class="verdict-confidence">
                    Confidence: <strong>{confidence*100:.1f}%</strong>
                </div>
            </div>
            """, unsafe_allow_html=True)

            if confidence < 0.5:
                st.warning(
                    "Low confidence — this story may straddle multiple beats "
                    "(e.g. business/tech or business/politics often overlap)."
                )

        with col2:
            probs_df = pd.DataFrame({
                "Category": [CATEGORY_META.get(c, {}).get("label", c.upper()) for c in all_probs.keys()],
                "Probability": [p * 100 for p in all_probs.values()],
                "raw_cat": list(all_probs.keys()),
            })

            fig = go.Figure(go.Bar(
                x=probs_df["Probability"],
                y=probs_df["Category"],
                orientation="h",
                marker_color=[CATEGORY_META.get(c, {}).get("color", "#1A1A1A") for c in probs_df["raw_cat"]],
                text=[f"{p:.1f}%" for p in probs_df["Probability"]],
                textposition="outside",
            ))
            fig.update_layout(
                title=dict(text="Confidence by Beat", font=dict(family="IBM Plex Mono", size=13)),
                xaxis=dict(title="", range=[0, 105], showgrid=False),
                yaxis=dict(title="", autorange="reversed"),
                plot_bgcolor="#FAF8F3",
                paper_bgcolor="#FAF8F3",
                font=dict(family="Source Serif Pro", size=13, color="#1A1A1A"),
                height=280,
                margin=dict(l=10, r=40, t=40, b=10),
            )
            st.plotly_chart(fig, use_container_width=True)

    except ValueError as ve:
        st.error(str(ve))
    except Exception as e:
        st.error(f"Something went wrong during classification: {e}")

elif classify_clicked:
    st.warning("Please provide some article text first.")

# ----------------------------------------------------------------------
# Footer
# ----------------------------------------------------------------------
st.markdown("---")
st.caption(
    "Model: TF-IDF (1–2 grams) + Linear SVM, calibrated for probability outputs. "
    "Trained on the BBC News dataset (2,225 articles, 5 categories). "
    "Built with Streamlit · scikit-learn."
)
