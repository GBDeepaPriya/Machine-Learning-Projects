import streamlit as st
import pandas as pd
import joblib
import plotly.express as px

from wordcloud import WordCloud
import matplotlib.pyplot as plt

# IMPORTANT FIX — Add project root path
import sys
import os

current_dir = os.path.dirname(__file__)
project_root = os.path.abspath(os.path.join(current_dir, ".."))

if project_root not in sys.path:
    sys.path.append(project_root)

# Now import works
from src.predict import predict_single, predict_batch


# Page Config
st.set_page_config(
    page_title="Sentiment Dashboard",
    layout="wide"
)

st.title("📊 Social Media Sentiment Analysis Dashboard")

st.markdown(
"""
Analyze social media comments and visualize sentiment trends.
"""
)

# Sidebar
st.sidebar.header("⚙️ Dashboard Controls")

option = st.sidebar.radio(
    "Select Mode",
    ["Single Text Prediction",
     "Upload CSV File"]
)

# -------------------------
# SINGLE TEXT
# -------------------------

if option == "Single Text Prediction":

    st.subheader("🔍 Predict Sentiment")

    user_text = st.text_area(
        "Enter your text:"
    )

    if st.button("Predict Sentiment"):

        if user_text:

            sentiment = predict_single(
                user_text
            )

            if sentiment == "positive":
                st.success(
                    f"Sentiment: {sentiment}"
                )

            elif sentiment == "negative":
                st.error(
                    f"Sentiment: {sentiment}"
                )

            else:
                st.info(
                    f"Sentiment: {sentiment}"
                )

        else:
            st.warning(
                "Please enter text."
            )


# -------------------------
# CSV UPLOAD
# -------------------------

elif option == "Upload CSV File":

    st.subheader("📂 Upload CSV File")

    uploaded_file = st.file_uploader(
        "Upload CSV with 'text' column",
        type=["csv"]
    )

    if uploaded_file:

        df = pd.read_csv(uploaded_file)

        st.write(
            "### Dataset Preview",
            df.head()
        )

        # Predict
        df = predict_batch(df)

        st.write(
            "### Predictions",
            df.head()
        )

        # Sentiment Count
        sentiment_counts = (
            df["Predicted_Sentiment"]
            .value_counts()
            .reset_index()
        )

        sentiment_counts.columns = [
            "Sentiment",
            "Count"
        ]

        # PIE CHART
        pie_chart = px.pie(
            sentiment_counts,
            names="Sentiment",
            values="Count",
            title="Sentiment Distribution"
        )

        st.plotly_chart(
            pie_chart,
            use_container_width=True
        )

        # BAR CHART
        bar_chart = px.bar(
            sentiment_counts,
            x="Sentiment",
            y="Count",
            title="Sentiment Count"
        )

        st.plotly_chart(
            bar_chart,
            use_container_width=True
        )

        # WORD CLOUD
        st.subheader("☁️ Word Cloud")

        text_data = " ".join(
            df["text"]
        )

        wordcloud = WordCloud(
            width=800,
            height=400,
            background_color="white"
        ).generate(text_data)

        fig, ax = plt.subplots()

        ax.imshow(
            wordcloud,
            interpolation="bilinear"
        )

        ax.axis("off")

        st.pyplot(fig)

        # DOWNLOAD OPTION
        st.subheader(
            "⬇️ Download Results"
        )

        csv = df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            label="Download CSV",
            data=csv,
            file_name="predicted_sentiments.csv",
            mime="text/csv"
        )