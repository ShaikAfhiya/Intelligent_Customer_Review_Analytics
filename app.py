import streamlit as st
import requests
import pandas as pd


API_URL ="https://intelligent-customer-review-analytics.onrender.com/analyze"


st.set_page_config(
    page_title="Customer Review Intelligence",
    page_icon="📊",
    layout="wide"
)


st.title("AI-Powered Customer Review Intelligence")

st.caption(
    "Machine Learning + Gemini + LangChain"
)


# --------------------------------
# REVIEW ANALYSIS
# --------------------------------

st.header("Analyze Customer Review")

review = st.text_area(
    "Enter customer review",
    placeholder="The product stopped working after two days. I want a refund."
)


if st.button("Analyze Review", type="primary"):

    if not review.strip():

        st.warning("Please enter a review.")

    else:

        try:

            response = requests.post(
                f"{API_URL}/analyze",
                json={"review": review},
                timeout=120
            )

            response.raise_for_status()

            result = response.json()

            st.success("Review analyzed successfully!")

            # ML sentiment

            st.subheader("Traditional ML Sentiment")

            st.write(result["ml_sentiment"].upper())

            # LLM sentiment

            st.subheader("Gemini Sentiment")

            st.write(
                result["llm_sentiment"]["sentiment"].upper()
            )

            st.write(
                result["llm_sentiment"]["reason"]
            )

            # Severity

            st.subheader("Review Severity")

            severity = result["severity"]["severity"]

            if severity == "high":

                st.error("HIGH")

            elif severity == "medium":

                st.warning("MEDIUM")

            else:

                st.success("LOW")

            st.write(result["severity"]["reason"])

            # Spam detection

            st.subheader("Spam Detection")

            if result["spam"]["is_spam"]:

                st.error("Spam review")

            else:

                st.success("Not spam")

            st.write(result["spam"]["reason"])

            # Topics

            st.subheader("Extracted Topics")

            st.write(
                ", ".join(result["topics"]["topics"])
            )

            # Aspect analysis

            st.subheader("Existing Aspect Analysis")

            st.json(result["aspect_analysis"])

            # Customer reply

            st.subheader("Generated Customer Reply")

            st.info(result["customer_reply"])

            # Ticket

            st.subheader("Support Ticket")

            if result["ticket"]:

                st.json(result["ticket"])

            else:

                st.write("No support ticket required.")

        except requests.exceptions.RequestException as e:

            st.error(f"API connection error: {e}")

        except Exception as e:

            st.error(f"Error: {e}")


# --------------------------------
# DASHBOARD
# --------------------------------

st.divider()

st.header("Customer Review Dashboard")


try:

    response = requests.get(
        f"{API_URL}/reviews",
        timeout=30
    )

    response.raise_for_status()

    records = response.json()["reviews"]

    if records:

        df = pd.DataFrame(records)

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Total Reviews", len(df))

        col2.metric(
            "Positive Reviews",
            (df["sentiment"].str.lower() == "positive").sum()
        )

        col3.metric(
            "Negative Reviews",
            (df["sentiment"].str.lower() == "negative").sum()
        )

        col4.metric(
            "High Severity",
            (df["severity"].str.lower() == "high").sum()
        )

        st.subheader("Sentiment Distribution")

        sentiment_counts = df["sentiment"].value_counts()

        st.bar_chart(sentiment_counts)

        st.subheader("Severity Distribution")

        severity_counts = df["severity"].value_counts()

        st.bar_chart(severity_counts)

        st.subheader("Recent Reviews")

        st.dataframe(
            df[
                [
                    "id",
                    "review",
                    "sentiment",
                    "severity",
                    "spam",
                    "created_at"
                ]
            ],
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "Download CSV",
            df.to_csv(index=False).encode("utf-8"),
            "customer_reviews.csv",
            "text/csv"
        )

    else:

        st.info("No reviews available.")

except requests.exceptions.RequestException:

    st.warning(
        "Start the FastAPI backend to view the dashboard."
    )
