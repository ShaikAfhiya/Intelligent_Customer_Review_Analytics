
import streamlit as st
import requests
import pandas as pd


# --------------------------------
# API CONFIGURATION
# --------------------------------

BASE_URL = "https://intelligent-customer-review-analytics.onrender.com"

ANALYZE_URL = f"{BASE_URL}/analyze"
REVIEWS_URL = f"{BASE_URL}/reviews"


# --------------------------------
# PAGE CONFIGURATION
# --------------------------------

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
    placeholder="The product stopped working after two days. I want a refund.",
    height=120
)


if st.button("Analyze Review", type="primary"):

    if not review.strip():

        st.warning("Please enter a review.")

    else:

        try:

            with st.spinner("Analyzing customer review..."):

                response = requests.post(
                    ANALYZE_URL,
                    json={"review": review},
                    timeout=180
                )

                response.raise_for_status()

                result = response.json()

            st.success("Review analyzed successfully!")

            # --------------------------------
            # ML SENTIMENT
            # --------------------------------

            st.subheader("Traditional ML Sentiment")

            st.write(
                result["ml_sentiment"].upper()
            )

            # --------------------------------
            # LLM SENTIMENT
            # --------------------------------

            st.subheader("Gemini Sentiment")

            st.write(
                result["llm_sentiment"]["sentiment"].upper()
            )

            st.write(
                result["llm_sentiment"]["reason"]
            )

            # --------------------------------
            # SEVERITY
            # --------------------------------

            st.subheader("Review Severity")

            severity = result["severity"]["severity"].lower()

            if severity == "high":

                st.error("HIGH")

            elif severity == "medium":

                st.warning("MEDIUM")

            else:

                st.success("LOW")

            st.write(
                result["severity"]["reason"]
            )

            # --------------------------------
            # SPAM DETECTION
            # --------------------------------

            st.subheader("Spam Detection")

            if result["spam"]["is_spam"]:

                st.error("Spam review")

            else:

                st.success("Not spam")

            st.write(
                result["spam"]["reason"]
            )

            # --------------------------------
            # TOPIC EXTRACTION
            # --------------------------------

            st.subheader("Extracted Topics")

            topics = result["topics"]["topics"]

            st.write(
                ", ".join(topics)
            )

            # --------------------------------
            # ASPECT ANALYSIS
            # --------------------------------

            st.subheader("Existing Aspect Analysis")

            st.json(
                result["aspect_analysis"]
            )

            # --------------------------------
            # CUSTOMER REPLY
            # --------------------------------

            st.subheader("Generated Customer Reply")

            st.info(
                result["customer_reply"]
            )

            # --------------------------------
            # SUPPORT TICKET
            # --------------------------------

            st.subheader("Support Ticket")

            if result["ticket"]:

                st.json(
                    result["ticket"]
                )

            else:

                st.write("No support ticket required.")

        except requests.exceptions.Timeout:

            st.error(
                "The API request timed out. Please try again."
            )

        except requests.exceptions.ConnectionError:

            st.error(
                "Cannot connect to the FastAPI backend. "
                "Please check whether the Render service is running."
            )

        except requests.exceptions.HTTPError as e:

            st.error(
                f"API returned an HTTP error: {e}"
            )

            try:
                st.json(response.json())
            except ValueError:
                st.write(response.text)

        except KeyError as e:

            st.error(
                f"Expected field missing from API response: {e}"
            )

            st.json(result)

        except Exception as e:

            st.error(
                f"Error: {e}"
            )


# --------------------------------
# CUSTOMER REVIEW DASHBOARD
# --------------------------------

st.divider()

st.header("Customer Review Dashboard")


try:

    with st.spinner("Loading customer reviews..."):

        response = requests.get(
            REVIEWS_URL,
            timeout=60
        )

        response.raise_for_status()

        records = response.json()["reviews"]


    if records:

        df = pd.DataFrame(records)

        # --------------------------------
        # DASHBOARD METRICS
        # --------------------------------

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Total Reviews",
            len(df)
        )

        col2.metric(
            "Positive Reviews",
            (
                df["sentiment"].astype(str).str.lower()
                == "positive"
            ).sum()
        )

        col3.metric(
            "Negative Reviews",
            (
                df["sentiment"].astype(str).str.lower()
                == "negative"
            ).sum()
        )

        col4.metric(
            "High Severity",
            (
                df["severity"].astype(str).str.lower()
                == "high"
            ).sum()
        )

        # --------------------------------
        # SENTIMENT DISTRIBUTION
        # --------------------------------

        st.subheader("Sentiment Distribution")

        sentiment_counts = df["sentiment"].value_counts()

        st.bar_chart(
            sentiment_counts
        )

        # --------------------------------
        # SEVERITY DISTRIBUTION
        # --------------------------------

        st.subheader("Severity Distribution")

        severity_counts = df["severity"].value_counts()

        st.bar_chart(
            severity_counts
        )

        # --------------------------------
        # RECENT REVIEWS
        # --------------------------------

        st.subheader("Recent Reviews")

        display_columns = [
            "id",
            "review",
            "sentiment",
            "severity",
            "spam",
            "created_at"
        ]

        available_columns = [
            column
            for column in display_columns
            if column in df.columns
        ]

        st.dataframe(
            df[available_columns],
            use_container_width=True,
            hide_index=True
        )

        # --------------------------------
        # DOWNLOAD CSV
        # --------------------------------

        st.download_button(
            label="Download CSV",
            data=df.to_csv(index=False).encode("utf-8"),
            file_name="customer_reviews.csv",
            mime="text/csv"
        )

    else:

        st.info("No reviews available.")


except requests.exceptions.Timeout:

    st.warning(
        "Dashboard request timed out. Please try again."
    )

except requests.exceptions.ConnectionError:

    st.warning(
        "Cannot connect to the FastAPI backend."
    )

except requests.exceptions.HTTPError as e:

    st.error(
        f"Dashboard API error: {e}"
    )

except Exception as e:

    st.error(
        f"Dashboard error: {e}"
    )
