from pathlib import Path
import sys
import json

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


# Project path

BASE_DIR = Path(__file__).resolve().parent

sys.path.insert(0, str(BASE_DIR))


# Existing ML imports

from src.predict import load_model, predict_sentiment
from src.aspect_analysis import analyze_aspects


# Database imports

from database.db import (
    create_table,
    insert_review,
    get_all_reviews
)


# New LLM import

from llm.routing import review_chain


# FastAPI application

app = FastAPI(
    title="AI-Powered Customer Review Intelligence System",
    description="ML, LLM and Customer Support Automation",
    version="2.0"
)


# Load ML model

model = load_model()

create_table()


# Input validation

class ReviewRequest(BaseModel):

    review: str = Field(
        min_length=3,
        max_length=5000
    )


# Home endpoint

@app.get("/")
def home():

    return {
        "message": "Customer Review Analytics API is running"
    }


# Analyze review

@app.post("/analyze")
def analyze_review(data: ReviewRequest):

    review = data.review.strip()

    if not review:

        raise HTTPException(
            status_code=400,
            detail="Review cannot be empty"
        )

    try:

        # Existing ML sentiment prediction

        ml_sentiment = predict_sentiment(
            model,
            review
        )

        # Existing aspect analysis

        aspects = analyze_aspects(review)

        # New LangChain workflow

        llm_result = review_chain.invoke(review)

        sentiment = llm_result["sentiment"]["sentiment"]

        severity = llm_result["severity"]["severity"]

        spam = llm_result["spam"]["is_spam"]

        topics = llm_result["topics"]["topics"]

        customer_reply = llm_result["customer_reply"]

        ticket = llm_result["ticket"]

        # Save results

        insert_review(

            review,

            str(ml_sentiment),

            aspects,

            severity,

            spam,

            topics,

            customer_reply,

            ticket
        )

        return {

            "review": review,

            "ml_sentiment": str(ml_sentiment),

            "llm_sentiment": llm_result["sentiment"],

            "severity": llm_result["severity"],

            "spam": llm_result["spam"],

            "topics": llm_result["topics"],

            "aspect_analysis": aspects,

            "customer_reply": customer_reply,

            "ticket": ticket,

            "message": "Review analyzed successfully"
        }

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )


# Retrieve all reviews

@app.get("/reviews")
def fetch_reviews():

    records = get_all_reviews()

    reviews = []

    for record in records:

        reviews.append({

            "id": record[0],

            "review": record[1],

            "sentiment": record[2],

            "aspect_analysis": record[3],

            "created_at": record[4],

            "severity": record[5],

            "spam": record[6],

            "topics": json.loads(record[7]) if record[7] else [],

            "customer_reply": record[8],

            "ticket": json.loads(record[9]) if record[9] else None

        })

    return {

        "total_reviews": len(reviews),

        "reviews": reviews

    }


# Health check

@app.get("/health")
def health_check():

    return {

        "status": "healthy",

        "model_loaded": model is not None

    }