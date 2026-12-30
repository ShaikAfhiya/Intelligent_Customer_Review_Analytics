from langchain_core.runnables import (
    RunnableBranch,
    RunnableLambda
)

from llm.parallel_chain import parallel_chain
from llm.reply_chain import reply_chain
from llm.ticket import create_ticket


# Convert Pydantic results into dictionaries

def convert_result(data):

    data["sentiment"] = data["sentiment"].model_dump()

    data["severity"] = data["severity"].model_dump()

    data["spam"] = data["spam"].model_dump()

    data["topics"] = data["topics"].model_dump()

    return data


# Generate customer reply

def process_review(data, create_support_ticket):

    sentiment = data["sentiment"]["sentiment"]

    severity = data["severity"]["severity"]

    topics = data["topics"]["topics"]

    reply = reply_chain.invoke({

        "review": data["review"],

        "sentiment": sentiment,

        "severity": severity,

        "topics": ", ".join(topics)
    })

    ticket = None

    if create_support_ticket:

        ticket = create_ticket(
            data["review"],
            severity,
            topics
        )

    return {

        "review": data["review"],

        "sentiment": data["sentiment"],

        "severity": data["severity"],

        "spam": data["spam"],

        "topics": data["topics"],

        "customer_reply": reply.content,

        "ticket": ticket
    }


# High severity route

high_route = RunnableLambda(
    lambda data: process_review(data, True)
)


# Normal route

normal_route = RunnableLambda(
    lambda data: process_review(data, False)
)


# RunnableBranch

routing_chain = RunnableBranch(

    (
        lambda data: data["severity"]["severity"].lower() == "high",
        high_route
    ),

    normal_route
)


# Complete workflow

review_chain = (

    parallel_chain

    | RunnableLambda(convert_result)

    | routing_chain

)