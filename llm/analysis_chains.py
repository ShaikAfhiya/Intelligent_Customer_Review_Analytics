from llm.config import llm

from llm.schemas import (
    SentimentResult,
    SeverityResult,
    SpamResult,
    TopicResult
)

from llm.prompts import (
    sentiment_prompt,
    severity_prompt,
    spam_prompt,
    topic_prompt
)


# Sentiment chain

sentiment_chain = (
    sentiment_prompt
    | llm.with_structured_output(SentimentResult)
)


# Severity chain

severity_chain = (
    severity_prompt
    | llm.with_structured_output(SeverityResult)
)


# Spam detection chain

spam_chain = (
    spam_prompt
    | llm.with_structured_output(SpamResult)
)


# Topic extraction chain

topic_chain = (
    topic_prompt
    | llm.with_structured_output(TopicResult)
)