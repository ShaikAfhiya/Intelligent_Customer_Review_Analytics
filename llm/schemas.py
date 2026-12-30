from pydantic import BaseModel, Field


class SentimentResult(BaseModel):

    sentiment: str = Field(
        description="positive, negative or neutral"
    )

    reason: str


class SeverityResult(BaseModel):

    severity: str = Field(
        description="low, medium or high"
    )

    reason: str


class SpamResult(BaseModel):

    is_spam: bool

    reason: str


class TopicResult(BaseModel):

    topics: list[str]