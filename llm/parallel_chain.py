from langchain_core.runnables import (
    RunnableParallel,
    RunnablePassthrough
)

from llm.analysis_chains import (
    sentiment_chain,
    severity_chain,
    spam_chain,
    topic_chain
)


parallel_chain = RunnableParallel(

    review=RunnablePassthrough(),

    sentiment=sentiment_chain,

    severity=severity_chain,

    spam=spam_chain,

    topics=topic_chain
)