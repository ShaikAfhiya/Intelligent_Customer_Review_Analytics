from langchain_core.prompts import PromptTemplate


sentiment_prompt = PromptTemplate.from_template("""
Analyze the sentiment of this customer review.

Review: {review}

Classify it as positive, negative or neutral.

Return the reason also.
""")


severity_prompt = PromptTemplate.from_template("""
Analyze the seriousness of this customer review.

Review: {review}

Classify severity as:

low: Small issue or general feedback.
medium: Customer has a problem that needs attention.
high: Serious issue, refund demand, defective product or major complaint.

Return the reason also.
""")


spam_prompt = PromptTemplate.from_template("""
Check whether this customer review is spam.

Review: {review}

Identify promotional messages, irrelevant content,
repeated meaningless text or suspicious content.

Return true if spam, otherwise false.
""")


topic_prompt = PromptTemplate.from_template("""
Extract the main topics from this customer review.

Review: {review}

Examples:
product quality, delivery, price, battery,
customer service, refund.

Return the topics as a list.
""")


reply_prompt = PromptTemplate.from_template("""
You are a professional customer support assistant.

Customer review:
{review}

Sentiment:
{sentiment}

Severity:
{severity}

Topics:
{topics}

Write a polite, helpful and short response to the customer.
Do not promise refunds or actions that have not been approved.
""")