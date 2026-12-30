from llm.config import llm
from llm.prompts import reply_prompt


reply_chain = reply_prompt | llm