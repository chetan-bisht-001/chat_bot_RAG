from langchain_openai import ChatOpenAI
import os

llm = ChatOpenAI(
    model="grok-2-latest",
    api_key=os.getenv("GROK_API_KEY"),
    base_url="https://api.x.ai/v1"
)

print(llm.invoke("Say hello in one line"))

