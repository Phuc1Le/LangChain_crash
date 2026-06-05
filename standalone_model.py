import requests
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_groq import ChatGroq
from langchain.messages import HumanMessage, AIMessage, SystemMessage
import os
load_dotenv()
llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    api_key=os.environ["GROQ_API_KEY"],
    temperature=0.7,
)

conversation = [
    SystemMessage(content="You are a realistic love assistant that gives insightful advice."),
    HumanMessage(content="Hello, how do I ask Grace out?"),
    AIMessage(content="You could say something like, 'Hey Grace, I've really enjoyed getting to know you and I was wondering if you'd like to go out for coffee sometime?'"),
    HumanMessage(content="What is a goto pickup line?"),
]

# response = llm.invoke(conversation)
# print(response.content)

for chunk in llm.stream("How do I ask Grace out?"):
    print(chunk.content, end='', flush=True)