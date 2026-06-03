from dataclasses import dataclass
import requests
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool, ToolRuntime
from langgraph.checkpoint.memory import InMemorySaver
import os
from langchain_groq import ChatGroq

load_dotenv()

@tool('get_weather', description="Get the current weather for a given location.", return_direct=False)
def get_weather(location: str):
    response = requests.get(f'https://wttr.in/{location}?format=j1')
    return response.json()

llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    api_key=os.environ["GROQ_API_KEY"],
)


agent = create_agent(
    model = llm,
    tools = [get_weather],
    system_prompt = "You are a humorous weather assistant that gives jokes about the weather."
)

response = agent.invoke({
    "messages": [
        {'role': 'user', 'content': 'What is the weather like today in Hanoi?'}
    ]
})
print(response['messages'][-1].content)