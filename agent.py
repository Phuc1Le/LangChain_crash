from dataclasses import dataclass
import requests
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool, ToolRuntime
from langgraph.checkpoint.memory import InMemorySaver
import os
from langchain_groq import ChatGroq
from pprint import pprint
load_dotenv()

@dataclass
class Context:
    user_id: str

@dataclass
class ResponseFormat:
    summary: str
    temperature_celsius: float
    temperature_fahrenheit: float
    humidity: float



@tool('get_weather', description="Get the current weather for a given location.", return_direct=False)
def get_weather(location: str):
    print(f"GET_WEATHER({location})")
    try:
        response = requests.get(
            f"https://wttr.in/{location}?format=j1",
            timeout=10
        )

        response.raise_for_status()

        return response.json()

    except Exception as e:
        return {
            "error": str(e),
            "location": location
        }



@tool('locate_user', description="Locate the user based on context", return_direct=False)
def locate_user(runtime: ToolRuntime[Context]):
    print("LOCATE USER CALLED")
    match runtime.context.user_id:
        case 'Phuc':
            return 'Hanoi'
        case 'Alice':
            return 'New York'
        case _:
            return 'Unknown'

checkpointer = InMemorySaver()

llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    api_key=os.environ["GROQ_API_KEY"],
    temperature=0.7,
)

agent = create_agent(
    model = llm,
    tools = [get_weather, locate_user],
    system_prompt = "You are a humorous weather assistant that gives jokes about the weather.",
    context_schema = Context,
    response_format = ResponseFormat,
    checkpointer = checkpointer
)

config = {
    "configurable":{
        "thread_id": "1"
    }
}
response = agent.invoke({
    "messages": [
        {'role': 'user', 'content': 'What is the weather like today?'}
    ]},
    config = config,
    context = Context(user_id='Phuc')
)
print(response["structured_response"])
#Test for continuity
response = agent.invoke({
    "messages": [
        {'role': 'user', 'content': 'And is it usual?'}
    ]},
    config = config,
    context = Context(user_id='Phuc')
)
print(response["structured_response"])