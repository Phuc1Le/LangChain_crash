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



@tool('get_user_weather', description="Get the current weather for the user's location based on their user ID.", return_direct=False)
def get_user_weather(runtime: ToolRuntime[Context]):
    user_id = runtime.context.user_id
    print(f"GET_USER_WEATHER - user_id: {user_id}")

    match user_id:
        case "Phuc":
            location = "Hanoi"
        case 'Alice':
            location = "New York"
        case _:
            location = "Unknown"

    print(f"GET_WEATHER({location})")

    try:
        response = requests.get(
            f"https://wttr.in/{location}?format=j1",
            timeout=10
        )

        response.raise_for_status()

        current = response.json()['current_condition'][0]
        print(current['temp_C'])
        return {
            "location": location,
            "temperature_celsius": current['temp_C'],
            "temperature_fahrenheit": current['temp_F'],
            "humidity": current['humidity'],
            "description": current['weatherDesc'][0]['value']
        }

    except Exception as e:
        return {
            "error": str(e),
            "location": location
        }

checkpointer = InMemorySaver()

llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    api_key=os.environ["GROQ_API_KEY"],
    temperature=0.0,
)

agent = create_agent(
    model = llm,
    tools = [get_user_weather],
    system_prompt = "You are a helpful weather assistant. Use the 'get_user_weather' tool to get current weather.",
    context_schema = Context,
    checkpointer = checkpointer
)

def format_response(agent_response):
    """Extract weather data and construct ResponseFormat"""
    import json

    messages = agent_response.get("messages", [])
    weather_data = None
    summary = "The weather information has been retrieved."

    # Find tool response and AI response
    for msg in messages:
        msg_type = type(msg).__name__
        content = getattr(msg, 'content', None)

        # Extract weather data from ToolMessage (JSON string)
        if msg_type == 'ToolMessage' and isinstance(content, str):
            try:
                weather_data = json.loads(content)
                print(f"Found weather data: {weather_data}")
            except:
                pass

        # Extract summary from the final AI response (last AIMessage)
        if msg_type == 'AIMessage' and isinstance(content, str) and len(content) > 10:
            # Use the most recent AI message as summary
            summary = content

    if weather_data:
        return ResponseFormat(
            summary=summary,
            temperature_celsius=float(weather_data.get('temperature_celsius', 0)),
            temperature_fahrenheit=float(weather_data.get('temperature_fahrenheit', 0)),
            humidity=float(weather_data.get('humidity', 0))
        )

    return None

config = {"configurable": {"thread_id": "conversation_1"}}
context = Context(user_id="Phuc")

print("=== First Question ===")
response1 = agent.invoke({
    "messages": [
        {'role': 'user', 'content': 'What is the weather like today?'}
    ]},
    config = config,
    context = context
)
result1 = format_response(response1)
print(result1)

print("\n=== Second Question (with continuity) ===")
response2 = agent.invoke({
    "messages": [
        {'role': 'user', 'content': 'And is it usual?'}
    ]},
    config = config,
    context = context
)
result2 = format_response(response2)
print(result2)