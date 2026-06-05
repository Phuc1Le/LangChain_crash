from dotenv import load_dotenv
from langchain.agents.middleware import ModelRequest, ModelResponse, dynamic_prompt
from dataclasses import dataclass
from langchain.agents import create_agent
import os
from langchain_groq import ChatGroq

load_dotenv()

@dataclass
class Context:
    user_role: str

@dynamic_prompt
def user_role_prompt(request: ModelRequest) -> str:
    user_role = request.runtime.context.user_role
    base_prompt = "You are a helpful and concise assistant"
    match user_role:
        case 'expert':
            return f'{base_prompt}. Provide detail technical response.'
        case 'beginner':
            return f'{base_prompt}. Keep your explanation simple for beginners'
        case "child":
            return f'{base_prompt}. Explain to a five year-old child.'
        case _:
            return base_prompt

llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    api_key=os.environ["GROQ_API_KEY"],
    temperature=0.7,
)

agent = create_agent(
    model = llm,
    middleware = [user_role_prompt],
    context_schema=Context
)

response = agent.invoke(
    {'messages': [{'role': 'user', 'content': 'Explain PCA'}]},
    context = Context(user_role = 'child')
)
print(response)