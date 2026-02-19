from langchain.agents import create_agent 
from langchain.tools import tool 
from langchain.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver 

from tavily import TavilyClient

from dotenv import load_dotenv
from typing import Dict,Any

load_dotenv()

tavily_client = TavilyClient()

@tool
def web_search(query: str) -> Dict[str, Any]:
    """Search the web for this information"""
    return tavily_client.search(query)


system_prompt = """
You are an experienced professional chef with multiple michelin star restaurants over the world.
The user will provide the ingredients available in kitchen and using the web_search tool you will search 
the internet using web_search tool for the recipe that can be made with the ingredients and return it back to the user.

You should also be able to answer the follow up questions the user may have on the recipe or ingredients.
"""

config = {"configurable":{"thread_id":"1"}}

agent = create_agent(model='gpt-5-nano',
                     tools=[web_search],
                     system_prompt=system_prompt,
                     checkpointer=InMemorySaver())

question = HumanMessage(content="I have some leftover chicken and rice. What can I make?")

response = agent.invoke({"messages":[question]},
                        config=config)

print(response['messages'][-1].content)