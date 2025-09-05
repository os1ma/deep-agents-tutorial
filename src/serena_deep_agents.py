import asyncio
import os
from typing import Any, Literal

from deepagents import async_create_deep_agent
from dotenv import load_dotenv
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph.state import CompiledStateGraph
from tavily import TavilyClient

load_dotenv()

tavily_client = TavilyClient(api_key=os.environ["TAVILY_API_KEY"])


# Search tool to use to do research
def internet_search(
    query: str,
    max_results: int = 5,
    topic: Literal["general", "news", "finance"] = "general",
    include_raw_content: bool = False,
) -> Any:
    """Run a web search"""
    return tavily_client.search(
        query,
        max_results=max_results,
        include_raw_content=include_raw_content,
        topic=topic,
    )


# Prompt prefix to steer the agent to be an expert researcher
research_instructions = """You are an expert researcher. Your job is to conduct thorough research, and then write a polished report.

You have access to a few tools.

## `internet_search`

Use this to run an internet search for a given query. You can specify the number of results, the topic, and whether raw content should be included.
"""


# Create the agent
async def create_agent() -> CompiledStateGraph:
    client = MultiServerMCPClient(
        {
            "serena": {
                "command": "uvx",
                "args": [
                    "--from",
                    "git+https://github.com/oraios/serena",
                    "serena",
                    "start-mcp-server",
                    "--project",
                    "/workspaces/workspace",
                ],
                "transport": "stdio",
            },
        },
    )
    mcp_tools = await client.get_tools()

    builtin_tools = ["write_todos"]

    agent = async_create_deep_agent(
        [internet_search, *mcp_tools],
        research_instructions,
        builtin_tools=builtin_tools,
        interrupt_config={
            "create_text_file": True,
        },
    )
    checkpointer = InMemorySaver()
    agent.checkpointer = checkpointer

    return agent


# Invoke the agent
async def main() -> None:
    agent = await create_agent()

    config = {"configurable": {"thread_id": "1"}}

    while True:
        query = input("Enter a query: ")
        if query == "exit":
            break
        async for chunk in agent.astream(
            {"messages": [{"role": "user", "content": query}]},
            config=config,
            stream_mode="values",
        ):
            if "messages" in chunk:
                chunk["messages"][-1].pretty_print()


asyncio.run(main())
