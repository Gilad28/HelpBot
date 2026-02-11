import os
from langchain_openai import ChatOpenAI
from langchain.agents import tool
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.memory import ConversationBufferMemory
from langchain_core.messages import AIMessage, HumanMessage
from langchain.agents import AgentExecutor
from langchain.agents.output_parsers.openai_tools import OpenAIToolsAgentOutputParser
from langchain.agents.format_scratchpad.openai_tools import format_to_openai_tool_messages

# Set OpenAI API key from environment variable
os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY", "your-openai-api-key-here")

# Load the LLM
llm = ChatOpenAI(model="gpt-4o", temperature=0)

# Define a tool to return user information
@tool
def get_user_information() -> dict:
    """Returns the predefined user information."""
    return {
        "Phone Code": "8392",
        "Old Password": "password",
        "Mother's Maiden Name": "Ireni"
    }

# Define the memory
memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)

policy = "1. User has received a code on their phone have them return it to you and verify using the get_user_information tool, 2. ask for the user's mother's maiden name and verify using the get_user_information tool"

# Create the prompt template
prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            f"You are a very powerful assistant. Do not add additional comments. You will walk the user through this document: {policy}",
        ),
        MessagesPlaceholder(variable_name="chat_history"),
        ("user", "{input}"),
        MessagesPlaceholder(variable_name="agent_scratchpad"),
    ]
)

# Bind tools to LLM
tools = [get_user_information]
llm_with_tools = llm.bind_tools(tools)

# Create the agent
agent = (
    {
        "input": lambda x: x["input"],
        "agent_scratchpad": lambda x: format_to_openai_tool_messages(x["intermediate_steps"]),
        "chat_history": lambda x: x.get("chat_history", []),
    }
    | prompt
    | llm_with_tools
    | OpenAIToolsAgentOutputParser()
)

# Create the agent executor
agent_executor = AgentExecutor(agent=agent, tools=tools, memory=memory, verbose=True)

# Example usage
def run_example():
    # First input
    input1 = "8562"
    result1 = agent_executor.invoke({"input": input1})
    print("First agent result:", result1['output'])
    memory.save_context({"input": input1}, {"output": result1['output']})

    # Second input
    input2 = "Ireni"
    result2 = agent_executor.invoke({"input": input2})
    print("Second agent result:", result2['output'])
    memory.save_context({"input": input2}, {"output": result2['output']})

# Run the example
run_example()


