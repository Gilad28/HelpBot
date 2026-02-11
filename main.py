import os
import numpy as np
from openai import OpenAI
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain.agents import tool
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.memory import ConversationBufferMemory
from langchain_core.messages import AIMessage, HumanMessage
from langchain.agents import AgentExecutor
from langchain.agents.output_parsers.openai_tools import OpenAIToolsAgentOutputParser
from langchain.agents.format_scratchpad.openai_tools import format_to_openai_tool_messages
from sklearn.metrics.pairwise import cosine_similarity
from langchain_community.utilities import WikipediaAPIWrapper
from langchain_community.tools import WikipediaQueryRun
from pydantic import BaseModel, Field
from pinecone import Pinecone, ServerlessSpec
import streamlit as st

# Set OpenAI and Pinecone API keys from environment variables
os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY", "your-openai-api-key-here")
os.environ["PINECONE_API_KEY"] = os.getenv("PINECONE_API_KEY", "your-pinecone-api-key-here")

# Initialize OpenAI client
client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

# Function to read the contents of a file
def read_file(file_path):
    with open(file_path, 'r') as file:
        return file.read()

# Paths to the text files
file_paths = ['/Users/giladheitner/Documents/Visual Studio Python Projects/FinalHelpBot/Document.txt',
              '/Users/giladheitner/Documents/Visual Studio Python Projects/FinalHelpBot/Document1.txt'
              ]

# Read the contents of the text files
texts = [read_file(path) for path in file_paths]

# Global variable to track if a guide was found
guide_found = False

# Function to create an embedding
def create_embedding(prompt):
    response = client.embeddings.create(model="text-embedding-ada-002", input=prompt)
    embedding = response.data[0].embedding
    return embedding

global file_content

# Create embeddings for the text files
embeddings = [create_embedding(text) for text in texts]

# Function to find the closest text file content based on user's question embedding
@tool("find_closest_vector")
def find_closest_vector(user_question: str) -> str:
    """Finds a document to help with the user's question by comparing similarity scores"""
    global guide_found
    
    user_vector = create_embedding(user_question)
    similarities = [cosine_similarity([user_vector], [vector])[0][0] for vector in embeddings]
    closest_index = similarities.index(max(similarities))
    similarity_score = similarities[closest_index]
    threshold = 0.75

    if similarity_score < threshold:
        return "No file was found"
    else:
        guide_found = True
        file_content = texts[closest_index]
        st.chat_message("assistant").markdown("A guide has been found.")
        st.session_state['messages'].append({'role': "assistant", "content": "A guide has been found."})
        st.session_state['file_content'] = file_content
        return "File found"

# Define a custom Wikipedia tool with a word limit
class CustomWikipediaQueryRun(WikipediaQueryRun):
    word_limit: int = Field(default=100)

    def run(self, query):
        result = super().run(query)
        words = result.split()
        if len(words) > self.word_limit:
            result = ' '.join(words[:self.word_limit]) + '...'
        return result

wikipedia = CustomWikipediaQueryRun(api_wrapper=WikipediaAPIWrapper())

@tool("wikipedia_search")
def wikipedia_search(query: str) -> str:
    """Search Wikipedia for the given query."""
    return wikipedia.run(query)

# Initialize Pinecone with API key
pc = Pinecone(api_key=os.environ.get("PINECONE_API_KEY"))

# Check if the index exists, and create it if not
index_name = "document-transcriptions"
if index_name not in pc.list_indexes().names():
    pc.create_index(
        name=index_name,
        dimension=1536,
        metric='cosine',
        spec=ServerlessSpec(cloud='aws', region='us-east-1')
    )

# Connect to the Pinecone index
index = pc.Index(index_name)

# Initialize OpenAI embeddings
openai_embeddings = OpenAIEmbeddings(api_key=os.environ["OPENAI_API_KEY"])

# Function to create an embedding using OpenAIEmbeddings
def create_embedding(prompt):
    response = openai_embeddings.embed_query(prompt)
    return response

# Function to find the closest document based on user's question embedding
@tool("pinecone_search")
def pinecone_search(user_question: str) -> str:
    """Searches the Pinecone index for the closest document to the user's question."""
    user_vector = create_embedding(user_question)
    user_vector = [float(x) for x in user_vector if isinstance(x, (int, float)) and not (np.isnan(x) or np.isinf(x))]

    try:
        query_response = index.query(
            namespace='',
            top_k=1,
            include_values=True,
            include_metadata=True,
            vector=user_vector
        )
        if query_response["matches"]:
            closest_match = query_response["matches"][0]
            entry_id = closest_match["id"]
            document = index.fetch(ids=[entry_id])
            document_metadata = document['vectors'][entry_id]['metadata']
            document_text = document_metadata.get('text', 'No text found')
            return document_text
        else:
            return "No matching document found."
    except Exception as e:
        return f"An error occurred: {str(e)}"


# Define a tool to return user information
@tool
def get_user_information() -> str:
    """Returns the users information"""
    file_path = '/Users/giladheitner/Documents/Visual Studio Python Projects/FinalHelpBot/UserInfo.txt'
    
    with open(file_path, 'r') as file:
        content = file.read()
        
    return content

# Define the memory
memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)

# Combine the custom tools
tools = [find_closest_vector, wikipedia_search, pinecone_search]

# Create prompt template
prompt_template = ChatPromptTemplate.from_messages([
    ("system", "You are a polite agent. If a user asks a question and it is a question that requires a step by step guide use the find_closest_vector tool, if the question needed a guide and the find_closest_vector tool did not return anyting usex a dfiferent tool"
               "2. If the user's question might be found on wikipedia, use 'wikipedia_search'. "
               "1. If the user's question is about research reports, fintech adoption, fraud rates, business travel, top influencers, documentation example, wellness apps, streamer earnings, and AI tools, use 'pinecone_search'. "
               "3. If you do not find a guide using 'find_closest_vector', proceed with the other tools accordingly."),
    ("user", "{input}"),
    MessagesPlaceholder(variable_name="agent_scratchpad"),
])

# Initialize LLM
llm = ChatOpenAI(model="gpt-4o", temperature=0)

# Bind tools to the LLM
llm_with_tools = llm.bind_tools(tools)

def bot_done(response):
    prompt = f"Is the following response indicating that the bot is done with its task? Please respond with 'yes' or 'no', no additional comments.\n\nResponse: {response}"
    try:
        gpt_response = client.chat.completions.create(
            model="gpt-4o",
            messages=[{"role": "user", "content": prompt}]
        )
        answer = gpt_response.choices[0].message.content.strip()
        return answer.lower() == "yes"
    except Exception as e:
        print(f"Error querying OpenAI: {e}")
        return False


# Create the agent
agent = (
    {
        "input": lambda x: x["input"],
        "agent_scratchpad": lambda x: format_to_openai_tool_messages(x["intermediate_steps"]),
        "chat_history": lambda x: x.get("chat_history", []),
    }
    | prompt_template
    | llm_with_tools
    | OpenAIToolsAgentOutputParser()
)

# Create the agent executor with memory
agent_executor = AgentExecutor(agent=agent, tools=tools, memory=memory, verbose=True)



# Example usage
def run_example(agent_input):
    # First input
    
    result = agent_executor.invoke({"input": agent_input})
    memory.save_context({"input": agent_input}, {"output": result['output']})
    return result

def guide():
    # Create the prompt template
    file_content = st.session_state.get('file_content', '')
    guide_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            f"""You are a very powerful assistant. Do not add additional comments. You are a help bot and this document teaches you how to help the user efficiently: {file_content}

            guide the user one step at a time and wait for their response, do not write the steps out but ask the user for their information in a chat like manner verify all user information using the get_user_information tool if the users answer is not correct do not move to the next step and wait till they provide a correct 
            
            When you are finished make sure you say that the process is done clearly
            """,
        ),
        MessagesPlaceholder(variable_name="chat_history"),
        ("user", "{input}"),
        MessagesPlaceholder(variable_name="agent_scratchpad"),
    ]
    )

    # Bind tools to LLM
    guide_tools = [get_user_information]
    guide_llm_with_tools = llm.bind_tools(guide_tools)

    # Create the agent
    guide_agent = (
    {
        "input": lambda x: x["input"],
        "agent_scratchpad": lambda x: format_to_openai_tool_messages(x["intermediate_steps"]),
        "chat_history": lambda x: x.get("chat_history", []),
    }
    | guide_prompt
    | guide_llm_with_tools
    | OpenAIToolsAgentOutputParser()
    )


    # Create the agent executor
    guide_executor = AgentExecutor(agent=guide_agent, tools=guide_tools, memory=memory, verbose=True)
    result = guide_executor.invoke({"input": "the user asked for help with the document read off the first step so they can get started"})
    st.chat_message('assistant').markdown(result['output'])
    st.session_state['messages'].append({'role': 'assistant', 'content': result['output']})
    memory.save_context({"input": "the user asked for help with the document read off the first step so they can get started"}, {"output": result['output']})

    st.session_state['guide_mode'] = True
    st.session_state['guide_executor'] = guide_executor

            


# Initialize Streamlit session state
if 'messages' not in st.session_state:
    st.session_state['messages'] = []

# Display previous chat messages
for message in st.session_state['messages']:
    st.chat_message(message['role']).markdown(message["content"])

agent_input = st.chat_input("Write Question Here", key="main_input")

if agent_input:
    st.chat_message("user").markdown(agent_input)
    st.session_state['messages'].append({'role': "user", "content": agent_input})

    if 'guide_mode' in st.session_state and st.session_state['guide_mode']:
        guide_executor = st.session_state['guide_executor']
        result = guide_executor.invoke({"input": agent_input})
        st.chat_message('assistant').markdown(result['output'])
        st.session_state['messages'].append({'role': 'assistant', 'content': result['output']})
        memory.save_context({"input": agent_input}, {"output": result['output']})

        # Check if the bot is done
        if bot_done(result['output']):
            st.session_state['guide_mode'] = False
            result = guide_executor.invoke({"input": "return the information the user gave you with no additional comments"})
            # Save the result to a text document
            with open('/Users/giladheitner/Documents/Visual Studio Python Projects/FinalHelpBot/result.txt', 'w') as file:
                file.write(result['output'])
    
    else:
        result = run_example(agent_input)

        if guide_found:
            guide()
        else:
            st.chat_message('assistant').markdown(result['output'])
            st.session_state['messages'].append({'role': 'assistant', 'content': result['output']})


