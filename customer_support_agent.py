import os
from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from crewai import LLM, Agent, Task, Crew, Process
from crewai.tools import tool
from crewai_tools import SerperDevTool
from datetime import datetime

web_search_tool = SerperDevTool()
llm = LLM(model="openai/gpt-4o-mini")

#  Load environment variables (.env)
load_dotenv()

def build_retriever():
    loader = TextLoader("faq.txt", encoding="utf-8")
    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=300,
        chunk_overlap=50
    )
    chunks = splitter.split_documents(docs)

    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    vectorstore = FAISS.from_documents(chunks, embeddings)
    return vectorstore.as_retriever(search_kwargs={"k": 2})

retriever = build_retriever()
print("Vector store created successfully! Total ready.")

#  Create the CrewAI RAG tool
@tool("Customer Support FAQ Search")
def search_faq(query: str) -> str:
    """Search the company FAQ knowledge base for answers about return policies,
    shipping times and costs, order cancellations, and support hours."""
    docs = retriever.invoke(query)
    if not docs:
        return "No relevant information found in the FAQ."
    return "\n\n".join(doc.page_content for doc in docs)

# Tool to log customer query details to a .txt file
@tool("Log Customer Query")
def log_query(customer_name: str, question: str) -> str:
    """Append the customer's name, their question, and the current timestamp
    to query_log.txt."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    log_entry = (
        f"Time: {timestamp}\n"
        f"Customer: {customer_name}\n"
        f"Question: {question}\n"
        f"{'-' * 40}\n"
    )
    with open("query_log.txt", "a", encoding="utf-8") as f:
        f.write(log_entry)
    return f"Successfully logged query from {customer_name} at {timestamp}."

# Agent 1: Define the Query Logger Agent
logger_agent = Agent(
    role="Customer Query Logger",
    goal="Record every incoming customer query, the customer's name, and the timestamp into query_log.txt.",
    backstory=(
        "You are a meticulous records specialist. Every time a customer asks a "
        "question, you immediately log their name and exact question using the "
        "Log Customer Query tool before any research begins."
    ),
    tools=[log_query],
    llm=llm,
    #verbose=True,
)

# Agent 2: Define the RAG Customer Support Agent
rag_support_agent = Agent(
    role="Customer Support Specialist",
    goal="Accurately answer customer questions using only the company FAQ knowledge base.",
    backstory=(
        "You are a helpful and polite customer support representative. "
        "You always search the FAQ knowledge base before answering and never "
        "make up policies, fees, or timeframes that aren't in the documents."
    ),
    tools=[search_faq],
    llm=llm,
    #verbose=True,
)  

# Agent 3: Define the Web Search Agent
web_search_agent = Agent(
    role="Web Research Specialist",
    goal="Search the web to answer customer questions that are not covered by the company FAQ.",
    backstory=(
        "You are an expert researcher who finds accurate, up-to-date information "
        "from the web whenever internal company documents don't have the answer. "
        "You always verify information from search results before responding."
    ),
    tools=[web_search_tool],
    llm=llm,
    #verbose=True,
)

# Task 1: Log the customer's details and question
log_task = Task(
    description=(
        "Use the Log Customer Query tool to record the following details:\n"
        "- Customer Name: '{customer_name}'\n"
        "- Question: '{customer_query}'"
    ),
    expected_output="A brief confirmation that the query was logged with its timestamp.",
    agent=logger_agent
)

# Task 2: Check the local FAQ using the RAG tool
rag_task = Task(
    description=(
        "Use the Customer Support FAQ Search tool to answer the following "
        "customer question:\n\n"
        "'{customer_query}'\n\n"
        "If the answer is clearly found in the FAQ, return it accurately. "
        "If the FAQ does not contain the answer, state: 'NOT_FOUND_IN_FAQ'."
    ),
    expected_output=(
        "The accurate FAQ answer if found, or 'NOT_FOUND_IN_FAQ' if the "
        "information is missing from the knowledge base."
    ),
    agent=rag_support_agent
)

# Task 3: Answer using the FAQ result or fall back to web search
web_search_task = Task(
    description=(
        "Review the result from the previous FAQ search task for the customer "
        "question: '{customer_query}'.\n\n"
        "- If the previous task returned a valid FAQ answer, polish it into a "
        "helpful, polite final response without searching the web.\n"
        "- If the previous task returned 'NOT_FOUND_IN_FAQ', use your web search "
        "tool to find an accurate, up-to-date answer for the customer."
    ),
    expected_output=(
        "A clear, polite, and accurate final answer to the customer's question, "
        "noting whether it came from the company FAQ or from web research."
    ),
    agent=web_search_agent,
    context=[rag_task]
)


# Assemble the Crew
support_crew = Crew(
    agents=[logger_agent, rag_support_agent, web_search_agent],
    tasks=[log_task, rag_task, web_search_task],
    process=Process.sequential,
    #verbose=True
)

# Ask for both name and question, then kick off the Crew
if __name__ == "__main__":
    customer_name = input("Enter your name: ")
    customer_query = input("Ask a customer support question: ")
    result = support_crew.kickoff(
        inputs={
            "customer_name": customer_name,
            "customer_query": customer_query
        }
    )
    print("\n--- Final Answer ---")
    print(result)