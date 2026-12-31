import os
from datetime import datetime
from dotenv import load_dotenv

import openpyxl
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

from crewai import LLM, Agent, Task, Crew, Process
from crewai.tools import tool
from crewai_tools import SerperDevTool

# 1. Load environment variables FIRST before initializing LLM/tools
load_dotenv()

llm = LLM(model="openai/gpt-4o-mini")
web_search_tool = SerperDevTool()

# 2. Build the RAG retriever from faq.txt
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
print("Vector store created successfully!")

# 3. Custom Tools
@tool("Customer Support FAQ Search")
def search_faq(query: str) -> str:
    """Search the company FAQ knowledge base for answers about return policies,
    shipping times and costs, order cancellations, and support hours."""
    docs = retriever.invoke(query)
    if not docs:
        return "No relevant information found in the FAQ."
    return "\n\n".join(doc.page_content for doc in docs)

@tool("Update Excel Log")
def update_excel_sheet(
    customer_name: str,
    question: str,
    source: str,
    status: str,
    answer: str
) -> str:
    """Append the customer query, source, response status, and final answer
    to customer_support_log.xlsx."""
    file_path = "customer_support_log.xlsx"
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    if os.path.exists(file_path):
        wb = openpyxl.load_workbook(file_path)
        ws = wb.active
    else:
        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = "Support Log"
        ws.append(["Timestamp", "Customer Name", "Question", "Source", "Status", "Final Answer"])

    ws.append([timestamp, customer_name, question, source, status, answer])
    wb.save(file_path)
    return f"Successfully updated {file_path} for {customer_name} (Status: {status})."

# 4. Define the 3 Agents
rag_agent = Agent(
    role="FAQ RAG Specialist",
    goal="Accurately answer customer questions using only the company FAQ knowledge base.",
    backstory=(
        "You are a polite customer support specialist. You always check the FAQ "
        "knowledge base first and never invent policies that aren't in the documents."
    ),
    tools=[search_faq],
    llm=llm,
    # verbose=True,
)

web_search_agent = Agent(
    role="Web Research Specialist",
    goal="Search the web using SerperDevTool to answer customer questions not found in the FAQ.",
    backstory=(
        "You are an expert researcher who finds accurate, up-to-date information "
        "from the web whenever internal company documents don't have the answer."
    ),
    tools=[web_search_tool],
    llm=llm,
    # verbose=True,
)

sheet_agent = Agent(
    role="Spreadsheet Operations Specialist",
    goal="Record every customer query, source, response status, and final answer in the Excel sheet.",
    backstory=(
        "You are a meticulous data clerk. After an answer is prepared, you always "
        "log the details accurately into the Excel sheet using your tool."
    ),
    tools=[update_excel_sheet],
    llm=llm,
    # verbose=True,
)

# 5. Define the 3 Sequential Tasks
rag_task = Task(
    description=(
        "Use the Customer Support FAQ Search tool to answer this customer question:\n"
        "'{customer_query}'\n\n"
        "If the answer is clearly found in the FAQ, return it accurately. "
        "If not, state exactly: 'NOT_FOUND_IN_FAQ'."
    ),
    expected_output="The accurate FAQ answer, or 'NOT_FOUND_IN_FAQ'.",
    agent=rag_agent,
)

web_search_task = Task(
    description=(
        "Review the previous FAQ search result for the question: '{customer_query}'.\n\n"
        "- If the FAQ task returned a valid answer, keep it as-is, mark source as 'FAQ', "
        "and status as 'Answered (FAQ)'. Do NOT search the web.\n"
        "- If the FAQ task returned 'NOT_FOUND_IN_FAQ', use your SerperDevTool to search "
        "the web for an accurate answer. Mark source as 'Web Search' and status as "
        "'Answered (Web)' (or 'Unresolved' if no reliable answer is found)."
    ),
    expected_output=(
        "A concise summary containing:\n"
        "- Source: FAQ or Web Search\n"
        "- Status: Answered (FAQ) / Answered (Web) / Unresolved\n"
        "- Final Answer: <the polite final response to the customer>"
    ),
    agent=web_search_agent,
    context=[rag_task],
)

sheet_task = Task(
    description=(
        "Using the result from the previous task, call the Update Excel Log tool to record:\n"
        "- customer_name: '{customer_name}'\n"
        "- question: '{customer_query}'\n"
        "- source: the source from the previous task ('FAQ' or 'Web Search')\n"
        "- status: the status from the previous task\n"
        "- answer: the final answer text\n\n"
        "After updating the Excel sheet, return the final polite answer for the customer."
    ),
    expected_output="Confirmation that the Excel log was updated, followed by the final answer to the customer.",
    agent=sheet_agent,
    context=[web_search_task],
)

# 6. Assemble and Run the Crew
support_crew = Crew(
    agents=[rag_agent, web_search_agent, sheet_agent],
    tasks=[rag_task, web_search_task, sheet_task],
    process=Process.sequential,
    # verbose=True,
)

if __name__ == "__main__":
    while True:
        customer_name = input("\nEnter your name (or type 'exit' to quit): ")
        if customer_name.strip().lower() == "exit":
            print("Goodbye!")
            break

        customer_query = input("Ask a customer support question: ")
        if customer_query.strip().lower() == "exit":
            print("Goodbye!")
            break

        result = support_crew.kickoff(
            inputs={
                "customer_name": customer_name,
                "customer_query": customer_query,
            }
        )
        print("\n--- Final Output ---")
        print(result)
