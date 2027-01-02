import os
from datetime import datetime
import streamlit as st
from dotenv import load_dotenv

from crewai import Agent, Task, Crew, Process, LLM
from crewai.tools import tool
from crewai_tools import SerperDevTool
from langchain_community.document_loaders import PyPDFLoader
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS

# 1. Load environment variables from .env
load_dotenv()

TARGET_SITE = "amazon.in"

# 2. Streamlit Page Setup
st.set_page_config(page_title="Customer Support CrewAI", page_icon="🤖", layout="centered")
st.title("🤖 Multi-Agent Customer Support System")
st.caption("Sequential CrewAI: PDF RAG Assistant → Web Search Assistant → Entry & Logging Agent")

# 3. Cache the FAISS retriever so it only builds once
@st.cache_resource
def load_retriever(pdf_path: str = "faq.pdf"):
    loader = PyPDFLoader(pdf_path)
    documents = loader.load()

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_documents(documents)

    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    vector_store = FAISS.from_documents(chunks, embeddings)
    return vector_store.as_retriever(search_kwargs={"k": 3})

retriever = load_retriever("faq.pdf")

# 4. Configure the LLM & Tools
llm = LLM(
    model="openai/gpt-4o-mini",
    temperature=0.3
)

search_tool = SerperDevTool()

@tool("Search PDF Knowledge Base")
def search_faq(query: str) -> str:
    """Searches the internal PDF knowledge base using LangChain FAISS RAG and returns relevant excerpts with page numbers."""
    docs = retriever.invoke(query)
    if not docs:
        return "NOT_FOUND_IN_PDF"
    results = []
    for doc in docs:
        page = doc.metadata.get("page", 0) + 1
        results.append(f"[Page {page}] {doc.page_content}")
    return "\n\n".join(results)

@tool("Append to Support Log")
def append_to_log(content: str) -> str:
    """Appends the customer query and both answers to support_log.txt with a timestamp."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open("support_log.txt", "a", encoding="utf-8") as f:
        f.write(f"\n{'='*50}\nTimestamp: {timestamp}\n{content}\n")
    return "Successfully appended to support_log.txt"

# 5. Define the 3 Agents
assistant_agent = Agent(
    role="Customer Support RAG Assistant",
    goal="Answer the user's query accurately using only the internal PDF knowledge base via the 'Search PDF Knowledge Base' tool.",
    backstory=(
        "You are a helpful customer support specialist. "
        "You always search the internal PDF FAQ knowledge base first and base your answer "
        "strictly on the retrieved excerpts, citing page numbers when available."
    ),
    tools=[search_faq],
    llm=llm,
    allow_delegation=False,
    verbose=True
)

web_search_agent = Agent(
    role="Web Search Assistant",
    goal=f"Search only {TARGET_SITE} for the user's query and generate an up-to-date answer from those results.",
    backstory=(
        f"You are an expert e-commerce researcher in customer support. "
        f"You always restrict your web searches to {TARGET_SITE} using 'site:{TARGET_SITE}' "
        "and summarize only verified information from that site."
    ),
    tools=[search_tool],
    llm=llm,
    allow_delegation=False,
    verbose=True
)

entry_agent = Agent(
    role="Entry & Logging Agent",
    goal=(
        "Append the user's query, the PDF RAG Assistant's answer, and the Web Search Assistant's answer "
        "into support_log.txt, then return both answers cleanly to the user."
    ),
    backstory=(
        "You are a meticulous documentation specialist. "
        "You record every customer query and both answers into support_log.txt using the 'Append to Support Log' tool "
        "and present both answers clearly for the user interface."
    ),
    tools=[append_to_log],
    llm=llm,
    allow_delegation=False,
    verbose=True
)

# 6. Define the 3 Sequential Tasks
assistant_task = Task(
    description=(
        "Use the 'Search PDF Knowledge Base' tool to look up the following customer query: "
        "'{user_query}'. Answer strictly based on the retrieved PDF content and include the "
        "page number(s) from the tool output (e.g., [Page 1]). "
        "If no relevant information is found, return 'NOT_FOUND_IN_PDF'."
    ),
    expected_output=(
        "A clear, concise answer grounded in the retrieved PDF content with page citation(s), "
        "or 'NOT_FOUND_IN_PDF' if no match is found."
    ),
    agent=assistant_agent
)

web_search_task = Task(
    description=(
        f"Use the web search tool to search ONLY on the website '{TARGET_SITE}' "
        f"for the customer query: '{{user_query}}'. "
        f"Always include 'site:{TARGET_SITE}' in your search query "
        f"(for example: 'site:{TARGET_SITE} {{user_query}}'). "
        f"Ignore any previous assistant answers in context and summarize ONLY what you find in the web search results from {TARGET_SITE}."
    ),
    expected_output=(
        f"An accurate, up-to-date answer to the customer's query sourced strictly from {TARGET_SITE} search results, "
        "including relevant links if available."
    ),
    agent=web_search_agent,
    context=[]
)

entry_task = Task(
    description=(
        "You have received the original customer query: '{user_query}', "
        "along with the PDF RAG answer and the Web Search answer in your context.\n\n"
        "1. Call the 'Append to Support Log' tool EXACTLY ONCE to save the following structure:\n"
        "   Query: {user_query}\n"
        "   Answer 1 (PDF RAG): <Customer Support RAG Assistant's answer>\n"
        "   Answer 2 (Web Search): <Web Search Assistant's answer>\n\n"
        "2. Do NOT call the tool a second time. Return BOTH answers clearly labeled in your final response."
    ),
    expected_output=(
        "A clean response containing both Answer 1 (PDF RAG) and Answer 2 (Web Search), "
        "after appending the entry to support_log.txt exactly once."
    ),
    agent=entry_agent,
    context=[assistant_task, web_search_task]
)

# 7. Assemble the Sequential Crew
support_crew = Crew(
    agents=[assistant_agent, web_search_agent, entry_agent],
    tasks=[assistant_task, web_search_task, entry_task],
    process=Process.sequential,
    memory=True,
    verbose=True,
    tracing=False
)

# 8. Streamlit UI Form
with st.form("support_form"):
    user_query = st.text_input(
        "Enter your customer support query:",
        placeholder="e.g., Do you ship internationally?"
    )
    submitted = st.form_submit_button("Submit query")

if submitted:
    if not user_query.strip():
        st.warning("Please enter a query before submitting.")
    else:
        with st.spinner("Running sequential agents (PDF RAG → Web Search → Logger)..."):
            result = support_crew.kickoff(inputs={"user_query": user_query.strip()})

        st.success("Query processed and saved to `support_log.txt`!")
        st.markdown("### Final Response")
        st.markdown(str(result))

# 9. View Saved Log
with st.expander("View Saved Support Log (`support_log.txt`)"):
    if os.path.exists("support_log.txt"):
        with open("support_log.txt", "r", encoding="utf-8") as f:
            st.text(f.read())
    else:
        st.info("No entries logged yet. Submit a query above to create `support_log.txt`.")
