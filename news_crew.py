from dotenv import load_dotenv
from crewai import Agent, Task, Crew, Process
from crewai_tools import SerperDevTool

# Load OPENAI_API_KEY and SERPER_API_KEY from .env
load_dotenv()

# Initialize the web search tool
search_tool = SerperDevTool()

# Agent 1: Researcher (CAN search the web)
researcher = Agent(
    role="Tech News Researcher",
    goal="Find today's top 3 most important technology news stories using web search.",
    backstory=(
        "You are an experienced tech journalist who monitors breaking tech news. "
        "You always verify stories via search and summarize the key facts clearly."
    ),
    tools=[search_tool],
    #verbose=True,
)

# Agent 2: Writer (CANNOT search the web)
writer = Agent(
    role="Tech Newsletter Writer",
    goal="Turn the provided research into a crisp, engaging 5-line tech newsletter.",
    backstory=(
        "You are a concise newsletter editor. You do not browse the web yourself; "
        "you rely strictly on the notes handed to you by the Researcher."
    ),
    tools=[],
    #verbose=True,
)

# Task 1: Research today's top 3 tech news stories
research_task = Task(
    description=(
        "Search the web using SerperDevTool and find today's top 3 most important "
        "technology news stories. For each story, include the headline, a 1-2 sentence "
        "summary of what happened, and the source name."
    ),
    expected_output=(
        "A numbered list of today's top 3 tech news stories, each with a headline, "
        "brief summary, and source."
    ),
    agent=researcher,
)

# Task 2: Turn the Researcher's output into the exact 5-line newsletter format
write_task = Task(
    description=(
        "Using ONLY the 3 tech news stories provided in your context, write a newsletter "
        "in this exact format (header, 5 numbered lines):\n\n"
        "Tech in 5 lines\n"
        "1. <first line summarizing story 1>\n"
        "2. <second line with key detail on story 1 or story 2>\n"
        "3. <third line summarizing story 2>\n"
        "4. <fourth line summarizing story 3>\n"
        "5. <fifth line with a key detail or takeaway from the 3 stories>\n"
        "No blank lines, no markdown formatting, and no extra text. Do not invent or search for new stories."
    ),
    expected_output=(
        "Exactly this format (header + 5 numbered lines):\n"
        "Tech in 5 lines\n"
        "1. <line 1>\n"
        "2. <line 2>\n"
        "3. <line 3>\n"
        "4. <line 4>\n"
        "5. <line 5>\n"
),
    agent=writer,
    context=[research_task],
)

def on_task_complete(output):
    if output.agent == researcher.role or "Search the web" in output.description:
        print("[Researcher] searching the web... 3 stories found")
    elif output.agent == writer.role or "exact format" in output.description:
        print("[Writer] drafting the newsletter...")

# Assemble the Crew to run sequentially
news_crew = Crew(
    agents=[researcher, writer],
    tasks=[research_task, write_task],
    process=Process.sequential,
    task_callback=on_task_complete,  
)

# Run the crew and print the final 5-line newsletter
if __name__ == "__main__":
    result = news_crew.kickoff()
    print(result)


