from dotenv import load_dotenv
from crewai import Agent, Task, Crew

# Load OPENAI_API_KEY from your .env file
load_dotenv()

# Ask the user for a city
city = input("Enter the city you want to visit: ").strip()

# Create the Travel Planner Agent
travel_planner = Agent(
    role="Local Travel Planner",
    goal=f"Recommend the top 3 must-visit places in {city} with a short reason why each is worth visiting.",
    backstory=(
        "You are an experienced travel guide who knows the best cultural, historical, "
        "and scenic spots around the world. You give clear, practical, and engaging "
        "recommendations tailored to first-time visitors."
    ),
    verbose=True
)

# Create the Task and assign it to the agent
travel_task = Task(
    description=(
        f"Research and suggest 3 must-visit places in {city}. "
        "For each place, include the name and a brief 1–2 sentence explanation "
        "of why a visitor should go there."
    ),
    expected_output=(
        "A numbered list of exactly 3 places in the city, each with its name "
        "and a short, engaging description."
    ),
    agent=travel_planner
)
# Assemble the Agent and Task into a Crew
crew = Crew(
    agents=[travel_planner],
    tasks=[travel_task],
)

# Run the Crew
result = crew.kickoff()

# Print the final output
print(f"\nTop 3 Places to Visit in {city}:\n")
print(result)
