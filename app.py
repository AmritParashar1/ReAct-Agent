import json
import requests
from dotenv import load_dotenv
from langfuse import observe
import google.generativeai as genai
import os

from langsmith import traceable

load_dotenv()

# Configure Gemini API
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

# Load Gemini Model
model = genai.GenerativeModel("gemini-2.5-flash")

@observe()
def run_command(command):
    result = os.system(command)
    return result

@observe()
def get_weather(city: str):
    print("🔨 Tool Called: get_weather", city)

    url = f"https://wttr.in/{city}?format=%C+%t"
    response = requests.get(url)

    if response.status_code == 200:
        return f"The weather in {city} is {response.text}."
    
    return "Something went wrong"

@observe()
def add(x, y):
    print("🔨 Tool Called: add", x, y)
    return x + y


available_tools = {
    "get_weather": {
        "fn": get_weather,
        "description": "Takes a city name as an input and returns the current weather for the city"
    },
    "run_command": {
        "fn": run_command,
        "description": "Takes a command as input to execute on system and returns ouput"
    }
}

system_prompt = """
You are a helpful AI Assistant specialized in resolving user queries.

You work in:
start -> plan -> action -> observe -> output mode.

For the given user query and available tools:
1. Plan step by step
2. Choose relevant tool
3. Execute tool
4. Observe output
5. Return final answer

Rules:
- Follow Output JSON format strictly
- Perform one step at a time
- Carefully analyze the user query

Output JSON Format:
{
    "step": "string",
    "content": "string",
    "function": "function name if action step",
    "input": "input for function"
}

Available Tools:
- get_weather
- run_command

Example:
User: What is weather in Delhi?

Output:
{
    "step": "plan",
    "content": "User wants weather information for Delhi"
}

Output:
{
    "step": "action",
    "function": "get_weather",
    "input": "Delhi"
}

Output:
{
    "step": "observe",
    "output": "Cloudy 25C"
}

Output:
{
    "step": "output",
    "content": "The weather in Delhi is Cloudy 25C"
}
"""

messages = []

while True:

    user_query = input("> ")

    messages.append({
        "role": "user",
        "content": user_query
    })

    while True:

        # Build conversation text for Gemini
        conversation = system_prompt + "\n\n"

        for msg in messages:
            conversation += f"{msg['role']}: {msg['content']}\n"

        response = model.generate_content(conversation)

        raw_output = response.text.strip()

        # Remove markdown json formatting if Gemini adds it
        raw_output = raw_output.replace("```json", "").replace("```", "").strip()

        try:
            parsed_output = json.loads(raw_output)

        except Exception as e:
            print("JSON Parsing Error:", e)
            print("Raw Output:", raw_output)
            break

        messages.append({
            "role": "assistant",
            "content": json.dumps(parsed_output)
        })

        # PLAN STEP
        if parsed_output.get("step") == "plan":
            print(f"🧠: {parsed_output.get('content')}")
            continue

        # ACTION STEP
        if parsed_output.get("step") == "action":

            tool_name = parsed_output.get("function")
            tool_input = parsed_output.get("input")

            if available_tools.get(tool_name):

                tool_function = available_tools[tool_name]["fn"]

                output = tool_function(tool_input)

                observation = {
                    "step": "observe",
                    "output": output
                }

                messages.append({
                    "role": "assistant",
                    "content": json.dumps(observation)
                })

                continue

        # FINAL OUTPUT STEP
        if parsed_output.get("step") == "output":
            print(f"🤖: {parsed_output.get('content')}")
            break