import os

import requests
import streamlit as st
from dotenv import load_dotenv

from langchain.agents import AgentExecutor, create_react_agent
from langchain.tools import tool
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI

# ==========================================
# PAGE SETUP
# ==========================================
st.set_page_config(page_title="Research & Weather Agent", page_icon="🤖", layout="centered")

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")
WEATHERSTACK_API_KEY = os.getenv("WEATHERSTACK_API_KEY")

missing = [
    name
    for name, value in {
        "OPENAI_API_KEY": OPENAI_API_KEY,
        "TAVILY_API_KEY": TAVILY_API_KEY,
        "WEATHERSTACK_API_KEY": WEATHERSTACK_API_KEY,
    }.items()
    if not value
]

# ==========================================
# PROMPT (same text as hwchase17/react)
# ==========================================
REACT_TEMPLATE = """Answer the following questions as best you can. You have access to the following tools:

{tools}

Use the following format:

Question: the input question you must answer
Thought: you should always think about what to do
Action: the action to take, should be one of [{tool_names}]
Action Input: the input to the action
Observation: the result of the action
... (this Thought/Action/Action Input/Observation can repeat N times)
Thought: I now know the final answer
Final Answer: the final answer to the original question

Begin!

Question: {input}
Thought:{agent_scratchpad}"""



# ==========================================
# WEATHER TOOL
# ==========================================

@tool
def get_weather_data(city: str) -> str:
    """Fetch current weather information for a city. Input is just the city name."""
    city = city.strip().strip('"').strip("'")
    try:
        response = requests.get(
            "https://api.apilayer.net/weatherstack/current",
            params={"access_key": WEATHERSTACK_API_KEY, "query": city},
            timeout=15,
        )
        data = response.json()
    except Exception as exc:
        return f"Could not fetch weather data for {city}: {exc}"

    if "current" not in data:
        error = data.get("error", {})
        return (
            f"Could not fetch weather data for {city}. "
            f"API said: {error.get('info', data)}"
        )

    current = data["current"]
    description = (current.get("weather_descriptions") or ["n/a"])[0]
    return (
        f"City: {city}\n"
        f"Temperature: {current['temperature']}°C\n"
        f"Weather: {description}\n"
        f"Humidity: {current['humidity']}%"
    )



# ==========================================
# AGENT (built once, reused across reruns)
# ==========================================

@st.cache_resource(show_spinner=False)
def build_agent_executor() -> AgentExecutor:
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0, api_key=OPENAI_API_KEY)
    tools = [TavilySearchResults(max_results=2), get_weather_data]
    prompt = PromptTemplate.from_template(REACT_TEMPLATE)
    agent = create_react_agent(llm=llm, tools=tools, prompt=prompt)
    return AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=True,
        handle_parsing_errors=True,
        return_intermediate_steps=True,
        max_iterations=8,
    )


def build_input(history: list[dict], question: str, max_turns: int = 6) -> str:
    """The ReAct prompt only has {input}, so recent chat turns are folded into it."""
    recent = history[-max_turns:]
    if not recent:
        return question
    lines = [f"{m['role'].capitalize()}: {m['content']}" for m in recent]
    return "Conversation so far:\n" + "\n".join(lines) + f"\n\nNew question: {question}"


def render_steps(steps: list[dict]) -> None:
    if not steps:
        return
    with st.expander(f"Agent steps ({len(steps)})"):
        for i, step in enumerate(steps, start=1):
            st.markdown(f"**Step {i}: `{step['tool']}`**")
            st.code(str(step["input"]), language="text")
            st.caption("Result")
            st.text(str(step["output"])[:1500])


# ==========================================
# SIDEBAR
# ==========================================
with st.sidebar:
    st.header("Settings")
    for name in ["OPENAI_API_KEY", "TAVILY_API_KEY", "WEATHERSTACK_API_KEY"]:
        st.write(("✅ " if name not in missing else "❌ ") + name)
    if st.button("Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()
    st.divider()
    st.caption("Try: *Find the capital of India and then find its current weather.*")

# ==========================================
# MAIN UI
# ==========================================
st.title("🤖 Research & Weather Agent")
st.caption("A ReAct agent with web search (Tavily) and live weather (Weatherstack).")

if missing:
    st.error("Missing from your .env file: " + ", ".join(missing))
    st.stop()

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        render_steps(message.get("steps", []))

question = st.chat_input("Ask a question...")

if question:
    history = list(st.session_state.messages)
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                result = build_agent_executor().invoke(
                    {"input": build_input(history, question)}
                )
                answer = result["output"]
                steps = [
                    {"tool": action.tool, "input": action.tool_input, "output": observation}
                    for action, observation in result.get("intermediate_steps", [])
                ]
            except Exception as exc:
                answer = f"Something went wrong: {exc}"
                steps = []

        st.markdown(answer)
        render_steps(steps)

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "steps": steps}
    )