# Search & Weather AI Agent

A LangChain **ReAct agent** that can search the web and fetch live weather, so it can answer multi-step questions like:

> *"Find the capital of India and then find its current weather."*

The agent reasons step by step, decides which tool to call, and combines the results into a final answer.

## Features

- **Web search** via [Tavily](https://tavily.com/)
- **Live weather** (temperature, conditions, humidity) via [Weatherstack](https://weatherstack.com/)
- **LLM**: OpenAI `gpt-4o-mini` driving a ReAct (Thought → Action → Observation) loop
- **Streamlit chat UI** with conversation memory and an expandable view of each agent step
- **CLI script** for a quick one-shot run

## Project structure

| File | Description |
|------|-------------|
| `app.py` | Streamlit chat app (recommended) |
| `main.py` | Minimal command-line version with a hard-coded question |
| `requirements.txt` | Python dependencies |
| `.env.example` | Template for required API keys |

## Setup

1. **Clone the repo**
   ```bash
   git clone https://github.com/Maxiflexy/Search-Weather-AI-Agent.git
   cd Search-Weather-AI-Agent
   ```

2. **Create a virtual environment and install dependencies**
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

3. **Add your API keys** – copy the template and fill it in:
   ```bash
   cp .env.example .env
   ```
   ```
   OPENAI_API_KEY=...
   TAVILY_API_KEY=...
   WEATHERSTACK_API_KEY=...
   ```

## Usage

**Streamlit app**
```bash
streamlit run app.py
```

**Command line**
```bash
python main.py
```
Edit the question at the bottom of `main.py` to ask something different. Note that `main.py` pulls the prompt from LangChain Hub (`hwchase17/react`); `app.py` embeds the same prompt locally.

## How it works

1. The user's question (plus recent chat history) goes to the ReAct agent.
2. The LLM picks a tool: `TavilySearchResults` for facts, or `get_weather_data` for a city's weather.
3. The tool's observation is fed back to the LLM, which repeats until it has a final answer (max 8 iterations).

## Notes

- Never commit your `.env` file; it is listed in `.gitignore`.
- The free Weatherstack plan only supports HTTP/limited requests; `app.py` uses the `api.apilayer.net` endpoint.
