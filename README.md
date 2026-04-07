# 🔭 AgentLens — AI-Powered LLM Discovery for Agentic Workflows

> **100% Local · No API Keys Required · Powered by Ollama**

AgentLens is a Flask web application that helps you discover and compare the best LLMs for any agentic AI workflow. It uses your **locally installed Ollama models** to power all recommendations — no OpenAI key, no cloud APIs, no cost.

---

## ✨ Features

- 🧠 **Ollama-powered recommendations** — Uses your local models (Llama 3, Mistral, Qwen, etc.) to generate LLM recommendations
- ☁ **Cloud + Open-source coverage** — Recommends both cloud APIs (GPT-4o, Claude, Gemini) and local models
- ⬡ **Local model inventory** — Lists all your Ollama models with metadata, suitability scores, and tool-calling support
- ⊞ **Comparison table** — Side-by-side comparison of all recommended models
- 🧪 **Live model testing** — Test any local Ollama model directly from the UI
- 📜 **Search history** — Quick access to recent queries within the session
- 🎨 **Beautiful dark UI** — No Streamlit, no templates — fully custom Flask + HTML/CSS/JS

---

## 🛠 Tech Stack

| Component | Technology |
|-----------|-----------|
| Backend | Python 3.10+ · Flask |
| AI Engine | Ollama (local LLMs — Llama 3, Mistral, Qwen, etc.) |
| Local Models | Ollama REST API (`http://localhost:11434`) |
| Frontend | Vanilla HTML · CSS · JavaScript (no frameworks) |
| Config | python-dotenv · `config.py` |

---

## 🚀 Setup & Installation

### 1. Install Ollama
Download and install from [https://ollama.com](https://ollama.com)

```bash
# Start the Ollama server
ollama serve

# Pull at least one capable model
ollama pull llama3.2
ollama pull mistral
ollama pull qwen2.5
```

### 2. Clone / Download this project
```bash
cd Lens-Agentic
```

### 3. Create a virtual environment
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Mac / Linux
source venv/bin/activate
```

### 4. Install dependencies
```bash
pip install -r requirements.txt
```

### 5. Run the app
```bash
python app.py
```

Open your browser at: **http://localhost:5000**

---

## 📁 Project Structure

```
Lens-Agentic/
├── app.py              # Flask routes & server
├── agent_core.py       # LLM recommendation engine (Ollama-powered)
├── ollama_utils.py     # Local model listing, scoring, testing
├── config.py           # Settings (Ollama URL, default model)
├── requirements.txt    # Python dependencies
├── README.md           # This file
└── templates/
    └── index.html      # Full frontend UI
```

---

## 💡 Example Queries

- *"I'm building a marketing automation agent that writes copy, runs A/B tests, and generates PDF reports."*
- *"Customer support agent that routes tickets, drafts replies, and escalates complex issues to humans."*
- *"Coding assistant agent that autonomously writes, reviews, debugs, and tests Python code."*
- *"Research agent that searches the web, summarizes papers, and compiles literature reviews."*

---

## ⚙ Configuration

Edit `config.py` to customize:

```python
OLLAMA_BASE_URL = "http://localhost:11434"   # Ollama server URL
DEFAULT_CHAT_MODEL = "llama3.2"              # Preferred model for recommendations
FALLBACK_MODELS = ["llama3.2", "mistral", "qwen2.5", ...]  # Auto-fallback chain
```

---

## 🎓 Academic Info

**Institution:** Corvit Systems  
**Program:** NAVTTC | Digital Pakistan  
**Track:** AI (ML, DL) Engineering  
**Assessment:** Mid-Term Exam Project (50% Marks)  

---

*Built with 🔭 AgentLens — No API keys. Just intelligence.*
