import os

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

# Default model for LLM search — user can override in UI
DEFAULT_CHAT_MODEL = "llama3.2"

# Fallback chain if default not installed
FALLBACK_MODELS = ["llama3.2", "llama3.1", "llama3", "mistral", "qwen2.5", "qwen2", "phi3", "gemma2"]

APP_SECRET_KEY = "agentlens-ollama-2024"
