import requests
from config import OLLAMA_BASE_URL, FALLBACK_MODELS

TOOL_CALLING_MODELS = [
    "llama3", "llama3.1", "llama3.2", "llama3.3",
    "mistral", "mistral-nemo", "mistral-small",
    "qwen2", "qwen2.5", "qwen2.5-coder",
    "phi3", "phi3.5", "phi4",
    "gemma2", "gemma3",
    "deepseek-r1", "deepseek-v2",
    "command-r", "command-r-plus",
    "mixtral", "nous-hermes", "openhermes",
    "functionary", "nexusraven",
]

AGENTIC_KEYWORDS = ["instruct", "tool", "agent", "chat", "function", "coder"]


def is_ollama_running() -> bool:
    try:
        r = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=3)
        return r.status_code == 200
    except Exception:
        return False


def list_local_models() -> list[dict]:
    try:
        r = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=5)
        if r.status_code != 200:
            return []
        models = []
        for m in r.json().get("models", []):
            name = m.get("name", "unknown")
            base = name.split(":")[0].lower()
            size_bytes = m.get("size", 0)
            size_gb = round(size_bytes / 1e9, 2)
            details = m.get("details", {})
            param_size = details.get("parameter_size", "Unknown")
            quant = details.get("quantization_level", "Unknown")
            family = details.get("family", "Unknown")
            tool_support = any(k in base for k in TOOL_CALLING_MODELS)
            models.append({
                "name": name,
                "size_gb": size_gb,
                "parameters": param_size,
                "quantization": quant,
                "family": family,
                "tool_calling": tool_support,
                "cost": "Free (Local)",
                "privacy": "Full Privacy",
            })
        return models
    except Exception:
        return []


def get_available_chat_model(preferred: str = None) -> str | None:
    """Return the first available model from fallback chain."""
    installed = {m["name"].split(":")[0] for m in list_local_models()}
    installed_full = {m["name"] for m in list_local_models()}

    if preferred:
        base = preferred.split(":")[0]
        if preferred in installed_full or base in installed:
            return preferred

    for model in FALLBACK_MODELS:
        if model in installed:
            return model
    # Return first available
    all_models = list_local_models()
    return all_models[0]["name"] if all_models else None


def score_local_model(model: dict, query: str) -> str:
    query_lower = query.lower()
    name_lower = model["name"].lower()
    score = 0
    if model["tool_calling"]:
        score += 3
    for kw in AGENTIC_KEYWORDS:
        if kw in name_lower:
            score += 1
    if ("code" in query_lower or "coding" in query_lower) and ("code" in name_lower or "deep" in name_lower):
        score += 2
    if ("fast" in query_lower or "light" in query_lower) and model["size_gb"] < 5:
        score += 2
    if score >= 5:
        return "Excellent"
    elif score >= 3:
        return "Good"
    elif score >= 1:
        return "Fair"
    return "Limited"


def get_local_models_with_scores(query: str) -> list[dict]:
    models = list_local_models()
    for m in models:
        m["suitability"] = score_local_model(m, query)
    return models


def test_local_model(model_name: str, prompt: str) -> str:
    try:
        r = requests.post(
            f"{OLLAMA_BASE_URL}/api/generate",
            json={"model": model_name, "prompt": prompt, "stream": False},
            timeout=60,
        )
        if r.status_code == 200:
            return r.json().get("response", "No response received.")
        return f"Error: HTTP {r.status_code}"
    except Exception as e:
        return f"Error contacting Ollama: {str(e)}"
