import json
import re
import requests
from config import OLLAMA_BASE_URL
from ollama_utils import get_available_chat_model

SYSTEM_PROMPT = """You are AgentLens — an expert AI model recommender specializing in agentic AI workflows.

When given a description of an agentic workflow, analyze it and recommend the best LLMs available today.

You MUST respond with ONLY a valid JSON array — no markdown, no backticks, no explanation, nothing else.

JSON structure (return 5 to 8 models, ranked highest suitability first):
[
  {
    "name": "Official model name and version",
    "provider": "Provider (OpenAI / Anthropic / Meta / Google / Mistral / etc.)",
    "description": "1-2 sentence summary of strengths for the queried workflow.",
    "parameters": "Parameter count e.g. 7B, 70B, 405B, Unknown",
    "context_window": "e.g. 8K, 32K, 128K, 200K, 1M",
    "key_features": ["feature1", "feature2", "feature3", "feature4"],
    "tool_calling": "Yes — native function calling / No — not supported",
    "cost_tier": "Free / Low / Medium / High / Enterprise",
    "suitability_score": 92,
    "why_this_model": "One sentence explaining why this model fits the workflow."
  }
]

Rules:
- suitability_score must be an integer 0-100.
- Include a mix of: cloud models (GPT-4o, Claude, Gemini) AND open-source/local models (Llama 3, Mistral, Qwen, Phi, Gemma, DeepSeek).
- Prioritize tool/function calling support for agentic workflows.
- Be accurate about current model capabilities as of 2024-2025.
- Return ONLY the JSON array. Nothing before or after it.
"""


def search_llms_for_workflow(query: str, model_override: str = None) -> list[dict]:
    """Use a local Ollama model to recommend LLMs for the given workflow."""
    chat_model = model_override or get_available_chat_model()
    if not chat_model:
        return _fallback_models()

    user_message = (
        f"Agentic workflow description: {query}\n\n"
        "Recommend the best LLMs for this workflow. "
        "Return ONLY the JSON array as instructed."
    )

    try:
        response = requests.post(
            f"{OLLAMA_BASE_URL}/api/chat",
            json={
                "model": chat_model,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_message},
                ],
                "stream": False,
                "options": {
                    "temperature": 0.2,
                    "num_predict": 2048,
                },
            },
            timeout=120,
        )
        if response.status_code != 200:
            return _fallback_models()

        raw = response.json().get("message", {}).get("content", "")
        return parse_llm_response(raw)

    except Exception:
        return _fallback_models()


def parse_llm_response(raw: str) -> list[dict]:
    if not raw:
        return _fallback_models()

    # Strip markdown fences
    cleaned = re.sub(r"```(?:json)?", "", raw).strip().rstrip("`").strip()

    # Try direct parse
    try:
        data = json.loads(cleaned)
        if isinstance(data, list):
            return _validate_models(data)
    except json.JSONDecodeError:
        pass

    # Extract JSON array with regex
    match = re.search(r"\[.*?\]", cleaned, re.DOTALL)
    if match:
        try:
            data = json.loads(match.group())
            if isinstance(data, list):
                return _validate_models(data)
        except json.JSONDecodeError:
            pass

    return _fallback_models()


def _validate_models(models: list) -> list[dict]:
    required = ["name", "provider", "description", "parameters", "key_features", "tool_calling", "suitability_score"]
    valid = []
    for m in models:
        if not isinstance(m, dict):
            continue
        for key in required:
            if key not in m:
                m[key] = "Unknown" if key != "suitability_score" else 50
        if not isinstance(m.get("key_features"), list):
            m["key_features"] = [str(m["key_features"])]
        m.setdefault("cost_tier", "Unknown")
        m.setdefault("context_window", "Unknown")
        m.setdefault("why_this_model", "")
        try:
            m["suitability_score"] = int(m["suitability_score"])
        except (ValueError, TypeError):
            m["suitability_score"] = 50
        valid.append(m)
    return sorted(valid, key=lambda x: x.get("suitability_score", 0), reverse=True)


def _fallback_models() -> list[dict]:
    return [
        {
            "name": "GPT-4o",
            "provider": "OpenAI",
            "description": "OpenAI's flagship model with best-in-class reasoning, tool use, and multimodal input — the go-to choice for production agentic systems.",
            "parameters": "Unknown (estimated large)",
            "context_window": "128K",
            "key_features": ["Native function calling", "Parallel tool execution", "Multimodal", "Structured outputs", "128K context"],
            "tool_calling": "Yes — native parallel function calling",
            "cost_tier": "High",
            "suitability_score": 96,
            "why_this_model": "Industry gold standard for agentic pipelines requiring reliable tool use and complex reasoning.",
        },
        {
            "name": "Claude 3.5 Sonnet",
            "provider": "Anthropic",
            "description": "Anthropic's top model excelling at long-context reasoning, accurate tool use, and following complex multi-step instructions.",
            "parameters": "Unknown",
            "context_window": "200K",
            "key_features": ["Tool use API", "200K context", "Low hallucination", "Strong instruction following"],
            "tool_calling": "Yes — native tool use",
            "cost_tier": "High",
            "suitability_score": 94,
            "why_this_model": "Exceptional reliability for multi-step agent loops with 200K context window.",
        },
        {
            "name": "Llama 3.1 70B",
            "provider": "Meta",
            "description": "Meta's open-source flagship, deployable locally via Ollama — strong tool calling at zero API cost.",
            "parameters": "70B",
            "context_window": "128K",
            "key_features": ["Open source", "Tool calling", "128K context", "Local deployment", "No API cost"],
            "tool_calling": "Yes — function calling supported",
            "cost_tier": "Free",
            "suitability_score": 88,
            "why_this_model": "Best open-source choice for self-hosted agentic systems with no ongoing API costs.",
        },
        {
            "name": "Gemini 1.5 Pro",
            "provider": "Google",
            "description": "Google's multimodal model with an unmatched 1M token context window, ideal for agents that process large documents.",
            "parameters": "Unknown",
            "context_window": "1M",
            "key_features": ["1M context window", "Multimodal", "Function calling", "Code execution"],
            "tool_calling": "Yes — native function calling",
            "cost_tier": "Medium",
            "suitability_score": 85,
            "why_this_model": "Best choice when your agent needs to process enormous amounts of context data.",
        },
        {
            "name": "Mistral Large 2",
            "provider": "Mistral AI",
            "description": "Mistral's flagship model with excellent multilingual support and native tool calling — efficient and cost-effective.",
            "parameters": "123B",
            "context_window": "128K",
            "key_features": ["Native tool calling", "Multilingual", "128K context", "JSON mode", "Cost efficient"],
            "tool_calling": "Yes — native parallel function calling",
            "cost_tier": "Medium",
            "suitability_score": 82,
            "why_this_model": "Strong balance of capability and cost for production agentic deployments.",
        },
        {
            "name": "Qwen2.5 72B",
            "provider": "Alibaba",
            "description": "Alibaba's open-source model with outstanding coding and reasoning, strong tool calling, and local deployability.",
            "parameters": "72B",
            "context_window": "128K",
            "key_features": ["Open source", "Tool calling", "Strong coding", "128K context", "Ollama compatible"],
            "tool_calling": "Yes — function calling supported",
            "cost_tier": "Free",
            "suitability_score": 80,
            "why_this_model": "Excellent open-source alternative with strong agentic capabilities for coding workflows.",
        },
    ]
