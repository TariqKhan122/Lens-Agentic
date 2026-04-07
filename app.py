from flask import Flask, render_template, request, jsonify, session
from config import APP_SECRET_KEY
from agent_core import search_llms_for_workflow
from ollama_utils import (
    get_local_models_with_scores,
    is_ollama_running,
    test_local_model,
    list_local_models,
    get_available_chat_model,
)

app = Flask(__name__)
app.secret_key = APP_SECRET_KEY


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/status")
def api_status():
    ollama_ok = is_ollama_running()
    chat_model = get_available_chat_model() if ollama_ok else None
    local_models = list_local_models() if ollama_ok else []
    return jsonify({
        "ollama": ollama_ok,
        "chat_model": chat_model,
        "model_count": len(local_models),
    })


@app.route("/api/models")
def get_models():
    """Return list of locally installed Ollama models for UI dropdown."""
    models = list_local_models()
    return jsonify({"models": [m["name"] for m in models]})


@app.route("/api/search", methods=["POST"])
def search():
    data = request.get_json()
    query = data.get("query", "").strip()
    model_override = data.get("model", None)

    if not query:
        return jsonify({"error": "Query cannot be empty."}), 400

    if not is_ollama_running():
        return jsonify({"error": "Ollama is not running. Please start Ollama and try again."}), 503

    try:
        cloud_models = search_llms_for_workflow(query, model_override)
        local_models = get_local_models_with_scores(query)

        # Session history
        history = session.get("history", [])
        if query not in history:
            history.insert(0, query)
        session["history"] = history[:10]

        return jsonify({
            "cloud_models": cloud_models,
            "local_models": local_models,
            "query": query,
            "powered_by": model_override or get_available_chat_model(),
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/test-model", methods=["POST"])
def test_model():
    data = request.get_json()
    model_name = data.get("model_name", "")
    prompt = data.get("prompt", "")
    if not model_name or not prompt:
        return jsonify({"error": "model_name and prompt are required."}), 400
    result = test_local_model(model_name, prompt)
    return jsonify({"response": result})


@app.route("/api/history")
def history():
    return jsonify({"history": session.get("history", [])})


if __name__ == "__main__":
    print("=" * 50)
    print("  AgentLens — Ollama-Powered LLM Discovery")
    print("  Running at: http://localhost:5000")
    print("=" * 50)
    app.run(debug=True, port=5000)
