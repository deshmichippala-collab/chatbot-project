"""Flask API + web UI.   Run: python app.py   ->  http://127.0.0.1:5000"""
import uuid

from flask import Flask, jsonify, request, send_from_directory

from chatbot.engine import Chatbot, Session

app = Flask(__name__, static_folder="static", static_url_path="/static")
bot = Chatbot()
SESSIONS: dict[str, Session] = {}   # in-memory; use Redis/DB in production


@app.get("/")
def index():
    return send_from_directory("static", "index.html")


@app.get("/health")
def health():
    return jsonify(status="ok", intents=len(bot.classes), threshold=bot.threshold)


@app.get("/intents")
def intents():
    return jsonify(intents=sorted(bot.classes))


@app.post("/chat")
def chat():
    payload = request.get_json(silent=True) or {}
    message = payload.get("message", "")
    if not isinstance(message, str) or len(message) > 500:
        return jsonify(error="'message' must be a string up to 500 characters"), 400
    sid = payload.get("session_id") or str(uuid.uuid4())
    session = SESSIONS.setdefault(sid, Session())
    result = bot.reply(message, session)
    result["session_id"] = sid
    return jsonify(result)


@app.post("/reset")
def reset():
    sid = (request.get_json(silent=True) or {}).get("session_id")
    SESSIONS.pop(sid, None)
    return jsonify(status="reset")


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
