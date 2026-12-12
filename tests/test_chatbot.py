import pytest
from chatbot.engine import Chatbot, Session
from chatbot.preprocess import normalize


@pytest.fixture(scope="module")
def bot():
    return Chatbot()


def test_normalize():
    assert normalize("What's the STATUS?!") == "what is the status"
    assert normalize("thx") == "thanks"


@pytest.mark.parametrize("text,intent", [
    ("hello there", "greeting"), ("what payment methods do you accept", "payment_methods"),
    ("how long does delivery take", "shipping_info"), ("I forgot my password", "account_help"),
])
def test_core_intents(bot, text, intent):
    assert bot.reply(text, Session())["intent"] == intent


def test_out_of_scope_falls_back(bot):
    assert bot.reply("explain quantum entanglement", Session())["intent"] == "fallback"


def test_slot_filling_order_status(bot):
    s = Session()
    r1 = bot.reply("where is my order", s)
    assert r1["intent"] == "order_status" and "order ID" in r1["reply"]
    r2 = bot.reply("10001", s)
    assert "Shipped" in r2["reply"]


def test_unknown_order_reprompts(bot):
    s = Session()
    bot.reply("track my order", s)
    assert "couldn't find" in bot.reply("99999", s)["reply"]


def test_cancel_flow_with_confirmation():
    b = Chatbot()   # fresh copy: cancelling mutates in-memory orders
    s = Session()
    b.reply("cancel my order 10003", s)
    assert s.awaiting_confirmation == "cancel_order"
    assert "has been cancelled" in b.reply("yes", s)["reply"]
    assert b.orders["10003"]["status"] == "Cancelled"


def test_cancel_not_allowed_when_out_for_delivery(bot):
    r = bot.reply("cancel my order 10002", Session())
    assert "can no longer be cancelled" in r["reply"]


def test_empty_message(bot):
    assert "type a message" in bot.reply("   ", Session())["reply"].lower()


def test_api():
    from app import app
    c = app.test_client()
    assert c.get("/health").json["status"] == "ok"
    r = c.post("/chat", json={"message": "hi"})
    assert r.status_code == 200 and r.json["intent"] == "greeting" and r.json["session_id"]
    assert c.post("/chat", json={"message": 123}).status_code == 400
