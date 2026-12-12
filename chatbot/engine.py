"""Chatbot engine: intent prediction + simple dialogue manager (slot filling, confirmation, context)."""
import json
import random
import re
from dataclasses import dataclass, field
from typing import Optional

from .model import ROOT, load_intents, load_model
from .preprocess import normalize

CONFIDENCE_THRESHOLD = 0.40   # below this -> fallback
ORDER_ID_RE = re.compile(r"\b(?:ord[-_ ]?)?(\d{5})\b", re.I)
YES = {"yes", "y", "yeah", "yep", "sure", "ok", "okay", "confirm", "please do", "go ahead"}
NO = {"no", "n", "nope", "nah", "don't", "do not", "stop", "never mind", "nevermind"}

FALLBACKS = [
    "Sorry, I didn't quite get that. I can help with orders, returns, shipping, payments, offers and accounts.",
    "I'm not sure I understand. Could you rephrase? Or type 'agent' to talk to a human.",
]


@dataclass
class Session:
    """Per-user dialogue state."""
    pending_intent: Optional[str] = None      # intent waiting for a slot
    awaiting_confirmation: Optional[str] = None
    slots: dict = field(default_factory=dict)
    last_intent: Optional[str] = None
    history: list = field(default_factory=list)


class Chatbot:
    def __init__(self, model=None, threshold: float = CONFIDENCE_THRESHOLD):
        self.model = model or load_model()
        self.threshold = threshold
        data = load_intents()
        self.responses = {i["tag"]: i["responses"] for i in data["intents"]}
        self.requires = {i["tag"]: i.get("requires", []) for i in data["intents"]}
        with open(ROOT / "data" / "orders.json") as f:
            self.orders = json.load(f)
        self.classes = list(self.model.classes_)

    # ---------- NLU ----------
    def predict(self, text: str, top_k: int = 3):
        """Return [(intent, probability), ...] sorted by confidence."""
        probs = self.model.predict_proba([text])[0]
        order = probs.argsort()[::-1][:top_k]
        return [(str(self.classes[i]), float(probs[i])) for i in order]

    @staticmethod
    def extract_order_id(text: str) -> Optional[str]:
        m = ORDER_ID_RE.search(text)
        return m.group(1) if m else None

    # ---------- Dialogue management ----------
    def reply(self, text: str, session: Optional[Session] = None) -> dict:
        session = session or Session()
        text = (text or "").strip()
        if not text:
            return self._out("Please type a message and I'll do my best to help.", None, 0.0, session)

        norm = normalize(text)

        # 1) pending yes/no confirmation (e.g. cancel order)
        if session.awaiting_confirmation:
            if norm in {normalize(w) for w in YES} or norm.split()[:1] and norm.split()[0] in YES:
                return self._confirm_yes(session)
            if norm in {normalize(w) for w in NO} or norm.split()[:1] and norm.split()[0] in NO:
                session.awaiting_confirmation = None
                session.pending_intent = None
                return self._out("Okay, I've left your order unchanged. Anything else?", "confirmation_no", 1.0, session)
            session.awaiting_confirmation = None  # user changed topic; fall through

        # 2) explicit escalation keyword
        if norm in {"agent", "human", "operator"}:
            return self._intent_reply("contact_human", 1.0, session)

        # 3) slot filling: user answers the bot's question with an order id
        oid = self.extract_order_id(text)
        if session.pending_intent and oid:
            session.slots["order_id"] = oid
            intent = session.pending_intent
            session.pending_intent = None
            return self._fulfil(intent, 1.0, session)

        # 4) normal intent classification
        top = self.predict(text)
        intent, conf = top[0]
        if conf < self.threshold:
            return self._out(random.choice(FALLBACKS), "fallback", conf, session, top)

        if oid:
            session.slots["order_id"] = oid
        return self._intent_reply(intent, conf, session, top)

    def _intent_reply(self, intent, conf, session, top=None):
        needs = self.requires.get(intent, [])
        if "order_id" in needs and "order_id" not in session.slots:
            session.pending_intent = intent
            return self._out("Sure - could you share your 5-digit order ID? (e.g. 10001)", intent, conf, session, top)
        return self._fulfil(intent, conf, session, top)

    def _fulfil(self, intent, conf, session, top=None):
        template = random.choice(self.responses[intent])
        if "order_id" in self.requires.get(intent, []):
            oid = session.slots.get("order_id")
            order = self.orders.get(oid)
            if not order:
                session.slots.pop("order_id", None)
                session.pending_intent = intent
                return self._out(f"I couldn't find order {oid}. Please check the ID and try again.", intent, conf, session, top)
            if intent == "cancel_order":
                if not order["cancellable"]:
                    session.slots.pop("order_id", None)
                    return self._out(f"Order {oid} is '{order['status']}' and can no longer be cancelled. "
                                     "You can return it after delivery.", intent, conf, session, top)
                session.awaiting_confirmation = "cancel_order"
            text = template.format(order_id=oid, status=order["status"], eta=order["eta"])
        else:
            text = template
        return self._out(text, intent, conf, session, top)

    def _confirm_yes(self, session):
        what = session.awaiting_confirmation
        session.awaiting_confirmation = None
        if what == "cancel_order":
            oid = session.slots.pop("order_id", "?")
            self.orders[oid]["status"] = "Cancelled"
            self.orders[oid]["cancellable"] = False
            return self._out(f"Done - order {oid} has been cancelled. A confirmation email is on its way.",
                             "cancel_order_confirmed", 1.0, session)
        return self._out("Done.", "confirmation_yes", 1.0, session)

    @staticmethod
    def _out(text, intent, conf, session, top=None):
        session.last_intent = intent
        session.history.append({"intent": intent, "confidence": round(conf, 3)})
        return {"reply": text, "intent": intent, "confidence": round(conf, 3),
                "alternatives": [{"intent": i, "confidence": round(c, 3)} for i, c in (top or [])]}
