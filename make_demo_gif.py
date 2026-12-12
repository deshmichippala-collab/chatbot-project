"""Render docs/demo.gif from a REAL scripted conversation with the bot (no UI needed).
Usage: python make_demo_gif.py"""
import textwrap
from PIL import Image, ImageDraw, ImageFont
from chatbot.engine import Chatbot, Session

W, H = 640, 520
FONT = None
for p in ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "DejaVuSans.ttf"]:
    try:
        FONT = ImageFont.truetype(p, 15); SMALL = ImageFont.truetype(p, 11); BIG = ImageFont.truetype(p, 17); break
    except OSError:
        pass
FONT = FONT or ImageFont.load_default(); SMALL = SMALL if 'SMALL' in globals() else FONT; BIG = BIG if 'BIG' in globals() else FONT

SCRIPT = ["hi", "where is my order", "10001", "can I pay with UPI?",
          "how do I cancel my order 10003", "yes", "what is the capital of France", "thanks, bye"]


def render(msgs):
    img = Image.new("RGB", (W, H), "#f4f6fb"); d = ImageDraw.Draw(img)
    d.rectangle([0, 0, W, 46], fill="#3b5bdb"); d.text((16, 12), "ShopBot - ShopEasy support", font=BIG, fill="white")
    # layout from bottom so latest messages stay visible
    blocks = []
    for who, text, meta in msgs:
        lines = textwrap.wrap(text, 46) or [""]
        h = len(lines) * 20 + 16 + (14 if meta else 0)
        blocks.append((who, lines, meta, h))
    y = H - 12
    for who, lines, meta, h in reversed(blocks):
        y -= h + 8
        if y < 50: break
        w = max(d.textlength(l, font=FONT) for l in lines) + 26
        w = max(w, d.textlength(meta, font=SMALL) + 26) if meta else w
        x0 = W - 16 - w if who == "user" else 16
        d.rounded_rectangle([x0, y, x0 + w, y + h], 12, fill="#3b5bdb" if who == "user" else "#e4e9fb")
        for i, l in enumerate(lines):
            d.text((x0 + 13, y + 8 + i * 20), l, font=FONT, fill="white" if who == "user" else "#1c2333")
        if meta: d.text((x0 + 13, y + h - 17), meta, font=SMALL, fill="#6b7385")
    return img


bot, s = Chatbot(), Session()
msgs, frames, durs = [], [], []
frames.append(render(msgs)); durs.append(600)
for m in SCRIPT:
    msgs.append(("user", m, None)); frames.append(render(msgs)); durs.append(900)
    r = bot.reply(m, s)
    msgs.append(("bot", r["reply"], f"intent: {r['intent']} | confidence: {r['confidence']:.0%}"))
    frames.append(render(msgs)); durs.append(1900)
frames[0].save("docs/demo.gif", save_all=True, append_images=frames[1:], duration=durs, loop=0, optimize=True)
print("saved docs/demo.gif", len(frames), "frames")
