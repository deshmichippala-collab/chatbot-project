"""Evaluate on a SEPARATE hand-written test set (paraphrases not in training data).

Reports: accuracy, per-intent coverage, out-of-scope fallback rate and confidence-threshold sweep.
Usage: python evaluate.py
"""
import json
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from chatbot.engine import Chatbot
from chatbot.model import ROOT

bot = Chatbot()
test = json.load(open(ROOT / "data" / "test_set.json"))

# ---- in-scope accuracy & coverage
per_intent = defaultdict(lambda: [0, 0])
wrong = []
for text, gold in test["in_scope"]:
    pred, conf = bot.predict(text, 1)[0]
    ok = pred == gold
    per_intent[gold][0] += ok
    per_intent[gold][1] += 1
    if not ok:
        wrong.append((text, gold, pred, round(conf, 2)))
n_ok = sum(v[0] for v in per_intent.values())
n = sum(v[1] for v in per_intent.values())
print(f"Held-out paraphrase accuracy: {n_ok}/{n} = {n_ok/n:.1%}")
print("\nPer-intent coverage (correct/total):")
for k, (a, b) in sorted(per_intent.items()):
    print(f"  {k:22s} {a}/{b}")
print("\nMisclassified:")
for w in wrong:
    print("  ", w)

# ---- threshold sweep: answer rate on in-scope vs rejection of out-of-scope
rows = []
for th in [0.0, 0.2, 0.3, 0.35, 0.4, 0.5, 0.6]:
    handled_ok = sum(1 for t, g in test["in_scope"]
                     if (lambda p: p[1] >= th and p[0] == g)(bot.predict(t, 1)[0]))
    rejected = sum(1 for t in test["out_of_scope"] if bot.predict(t, 1)[0][1] < th)
    rows.append((th, handled_ok / n, rejected / len(test["out_of_scope"])))
print("\nThreshold  in-scope correct-answer rate  out-of-scope rejection rate")
for th, a, r in rows:
    print(f"  {th:<8.2f} {a:>10.1%} {r:>28.1%}")

fig, ax = plt.subplots(figsize=(6, 4))
ax.plot([r[0] for r in rows], [r[1] for r in rows], marker="o", label="In-scope answered correctly")
ax.plot([r[0] for r in rows], [r[2] for r in rows], marker="s", label="Out-of-scope rejected")
ax.axvline(bot.threshold, ls="--", c="grey", label=f"chosen = {bot.threshold}")
ax.set_xlabel("Confidence threshold"); ax.set_ylabel("Rate"); ax.legend(); ax.set_title("Threshold trade-off")
fig.tight_layout(); fig.savefig(ROOT / "reports" / "threshold_tradeoff.png", dpi=130)

json.dump({"heldout_accuracy": n_ok / n, "n": n,
           "per_intent": {k: v for k, v in per_intent.items()},
           "threshold_sweep": rows, "misclassified": wrong},
          open(ROOT / "reports" / "eval_heldout.json", "w"), indent=2)
