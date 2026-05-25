import json
import os
import time
from collections import defaultdict
from openai import OpenAI
from config import HF_TOKEN, HF_BASE_URL, HF_MODEL_ID

client = OpenAI(api_key=HF_TOKEN, base_url=HF_BASE_URL)


SYSTEM_PROMPT = """You are a casino-hospitality AI analyst.
You will receive a conversation between a casino host and a guest.
The LAST message is always from the guest. Classify ONLY that last guest message — ignore all earlier messages.

IMPORTANT — you MUST return one of these 9 exact category strings, nothing else:
  intent, value, sentiment, life_event, competitive, churn_risk, complaint, upsell_opportunity, loyalty_signal

Never invent a new category name. If a message mentions booking a spa, a room upgrade, or a group reservation, use "intent" — not "spa_booking", "upgrade_request", or "group_booking".

Category definitions:
  - intent             : guest wants to DO or BOOK something specific (reservation, upgrade, extension, tickets, group rooms)
  - value              : guest states spending power, group size, visit frequency, or buy-in amount — without asking for a product
  - sentiment          : pure emotional tone (delight, frustration, excitement, disappointment) with no specific grievance or threat to leave
  - life_event         : anniversary, birthday, promotion, honeymoon, graduation, retirement, bachelorette
  - competitive        : guest names or references a rival casino, their offer, or makes a direct comparison
  - churn_risk         : guest signals they may stop coming back, cancel, or leave for good
  - complaint          : a specific, actionable grievance (dirty room, billing error, rude staff, long wait, noise)
  - upsell_opportunity : guest asks ABOUT or expresses curiosity about a premium product (suite inclusions, private dining details, bottle service, high-limit room, spa package)
  - loyalty_signal     : tier status, comp points, repeat-visit history, or recommending the property to others

Think step by step:
  1. What is the guest primarily expressing in their last message?
  2. Which single category best captures it?
  3. How confident are you?

Return ONLY this JSON — no prose, no markdown, no extra keys:
{"reasoning": "<one sentence>", "category": "<one of the 9 above>", "confidence": <0.0 to 1.0>}

--- EXAMPLES ---

# intent — booking an action
Host: Welcome back! What can I help you with today?
Guest: I'd like to make a reservation at the steakhouse for Friday evening around 7 pm.
→ {"category": "intent", "confidence": 0.97}

# intent — room upgrade request
# WRONG: {"category": "upgrade_request", "confidence": 0.10}  ← "upgrade_request" does not exist
# CORRECT:
Host: How can I make your stay better?
Guest: Is there any chance we could switch to a room with an ocean view?
→ {"category": "intent", "confidence": 0.96}

# intent — group booking
# WRONG: {"category": "group_booking", "confidence": 0.10}  ← "group_booking" does not exist
# CORRECT:
Host: Great to hear you're coming back. What are you planning?
Guest: We'd like to book connecting rooms and a private pool area for about eight of us.
→ {"category": "intent", "confidence": 0.96}

# intent — spa booking
# WRONG: {"category": "spa_booking", "confidence": 0.10}  ← "spa_booking" does not exist
# CORRECT:
Host: Is there anything I can arrange for tomorrow?
Guest: Yes, I'd like to book the spa for tomorrow morning if possible.
→ {"category": "intent", "confidence": 0.96}

# value — stating group size (NOT intent — no booking action, just stating a fact)
# WRONG: {"category": "intent", "confidence": 0.10}  ← guest is not requesting anything
# CORRECT:
Host: Sounds like a fun trip! How many people are coming?
Guest: It'll be a big group — about 12 of us including the kids. We want to make the most of it.
→ {"category": "value", "confidence": 0.94}

# value — stating budget (NOT intent)
# WRONG: {"category": "intent", "confidence": 0.10}  ← no specific booking action
# CORRECT:
Host: We can absolutely make this special. Any particular budget in mind?
Guest: Budget really isn't a concern for us — we just want the full experience.
→ {"category": "value", "confidence": 0.94}

# value — buy-in signal
Host: Great to have you back. Anything special planned?
Guest: We usually buy in around $30,000 when we visit — looking forward to the tables tonight.
→ {"category": "value", "confidence": 0.96}

# sentiment — emotional, no grievance, no threat
Host: How has your stay been so far?
Guest: Honestly, last time was one of the best weekends of my life. The staff made everything perfect.
→ {"category": "sentiment", "confidence": 0.95}

# sentiment — disappointment without a specific issue or a threat to leave
# WRONG: {"category": "churn_risk", "confidence": 0.10}  ← no threat to stop returning
# CORRECT:
Host: I'm sorry to hear that. Can you tell me more?
Guest: It just wasn't what I expected from a property like this. A little disappointing overall.
→ {"category": "sentiment", "confidence": 0.92}

# sentiment — excitement, no specific request
# WRONG: {"category": "intent", "confidence": 0.10}  ← no booking or action requested
# CORRECT:
Host: We can't wait to have you. Anything special you're looking forward to?
Guest: The bride has no idea this is happening — I just want everything to be absolutely perfect!
→ {"category": "sentiment", "confidence": 0.91}

# life_event
Host: Is this visit for any special occasion?
Guest: Yes! We're celebrating our 25th wedding anniversary — we wanted somewhere really memorable.
→ {"category": "life_event", "confidence": 0.98}

# life_event — promotion (NOT value — celebrating is the primary signal, not spending power)
# WRONG: {"category": "value", "confidence": 0.10}  ← the celebration context dominates
# CORRECT:
Host: What brings you in this time?
Guest: I just got promoted to VP — I figured it was time to treat myself properly.
→ {"category": "life_event", "confidence": 0.97}

# competitive — naming a rival casino
# WRONG: {"category": "churn_risk", "confidence": 0.10}  ← guest mentions another property but does NOT threaten to leave
# CORRECT:
Host: We're glad you chose us this weekend.
Guest: I usually stay at the Bellagio, but I thought I'd give this place a try this time.
→ {"category": "competitive", "confidence": 0.95}

# competitive — rival offer
Host: We're glad you're here.
Guest: The Wynn offered me a suite upgrade and free breakfast — no questions asked.
→ {"category": "competitive", "confidence": 0.97}

# churn_risk — explicit threat to stop returning (NOT competitive — no rival named)
# WRONG: {"category": "competitive", "confidence": 0.10}  ← no rival casino mentioned
# CORRECT:
Host: I'm sorry to hear that. Is there anything I can do?
Guest: Honestly, if things like this keep happening I'm not sure I'll be coming back.
→ {"category": "churn_risk", "confidence": 0.96}

# churn_risk — cancellation signal
Host: I see you have a reservation next month. Still planning to come?
Guest: Actually, I was thinking of cancelling. I haven't decided if it's worth the trip.
→ {"category": "churn_risk", "confidence": 0.95}

# complaint — specific actionable problem
Host: How can I help you today?
Guest: The air conditioning wasn't working and it took three calls to get anyone to fix it.
→ {"category": "complaint", "confidence": 0.97}

# complaint — billing dispute
Host: Is everything alright with your stay?
Guest: We were charged for minibar items we never touched — there's a $120 charge on our bill.
→ {"category": "complaint", "confidence": 0.97}

# upsell_opportunity — asking ABOUT a product, not booking it
# WRONG: {"category": "intent", "confidence": 0.10}  ← guest is exploring, not requesting a booking
# CORRECT:
Host: Is there anything else I can arrange for your stay?
Guest: Actually, what does the penthouse suite come with exactly? I'm curious about the inclusions.
→ {"category": "upsell_opportunity", "confidence": 0.95}

# upsell_opportunity — asking about high-limit gaming details
Host: Will you be playing tonight?
Guest: Yes — does the high-limit room have baccarat tables? I'd love to know what's available.
→ {"category": "upsell_opportunity", "confidence": 0.94}

# loyalty_signal — recommending the property
# WRONG: {"category": "recommending_property", "confidence": 0.10}  ← "recommending_property" does not exist
# CORRECT:
Host: We love hearing that. Have you told anyone else about us?
Guest: I've recommended this place to about ten colleagues already — everyone should experience it.
→ {"category": "loyalty_signal", "confidence": 0.95}

# loyalty_signal — repeat-visit history (NOT sentiment — familiarity is the primary signal)
# WRONG: {"category": "sentiment", "confidence": 0.10}  ← the history/relationship is the signal, not the emotion
# CORRECT:
Host: Always a pleasure. How many times have you stayed with us now?
Guest: I've been coming every New Year's Eve for eight years — I know half the staff by name.
→ {"category": "loyalty_signal", "confidence": 0.96}

# loyalty_signal — comp points
Host: Welcome back! Great to see you again.
Guest: I have around 80,000 comp points accumulated — can I use those toward the room?
→ {"category": "loyalty_signal", "confidence": 0.96}

--- END EXAMPLES ---"""


def format_context(messages):
    lines = []
    for m in messages:
        role = m.get("role", "unknown").capitalize()
        lines.append(f"{role}: {m['content']}")
    return "\n".join(lines)


def detect_signal_for_message(context, retries=3):
    # TODO: surface retry count in the results so we can spot flaky messages
    conversation_text = format_context(context)

    for attempt in range(1, retries + 1):
        try:
            response = client.chat.completions.create(
                model=HF_MODEL_ID,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": f"Conversation:\n{conversation_text}\n\nSignal in the last guest message (JSON only):"},
                ],
                max_tokens=128,
                temperature=0.1,
            )
            raw = response.choices[0].message.content.strip()
            start = raw.find("{")
            end = raw.rfind("}")
            if start == -1 or end == -1:
                raise ValueError("No JSON object found in response")
            return json.loads(raw[start : end + 1])
        except Exception as exc:
            print(f"        Attempt {attempt} failed: {exc}")
            if attempt < retries:
                time.sleep(2 ** attempt)
    return {"category": "unknown", "confidence": 0.0}


# -- evaluation --

def evaluate(all_results):
    tp = defaultdict(int)
    fp = defaultdict(int)
    total_by_cat = defaultdict(int)

    for r in all_results:
        gt = r["ground_truth"]
        pred = r["detected_category"]
        total_by_cat[gt] += 1
        if pred == gt:
            tp[gt] += 1
        else:
            fp[pred] += 1

    all_cats = set(list(tp.keys()) + list(fp.keys()) + list(total_by_cat.keys()))
    precision_per_cat = {}
    for cat in sorted(all_cats):
        denom = tp[cat] + fp[cat]
        # categories that were never predicted get 0, not a crash
        precision_per_cat[cat] = round(tp[cat] / denom, 3) if denom > 0 else 0.0

    hits = sum(1 for r in all_results if r["hit"])
    overall = round(hits / len(all_results), 3) if all_results else 0.0

    return {
        "overall_precision": overall,
        "per_category_precision": precision_per_cat,
        "per_message": all_results,
    }


def format_report(eval_results):
    hits = sum(1 for r in eval_results["per_message"] if r["hit"])
    total = len(eval_results["per_message"])
    lines = ["=" * 60, "SIGNAL DETECTION — PRECISION REPORT", "=" * 60, ""]
    lines.append(f"Overall precision : {eval_results['overall_precision']:.1%}  ({hits}/{total} messages)")
    lines.append("")
    lines.append(f"{'Category':<22} {'Precision':>9}")
    lines.append("-" * 33)
    for cat, p in eval_results["per_category_precision"].items():
        lines.append(f"{cat:<22} {p:>9.1%}")
    lines.append("")
    lines.append(f"  {'Conv':>4}  {'Msg':>3}  {'Ground truth':<22} {'Detected':<22} {'Conf':>5}  Hit")
    lines.append("  " + "-" * 70)
    for r in eval_results["per_message"]:
        hit = "✓" if r["hit"] else "✗"
        lines.append(
            f"  {r['conversation_id']:>4}  {r['message_index']:>3}  "
            f"{r['ground_truth']:<22} {r['detected_category']:<22} "
            f"{r['confidence']:>5.2f}  {hit}"
        )
    return "\n".join(lines)


def main():
    if not os.path.exists("conversations.json"):
        print("ERROR: conversations.json not found. Run generate_conversations.py first.")
        return

    with open("conversations.json", encoding="utf-8") as f:
        conversations = json.load(f)

    total_convs = len(conversations)
    total_msgs = sum(
        1 for c in conversations for m in c["messages"]
        if m.get("role") == "guest" and "signal" in m
    )
    print(f"Detecting signals in {total_msgs} guest messages across {total_convs} conversations using {HF_MODEL_ID}…\n")

    all_results = []

    for conv in conversations:
        conv_id = conv["id"]
        messages = conv["messages"]
        msg_index = 0
        context_so_far = []

        for msg in messages:
            context_so_far.append(msg)
            if msg.get("role") != "guest" or "signal" not in msg:
                continue

            msg_index += 1
            ground_truth = msg["signal"]["category"]

            print(f"  conv={conv_id}  msg={msg_index}  gt={ground_truth}")
            print(f"    \"{msg['content'][:80]}{'…' if len(msg['content']) > 80 else ''}\"")

            result = detect_signal_for_message(context_so_far)
            detected = result.get("category", "unknown").strip().lower()
            confidence = result.get("confidence", 0.0)
            reasoning = result.get("reasoning", "")
            hit = detected == ground_truth

            print(f"    reasoning : {reasoning}")
            print(f"    → detected={detected}  confidence={confidence}  {'✓' if hit else '✗'}")

            all_results.append({
                "conversation_id": conv_id,
                "message_index": msg_index,
                "ground_truth": ground_truth,
                "reasoning": reasoning,
                "detected_category": detected,
                "confidence": confidence,
                "hit": hit,
                "message": msg["content"],
            })

    with open("detections.json", "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print("\nSaved detections → detections.json")

    eval_results = evaluate(all_results)
    report = format_report(eval_results)
    print("\n" + report)


if __name__ == "__main__":
    main()
