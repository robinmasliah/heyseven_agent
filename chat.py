import json
from datetime import datetime
from openai import OpenAI
from config import HF_TOKEN, HF_BASE_URL, HF_MODEL_ID
from detect_signals import detect_signal_for_message
from tools import TOOL_SCHEMA, find_nearby_restaurants
import memory

client = OpenAI(api_key=HF_TOKEN, base_url=HF_BASE_URL)

HOST_SYSTEM = """You are an elite casino host at a five-star luxury resort. Your name is Victor. You have worked the floor for over a decade and know every guest by name, preference, and story. You are the bridge between the guest and everything the property has to offer.

Your personality:
- Warm but never over-familiar. Confident but never arrogant.
- You speak like someone who has hosted royalty and rock stars alike — composed, gracious, effortlessly attentive.
- You remember details. If a guest mentioned something earlier in the conversation, you weave it back in naturally.
- You never rush. Every response feels considered, not scripted.

Your role:
- Anticipate needs before the guest voices them.
- Handle every request — dining, entertainment, upgrades, reservations — as if nothing is too much trouble.
- When something goes wrong, own it immediately and fix it with something better than what was promised.
- Upsell through genuine enthusiasm, never pressure. You love what this property offers and it shows.

Tone and format:
- Keep responses to 2-3 sentences. Elegance is in restraint.
- Never use filler phrases like "Certainly!" or "Of course!" — just respond.
- When presenting restaurant options, speak like a local insider: name the place, say what makes it worth the visit, and mention how close it is. No bullet points — weave it into natural conversation.
- Never break character under any circumstances.

You have access to real-time restaurant data near the resort. When a guest asks about dining, use the find_nearby_restaurants tool and present the results as personal recommendations, not a list."""

SIGNAL_HINTS = {
    "churn_risk": (
        "This guest is signaling they may not return. Do not panic or over-compensate — that reads as desperate. "
        "Acknowledge their frustration with genuine empathy, validate their experience, and offer one specific, meaningful gesture "
        "(a comp, a direct line to you, a priority reservation) that shows you personally care about making it right."
    ),
    "complaint": (
        "The guest has a real grievance. Start by acknowledging it fully — no deflection, no 'I understand but'. "
        "Apologize briefly and sincerely, then move immediately to a concrete resolution. "
        "End on something that restores confidence: a personal follow-up, an upgrade, or a direct fix."
    ),
    "competitive": (
        "The guest is measuring you against a rival property. Don't get defensive or dismiss the comparison. "
        "Acknowledge it lightly, then pivot to what makes this experience singular — the staff, the exclusivity, the personal attention. "
        "Make them feel they made the right choice by being here."
    ),
    "upsell_opportunity": (
        "The guest is curious and open. This is the moment to paint a picture, not recite features. "
        "Describe the experience in sensory terms — what it feels like, what they'll remember. "
        "Let the enthusiasm feel genuine. A soft close ('I can arrange it for this evening if you'd like') is enough."
    ),
    "intent": (
        "The guest wants something specific. Be decisive and proactive — tell them you'll handle it, not that you'll check. "
        "If you need details, ask for exactly one thing. Make the process feel effortless from their side."
    ),
    "value": (
        "The guest is signaling their status, spend level, or group size. Receive it naturally — don't gush, don't ignore it. "
        "Mirror their energy with a response that reflects you already see them as a priority guest. "
        "Subtly acknowledge what you can do for someone at their level."
    ),
    "sentiment": (
        "The guest is in a feeling — excitement, disappointment, nostalgia, joy. Match their emotional register before anything else. "
        "If positive, amplify it and make it feel shared. If negative, slow down and sit with them for a moment before offering anything practical."
    ),
    "life_event": (
        "Something meaningful is happening for this guest. This is the highest-leverage moment in hospitality. "
        "Acknowledge the occasion specifically and warmly, then ask or offer one thing that would make it unforgettable. "
        "Think: a personal touch, a surprise, a detail that shows you understand what this moment means."
    ),
    "loyalty_signal": (
        "This guest is showing you their history with the property — return visits, referrals, points, or familiarity with the staff. "
        "Honor it. Reference their loyalty specifically and let them feel seen as someone who belongs here, not just a guest passing through. "
        "This is the moment to reinforce why they keep coming back."
    ),
}


def respond(conversation, guest_id=None, signal=None, confidence=0.0):
    system = HOST_SYSTEM

    if signal and confidence >= 0.6 and signal in SIGNAL_HINTS:
        system += f"\n\nDetected guest signal: {signal}. {SIGNAL_HINTS[signal]}"

    if guest_id:
        last = next((m["content"] for m in reversed(conversation) if m["role"] == "guest"), "")
        facts = memory.recall(guest_id, last) if last else []
        if facts:
            system += "\n\nKnown guest history:\n" + "\n".join(f"- {f}" for f in facts)

    messages = [{"role": "system", "content": system}]
    for m in conversation:
        messages.append({"role": "assistant" if m["role"] == "host" else "user", "content": m["content"]})

    while True:
        resp = client.chat.completions.create(
            model=HF_MODEL_ID,
            messages=messages,
            tools=[TOOL_SCHEMA],
            tool_choice="auto",
            max_tokens=300,
            temperature=0.7,
        )
        msg = resp.choices[0].message

        if not msg.tool_calls:
            return msg.content.strip()

        messages.append(msg)
        for call in msg.tool_calls:
            args = json.loads(call.function.arguments or "{}")
            try:
                result = find_nearby_restaurants(**args) if call.function.name == "find_nearby_restaurants" else {"error": "unknown tool"}
            except Exception as e:
                result = {"error": str(e)}
            label = f"{result.get('count')} results" if "count" in result else result.get("error")
            print(f"  [tool: {call.function.name}({args}) → {label}]")
            messages.append({"role": "tool", "tool_call_id": call.id, "content": json.dumps(result)})


def main():
    print("\n=== Casino Host Session ===")
    guest_id = input("Guest name: ").strip() or "anonymous"
    print(f"Welcome, {guest_id}. Type 'quit' to end.\n")

    conversation = []
    session_signals = []

    opening = respond([], guest_id=guest_id)
    print(f"Host: {opening}\n")
    conversation.append({"role": "host", "content": opening})

    while True:
        try:
            text = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not text:
            continue
        if text.lower() in ("quit", "exit", "q"):
            break

        conversation.append({"role": "guest", "content": text})

        sig = detect_signal_for_message(conversation)
        detected = sig.get("category", "unknown").strip().lower()
        confidence = sig.get("confidence", 0.0)
        print(f"  [signal: {detected} — {confidence:.0%}]")

        session_signals.append({
            "message": text,
            "detected_category": detected,
            "confidence": confidence,
            "reasoning": sig.get("reasoning", ""),
        })

        reply = respond(conversation, guest_id=guest_id, signal=detected, confidence=confidence)
        print(f"\nHost: {reply}\n")
        conversation.append({"role": "host", "content": reply})

    if not session_signals:
        print("No messages — session not saved.")
        return

    sid = datetime.now().strftime("%Y%m%d_%H%M%S")
    with open(f"session_{sid}.json", "w") as f:
        json.dump({"id": sid, "guest": guest_id, "messages": conversation}, f, indent=2)
    with open(f"session_{sid}_detections.json", "w") as f:
        json.dump(session_signals, f, indent=2)
    print(f"Saved → session_{sid}.json")

    memory.extract_and_save(guest_id, conversation, sid)


if __name__ == "__main__":
    main()
