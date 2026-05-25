import json
import uuid
import chromadb
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
from openai import OpenAI
from config import HF_TOKEN, HF_BASE_URL, HF_MODEL_ID

db = chromadb.PersistentClient(path="./memory_db")
col = db.get_or_create_collection("guest_memories", embedding_function=DefaultEmbeddingFunction())
llm = OpenAI(api_key=HF_TOKEN, base_url=HF_BASE_URL)


def recall(guest_id, query, n=4):
    try:
        res = col.query(query_texts=[query], n_results=n, where={"guest_id": guest_id})
        return res["documents"][0] if res["documents"] else []
    except Exception:
        return []


def save(guest_id, fact, session_id=""):
    col.add(
        documents=[fact],
        metadatas=[{"guest_id": guest_id, "session_id": session_id}],
        ids=[str(uuid.uuid4())],
    )


def extract_and_save(guest_id, conversation, session_id):
    convo = "\n".join(f"{m['role'].capitalize()}: {m['content']}" for m in conversation)
    try:
        resp = llm.chat.completions.create(
            model=HF_MODEL_ID,
            messages=[
                {"role": "system", "content": (
                    "Extract 3-6 memorable facts about this guest — "
                    "dining preferences, complaints, special occasions, spending, loyalty. "
                    'Return ONLY a JSON array like ["Loves steak", "Celebrating anniversary"]. No prose.'
                )},
                {"role": "user", "content": convo},
            ],
            max_tokens=200,
            temperature=0.2,
        )
        raw = resp.choices[0].message.content.strip()
        facts = json.loads(raw[raw.find("[") : raw.rfind("]") + 1])
    except Exception as e:
        print(f"  [memory: extraction failed — {e}]")
        return

    count = 0
    for fact in facts:
        if isinstance(fact, str) and fact.strip():
            save(guest_id, fact.strip(), session_id)
            count += 1
    print(f"  [memory: stored {count} facts for '{guest_id}']")
