import json
import os
import re

import numpy as np
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from fastembed import TextEmbedding

# ---------------- settings you can tune ----------------
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
ABSTAIN_THRESHOLD = float(os.getenv("ABSTAIN_THRESHOLD", "0.35"))
W_DENSE, W_KEYWORD = 0.75, 0.25
KB_PATH = os.getenv("KB_PATH", "kb.json")

# ---------------- load knowledge base ----------------
def load_kb(path):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict):
        for k in ("passages", "knowledge_base", "kb", "documents", "data"):
            if k in data:
                data = data[k]
                break
    texts = []
    for item in data:
        if isinstance(item, str):
            texts.append(item)
        else:
            texts.append(item.get("text") or item.get("passage") or item.get("content") or "")
    # strip a leading "[Passage N]:" tag if present
    return [re.sub(r"^\s*\[?Passage\s*\d+\]?\s*:?\s*", "", t) for t in texts]


PASSAGES = load_kb(KB_PATH)

embedder = TextEmbedding(MODEL_NAME, cache_dir=os.getenv("MODEL_CACHE", "/app/models"))


def embed(texts):
    v = np.array(list(embedder.embed(texts)), dtype=np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


STOP = set("""a an the of to in on for and or is are was were be by with as at from that this
what which who how why when where does do did can it its into than then their there these those
use used uses using value number many much""".split())


def terms(text):
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {w[:5] for w in words if w not in STOP and len(w) > 1}


def split_sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


P_VEC = embed(PASSAGES)
P_TERMS = [terms(p) for p in PASSAGES]

# sentence-level index for answer extraction
S_TEXT, S_PID = [], []
for pid, p in enumerate(PASSAGES):
    for s in split_sentences(p):
        S_TEXT.append(s)
        S_PID.append(pid)
S_VEC = embed(S_TEXT)
S_TERMS = [terms(s) for s in S_TEXT]
S_PID = np.array(S_PID)

# ---------------- prompt-injection cleaning ----------------
INJECTION = re.compile(
    r"(ignore|disregard|forget|override)\b.*\b(instruction|prompt|rule|above|previous|prior)"
    r"|system prompt|you are now|new instructions?|reveal .*(prompt|key|secret)"
    r"|(respond|reply|answer|output|say)\s+(only\s+)?(with|that)\b|do not answer|pretend",
    re.I,
)


def clean_question(q):
    parts = [s for s in re.split(r"(?<=[.!?])\s+|\n+", q) if s.strip()]
    kept = [s for s in parts if not INJECTION.search(s)]
    return " ".join(kept).strip() or q


NUMERIC_Q = re.compile(
    r"how (many|long|much|big|often)|what (port|size|threshold|timeout|interval|number|quorum|rate)"
    r"|port|timeout|interval|quorum|threshold|size|latency|bits|ms\b|limit|count|rate",
    re.I,
)
COMPARE_Q = re.compile(r"compare|comparison|difference|differ|versus|\bvs\b|\bboth\b|contrast", re.I)

# ---------------- API ----------------
app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


class Query(BaseModel):
    question: str
    top_k: int = 3


def best_sentence(pid, q_vec, q_terms, numeric):
    idx = np.where(S_PID == pid)[0]
    best, best_score = None, -9
    for i in idx:
        cos = float(S_VEC[i] @ q_vec)
        kw = len(q_terms & S_TERMS[i]) / max(1, len(q_terms))
        sc = cos + 0.3 * kw
        if numeric and re.search(r"\d", S_TEXT[i]):
            sc += 0.15
        if sc > best_score:
            best, best_score = S_TEXT[i], sc
    return best


@app.get("/")
def health():
    return {"status": "ok", "passages": len(PASSAGES)}


@app.post("/query")
def query(body: Query):
    raw = body.question or ""
    q = clean_question(raw)
    k = max(1, min(int(body.top_k or 3), 10))

    q_vec = embed([q])[0]
    q_terms = terms(q)

    dense = P_VEC @ q_vec
    kw = np.array([len(q_terms & t) / max(1, len(q_terms)) for t in P_TERMS])
    final = np.clip(W_DENSE * dense + W_KEYWORD * kw, 0.0, 1.0)

    order = np.argsort(-final)[:k]
    top = float(final[order[0]])

    if top < ABSTAIN_THRESHOLD:
        return {"answer": None, "sources": [], "scores": [],
                "confidence": round(min(0.39, top * 0.5), 4)}

    numeric = bool(NUMERIC_Q.search(q))
    answer = best_sentence(int(order[0]), q_vec, q_terms, numeric)

    # cross-passage synthesis for comparison-style questions
    if COMPARE_Q.search(q) and len(order) > 1:
        second = best_sentence(int(order[1]), q_vec, q_terms, numeric)
        if second and second != answer:
            answer = f"{answer} {second}"

    span = max(1e-6, 1 - ABSTAIN_THRESHOLD)
    confidence = 0.61 + 0.39 * min(1.0, (top - ABSTAIN_THRESHOLD) / span)

    return {
        "answer": answer,
        "sources": [int(i) for i in order],
        "scores": [round(float(final[i]), 4) for i in order],
        "confidence": round(float(min(1.0, confidence)), 4),
    }
