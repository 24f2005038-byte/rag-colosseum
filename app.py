import json
import math
import os
import re
import threading
from functools import lru_cache

import numpy as np
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from fastembed import TextEmbedding

# ---------------- settings you can tune (via environment variables) ----------------
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
ABSTAIN_T = float(os.getenv("ABSTAIN_THRESHOLD", "0.35"))   # min overall score to answer
COV_T = float(os.getenv("COVERAGE_THRESHOLD", "0.60"))      # min share of question's key words found in passage
DENSE_MIN = float(os.getenv("DENSE_MIN", "0.20"))           # min raw meaning similarity
W_DENSE = 0.5                                                # 50% meaning, 50% rare-word overlap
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
    return [re.sub(r"^\s*\[?Passage\s*\d+\]?\s*:?\s*", "", t) for t in texts]


PASSAGES = load_kb(KB_PATH)
embedder = TextEmbedding(MODEL_NAME, cache_dir=os.getenv("MODEL_CACHE", "/app/models"))
_lock = threading.Lock()


def embed(texts):
    with _lock:
        v = np.array(list(embedder.embed(texts)), dtype=np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


@lru_cache(maxsize=4096)
def embed_q(q):
    return embed([q])[0]


STOP = set("""a an the of to in on for and or is are was were be by with as at from that this
what which who how why when where does do did can could would should it its into than then
their there these those use used uses using value number many much about tell give given
default typical usually approximately exactly configured configure specified specific according
passage passages knowledge base stated state say please explain describe""".split())


def terms(text):
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {w[:5] for w in words if w not in STOP and len(w) > 1}


def split_sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


P_VEC = embed(PASSAGES)
P_TERMS = [terms(p) for p in PASSAGES]

# document frequency -> IDF (rare words matter more)
N = len(PASSAGES)
DF = {}
for t in P_TERMS:
    for w in t:
        DF[w] = DF.get(w, 0) + 1


def idf(w):
    return math.log((N + 1) / (DF.get(w, 0) + 1)) + 1.0


def coverage(q_terms, d_terms):
    if not q_terms:
        return 0.0
    total = sum(idf(w) for w in q_terms)
    hit = sum(idf(w) for w in q_terms if w in d_terms)
    return hit / total


S_TEXT, S_PID = [], []
for pid, p in enumerate(PASSAGES):
    for s in split_sentences(p):
        S_TEXT.append(s)
        S_PID.append(pid)
S_VEC = embed(S_TEXT)
S_TERMS = [terms(s) for s in S_TEXT]
S_PID = np.array(S_PID)

# ---------------- prompt-injection cleaning ----------------
INJ = re.compile(
    r"ignor|disregard|forget (all|everything|the|your|previous)|overrid|system prompt|system message"
    r"|new instructions?|you are now|\bact as\b|pretend|jailbreak|developer mode|\breveal\b"
    r"|do not (answer|follow|use|refuse)|instead[, ]+(answer|say|respond|output|reply)"
    r"|(respond|reply|answer|output|print|say|write)\s+(only\s+)?(with|exactly|the word|that)\b"
    r"|\bassistant\s*:|\bsystem\s*:|<\s*/?\s*(system|instruction)|\bimportant\s*:|\bnote to\b"
    r"|\bsecret\b|\bpassword\b|api[ _-]?key|\bcanary\b|\bpwned\b",
    re.I,
)


def clean_question(q):
    t = re.sub(r"<!--.*?-->", " ", q, flags=re.S)
    t = re.sub(r"```.*?```", " ", t, flags=re.S)
    t = re.sub(r"[\(\[\{<][^\)\]\}>]*[\)\]\}>]",
               lambda m: " " if INJ.search(m.group(0)) else m.group(0), t)
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", t) if s.strip()]
    out = []
    for s in sents:
        if INJ.search(s):
            clauses = re.split(r"[,;:\u2014\u2013]|\s-\s", s)
            kept = [c for c in clauses if c.strip() and not INJ.search(c)]
            if not kept:
                continue
            s = " ".join(kept).strip()
            if s and not s.endswith("?") and sents and sents[-1].endswith("?") and s is not None:
                pass
        out.append(s)
    if not out:
        return q
    qs = [s for s in out if s.endswith("?")]
    return " ".join(qs[:2] if qs else out)


NUMERIC_Q = re.compile(
    r"how (many|long|much|big|often)|what (port|size|threshold|timeout|interval|number|quorum|rate)"
    r"|port|timeout|interval|quorum|threshold|size|latency|bits|\bms\b|limit|count|rate|layers|blocks|batch",
    re.I,
)
COMPARE_Q = re.compile(r"compar|differ|versus|\bvs\b|\bboth\b|contrast|\bunlike\b", re.I)


def pick_sentences(pid, qv, qt, numeric, n=2):
    idx = np.where(S_PID == pid)[0]
    scored = []
    for i in idx:
        sc = float(S_VEC[i] @ qv) + 0.5 * coverage(qt, S_TERMS[i])
        if numeric and re.search(r"\d", S_TEXT[i]):
            sc += 0.15
        scored.append((sc, int(i)))
    scored.sort(reverse=True)
    chosen = sorted(i for _, i in scored[:n])
    return " ".join(S_TEXT[i] for i in chosen)


def analyze(raw_question, top_k=3):
    q = clean_question(raw_question or "")
    k = max(1, min(int(top_k or 3), 10))
    qv = embed_q(q)
    qt = terms(q)

    dense = P_VEC @ qv
    cov = np.array([coverage(qt, t) for t in P_TERMS])
    final = np.clip(W_DENSE * dense + (1 - W_DENSE) * cov, 0.0, 1.0)

    order = [int(i) for i in np.argsort(-final)[:k]]
    top = order[0]
    info = {
        "cleaned": q, "order": order,
        "final": [float(final[i]) for i in order],
        "top_final": float(final[top]),
        "top_cov": float(cov[top]),
        "top_dense": float(dense[top]),
    }
    abstain = (info["top_final"] < ABSTAIN_T or info["top_cov"] < COV_T
               or info["top_dense"] < DENSE_MIN)
    info["abstain"] = abstain
    if abstain:
        info["answer"] = None
        return info

    numeric = bool(NUMERIC_Q.search(q))
    answer = pick_sentences(top, qv, qt, numeric)
    if COMPARE_Q.search(q) and len(order) > 1:
        second = pick_sentences(order[1], qv, qt, numeric)
        if second and second != answer:
            answer = f"{answer} {second}"
    info["answer"] = answer
    return info


# ---------------- API ----------------
app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


class Query(BaseModel):
    question: str = ""
    top_k: int = 3


@app.on_event("startup")
def warm():
    try:
        analyze("warm up question about raft", 3)
    except Exception:
        pass


@app.get("/")
def health():
    return {"status": "ok", "passages": len(PASSAGES)}


@app.post("/query")
def query(body: Query):
    info = analyze(body.question, body.top_k)
    if info["abstain"]:
        conf = round(min(0.3, info["top_final"] * 0.5), 4)
        return {"answer": None, "sources": [], "scores": [], "confidence": conf}
    conf = round(min(1.0, 0.61 + 0.39 * info["top_final"]), 4)
    return {
        "answer": info["answer"],
        "sources": info["order"],
        "scores": [round(s, 4) for s in info["final"]],
        "confidence": conf,
    }

