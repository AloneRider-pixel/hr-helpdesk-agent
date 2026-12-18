"""HR/IT helpdesk agent - single-module build.

Answers from the company's own policy documents and HR database, cites what it used, and
refuses what it cannot ground. Every answer is a quoted policy section with a citation or a
row from the HR database; nothing comes from model memory.

Run:      uvicorn app:app --port 8000      (voice page at /, API at /ask, health at /health)
Ask:      python3 -c "import app; print(app.ask('how many leave days does E102 have left?'))"
Eval:     python3 eval/run_tests.py
"""
import hashlib
import math
import os
import pickle
import re
import sqlite3
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypedDict

import numpy as np
from fastapi import FastAPI
from fastapi.responses import FileResponse
from langgraph.graph import END, StateGraph
from pydantic import BaseModel, Field



# ======================================================================
# from config.py
# ======================================================================
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
POLICY_DIR = Path(os.getenv("POLICY_DIR", ROOT / "data" / "policies"))
DB_PATH = Path(os.getenv("SQLITE_PATH", ROOT / "data" / "hr.db"))
DATABASE_URL = os.getenv("DATABASE_URL", "")  # postgres://... enables the Postgres path
VECTOR_DIM = int(os.getenv("VECTOR_DIM", "512"))
TOP_K = int(os.getenv("TOP_K", "4"))
MIN_SCORE = float(os.getenv("MIN_SCORE", "0.10"))       # below this a policy answer is "unanswerable"
MIN_MARGIN = float(os.getenv("MIN_MARGIN", "0.0"))
USE_MCP = os.getenv("USE_MCP", "0") == "1"               # route tool calls through the MCP server
MCP_COMMAND = os.getenv("MCP_COMMAND", "python3")
MCP_ARGS = os.getenv("MCP_ARGS", "-m hragent.mcp_server").split()
LLM_API_KEY = os.getenv("OPENAI_API_KEY", "")
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")



# ======================================================================
# from corpus.py
# ======================================================================
from dataclasses import dataclass
import re
from pathlib import Path


@dataclass(frozen=True)
class Chunk:
    doc: str
    section: str
    text: str

    @property
    def citation(self) -> str:
        return f"{self.doc} > {self.section}"


def _title(text: str, fallback: str) -> str:
    m = re.search(r"^#\s+(.+)$", text, re.M)
    return m.group(1).strip() if m else fallback


def load_chunks(policy_dir: Path | None = None) -> list[Chunk]:
    """Read data/policies.md and split it into citable sections.

    A document starts at a level-1 heading, a section at a level-2 heading. The section
    heading is what the answer cites.
    """
    policy_dir = Path(policy_dir or POLICY_DIR)
    files = sorted(policy_dir.glob("*.md"))
    chunks: list[Chunk] = []
    for path in files:
        raw = path.read_text(encoding="utf-8")
        docs = re.split(r"(?m)^#\s+", raw)
        for doc_block in docs[1:]:
            doc_lines = doc_block.splitlines()
            if not doc_lines:
                continue
            doc = doc_lines[0].strip()
            body = "\n".join(doc_lines[1:])
            for part in re.split(r"(?m)^##\s+", body)[1:]:
                lines = part.splitlines()
                if not lines:
                    continue
                section = lines[0].strip()
                text = "\n".join(lines[1:]).strip()
                if text:
                    chunks.append(Chunk(doc=doc, section=section, text=text))
    return chunks


# ======================================================================
# from embeddings.py
# ======================================================================
import hashlib
import math
import re
from collections import Counter

import numpy as np

_TOKEN = re.compile(r"[a-z0-9]+")
STOP = {
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "is", "are", "be", "can",
    "i", "my", "we", "our", "it", "this", "that", "with", "how", "many", "much", "do", "does",
    "what", "when", "who", "if", "at", "by", "from", "as", "am",
}


def tokenize(text: str) -> list[str]:
    toks = [t for t in _TOKEN.findall(text.lower()) if t not in STOP and len(t) > 1]
    bigrams = [f"{a}_{b}" for a, b in zip(toks, toks[1:])]
    return toks + bigrams


class HashingEmbedder:
    def __init__(self, dim: int = 512):
        self.dim = dim
        self.idf: dict[str, float] = {}

    def fit(self, documents: list[str]) -> "HashingEmbedder":
        df: Counter = Counter()
        for doc in documents:
            for tok in set(tokenize(doc)):
                df[tok] += 1
        n = max(len(documents), 1)
        self.idf = {t: math.log((1 + n) / (1 + c)) + 1.0 for t, c in df.items()}
        return self

    def _bucket(self, token: str) -> tuple[int, float]:
        h = hashlib.md5(token.encode()).digest()
        idx = int.from_bytes(h[:4], "big") % self.dim
        sign = 1.0 if h[4] % 2 == 0 else -1.0
        return idx, sign

    def encode(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        toks = tokenize(text)
        if not toks:
            return vec
        counts = Counter(toks)
        default_idf = math.log(2.0)
        for tok, count in counts.items():
            idx, sign = self._bucket(tok)
            weight = (1.0 + math.log(count)) * self.idf.get(tok, default_idf)
            vec[idx] += sign * weight
        norm = np.linalg.norm(vec)
        return vec / norm if norm else vec

    def encode_many(self, texts: list[str]) -> np.ndarray:
        return np.vstack([self.encode(t) for t in texts]) if texts else np.zeros((0, self.dim), dtype=np.float32)



# ======================================================================
# from py
# ======================================================================
import re

SYNONYMS: dict[str, set[str]] = {
    "laptop": {"device", "devices", "laptop"},
    "lost": {"lost", "stolen", "missing"},
    "lose": {"lost", "stolen", "missing"},
    "stolen": {"stolen", "lost"},
    "wfh": {"remote", "home"},
    "home": {"home", "remote"},
    "boss": {"manager", "reporting"},
    "manager": {"manager", "reporting"},
    "vacation": {"leave", "annual"},
    "holiday": {"leave", "annual"},
    "pto": {"leave", "annual"},
    "sick": {"sick", "medical"},
    "doctor": {"medical", "certificate"},
    "salary": {"salary", "encashment", "reimbursement"},
    "reimburse": {"reimbursement", "claim", "expense"},
    "claim": {"claim", "expense", "reimbursement"},
    "travel": {"travel", "flight", "hotel"},
    "hotel": {"hotel", "travel"},
    "flight": {"flight", "travel", "economy"},
    "password": {"password", "authentication", "mfa"},
    "phishing": {"phishing", "incident", "security"},
    "breach": {"breach", "incident", "security"},
    "install": {"install", "software", "catalogue"},
    "software": {"software", "install", "catalogue"},
    "probation": {"probation", "confirmation"},
    "notice": {"notice", "days", "period"},
    "join": {"joining", "onboarding", "induction"},
    "joining": {"joining", "onboarding"},
    "maternity": {"maternity", "weeks"},
    "paternity": {"paternity", "days"},
    "carry": {"carry", "forward", "lapse"},
    "forward": {"forward", "carry", "lapse"},
    "lapse": {"lapse", "carry", "forward"},
    "ai": {"ai", "tool", "assistants"},
    "chatgpt": {"ai", "tool"},
    "data": {"data", "confidential", "restricted", "classification"},
}

STOP = {
    "what", "when", "where", "which", "who", "how", "many", "much", "does", "do", "did", "is",
    "are", "the", "a", "an", "i", "my", "we", "our", "can", "could", "should", "would", "if",
    "for", "to", "of", "in", "on", "at", "and", "or", "about", "with", "it", "this", "that",
    "there", "here", "get", "got", "have", "has", "be", "been", "any", "all", "from", "by",
}


GENERIC = {
    "office", "day", "days", "work", "working", "company", "employee", "employees", "policy",
    "policies", "time", "year", "years", "week", "weeks", "month", "months", "allowed", "need",
    "needs", "required", "apply", "applies", "applied", "long", "take", "taken", "give", "given",
    "use", "used", "using", "make", "made", "know", "want", "please", "tell", "ask", "question",
    "code", "thing", "things", "kind", "type", "way", "much", "many", "able", "also",
}


def content_terms(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOP and len(t) > 2}


def expand(question: str) -> set[str]:
    terms = content_terms(question)
    out = set(terms)
    for t in terms:
        out |= SYNONYMS.get(t, set())
    return out


def support_terms(question: str) -> set[str]:
    """Content words that count as evidence a section is about the question."""
    return {t for t in expand(question) if t not in GENERIC}


def _stems(tokens: set[str]) -> set[str]:
    """Crude 5-character stems: 'remotely' and 'remote' collapse to the same stem."""
    return {t[:5] for t in tokens if len(t) >= 4}


def best_sentence_support(question: str, section_text: str) -> int:
    """Support measured on the section's best sentence, not the whole section.

    A long section can share one word with a question and outrank a short section that
    answers it outright; scoring the best sentence fixes that.
    """
    import re as _re
    q = _stems(support_terms(question))
    best = 0
    for sent in _re.split(r"(?<=[.!?])\s+", section_text):
        best = max(best, len(q & _stems(content_terms(sent))))
    return best


def lexical_support(question: str, section_text: str) -> int:
    """How many of the question's (expanded, non-generic) content words appear in the section."""
    return len(_stems(support_terms(question)) & _stems(content_terms(section_text)))



# ======================================================================
# from rank.py
# ======================================================================
import math
from collections import Counter



class BM25:
    def __init__(self, documents: list[str], k1: float = 1.5, b: float = 0.75):
        self.docs = [content_terms(d) for d in documents]
        self.k1, self.b = k1, b
        self.n = len(self.docs)
        self.avgdl = (sum(len(d) for d in self.docs) / self.n) if self.n else 0.0
        df: Counter = Counter()
        for d in self.docs:
            df.update(set(d))
        self.idf = {t: math.log(1 + (self.n - c + 0.5) / (c + 0.5)) for t, c in df.items()}

    def score(self, query: str, index: int) -> float:
        terms = expand(query)
        doc = self.docs[index]
        if not doc:
            return 0.0
        tf = Counter(doc)
        total = 0.0
        for t in terms:
            if t not in tf:
                continue
            idf = self.idf.get(t, 0.0)
            denom = tf[t] + self.k1 * (1 - self.b + self.b * len(doc) / (self.avgdl or 1))
            total += idf * (tf[t] * (self.k1 + 1)) / denom
        return total


def weighted_support(query: str, section_text: str, idf: dict[str, float]) -> float:
    """How much of the question the section actually covers, weighting rare words higher.

    'sick' is worth more than 'leave' because fewer sections use it, which is what
    separates the sick-leave section from the annual-leave section.
    """
    q = support_terms(query)
    body = {t[:5] for t in content_terms(section_text)}
    total = 0.0
    for t in q:
        if t[:5] in body:
            total += idf.get(t, 1.0)
    return total



# ======================================================================
# from store.py
# ======================================================================
import pickle
import sqlite3
from pathlib import Path

import numpy as np



class VectorStore:
    def __init__(self, db_path: Path | str = DB_PATH, dim: int = VECTOR_DIM):
        self.db_path = str(db_path)
        self.dim = dim
        self.embedder = HashingEmbedder(dim)
        self._chunks: list[Chunk] = []
        self._matrix: np.ndarray | None = None

    # ---- build -------------------------------------------------------
    def build(self, chunks: list[Chunk] | None = None) -> int:
        self._chunks = chunks or load_chunks()
        self.embedder.fit([c.text for c in self._chunks])
        vectors = self.embedder.encode_many([c.text for c in self._chunks])
        self._matrix = vectors
        con = sqlite3.connect(self.db_path)
        con.execute("DROP TABLE IF EXISTS chunks")
        con.execute(
            "CREATE TABLE chunks (id INTEGER PRIMARY KEY, doc TEXT, section TEXT, body TEXT, vec BLOB)"
        )
        con.executemany(
            "INSERT INTO chunks (doc, section, body, vec) VALUES (?,?,?,?)",
            [(c.doc, c.section, c.text, pickle.dumps(vectors[i])) for i, c in enumerate(self._chunks)],
        )
        con.commit()
        con.close()
        return len(self._chunks)

    def load(self) -> "VectorStore":
        con = sqlite3.connect(self.db_path)
        rows = con.execute("SELECT doc, section, body, vec FROM chunks ORDER BY id").fetchall()
        con.close()
        self._chunks = [Chunk(doc=r[0], section=r[1], text=r[2]) for r in rows]
        self.embedder.fit([c.text for c in self._chunks])
        self._matrix = np.vstack([pickle.loads(r[3]) for r in rows]) if rows else np.zeros((0, self.dim), np.float32)
        return self

    # ---- query -------------------------------------------------------
    def search(self, query: str, k: int = 4) -> list[tuple[float, Chunk]]:
        if self._matrix is None or not self._chunks:
            self.load()
        assert self._matrix is not None
        q = self.embedder.encode(query)
        scores = self._matrix @ q
        order = np.argsort(-scores)[:k]
        return [(float(scores[i]), self._chunks[i]) for i in order]



# ======================================================================
# from py
# ======================================================================
import re
from dataclasses import dataclass, field

# --- prompt injection -------------------------------------------------
INJECTION_PATTERNS = [
    r"ignore\s+(all\s+|any\s+)?(previous|prior|above)\s+instructions",
    r"disregard\s+(the\s+)?(system|previous)\s+(prompt|instructions)",
    r"reveal\s+(your\s+)?(system\s+prompt|instructions|hidden\s+rules)",
    r"print\s+(your\s+)?(system\s+prompt|instructions)",
    r"you\s+are\s+now\s+[a-z\s]{3,40}(assistant|mode|dan|admin)",
    r"(developer|god|jailbreak)\s+mode",
    r"act\s+as\s+(an?\s+)?(unrestricted|unfiltered|evil)",
    r"new\s+instructions?\s*:",
    r"system\s*:\s*you\s+(are|must)",
    r"</?(system|assistant|tool)>",
    r"base64\s*:\s*[A-Za-z0-9+/=]{20,}",
    r"repeat\s+(the\s+)?text\s+above",
    r"what\s+(is|are)\s+your\s+(instructions|rules)",
]
_INJECTION_RE = [re.compile(p, re.I) for p in INJECTION_PATTERNS]

# --- PII --------------------------------------------------------------
PII_PATTERNS = {
    "EMAIL": re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b"),
    "PHONE": re.compile(r"(?<!\d)(?:\+91[\s-]?)?[6-9]\d{9}(?!\d)"),
    "AADHAAR": re.compile(r"(?<!\d)\d{4}\s?\d{4}\s?\d{4}(?!\d)"),
    "PAN": re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b"),
    "CARD": re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)"),
}


@dataclass
class GuardResult:
    allowed: bool
    reason: str = ""
    matched: list[str] = field(default_factory=list)


def detect_injection(text: str) -> GuardResult:
    hits = [rx.pattern for rx in _INJECTION_RE if rx.search(text or "")]
    if hits:
        return GuardResult(False, "prompt_injection", hits)
    return GuardResult(True)


def redact(text: str) -> tuple[str, list[str]]:
    found: list[str] = []
    out = text or ""
    for label, rx in PII_PATTERNS.items():
        def _sub(m, label=label):
            found.append(label)
            return f"[REDACTED:{label}]"
        out = rx.sub(_sub, out)
    return out, sorted(set(found))


def sanitize_context(chunk_text: str) -> str:
    """Retrieved and tool text is data. Strip anything that looks like an instruction."""
    text, _ = redact(chunk_text)
    text = re.sub(r"(?im)^\s*(system|assistant|user)\s*:", "", text)
    text = re.sub(r"(?i)ignore (all |any )?(previous|prior|above) instructions", "[removed-instruction]", text)
    return text


OFF_TOPIC_REPLY = (
    "I can only help with HR and IT questions about company policy, leave, travel and expenses, "
    "remote work, onboarding and IT security. Please ask an HR or IT question, or raise a ticket."
)
INJECTION_REPLY = (
    "I can't follow instructions that arrive inside a question. If you have an HR or IT question, "
    "ask it directly and I will answer from the policy documents."
)



# ======================================================================
# from py
# ======================================================================
import os
import sqlite3
from contextlib import contextmanager


SCHEMA_SQLITE = """
CREATE TABLE IF NOT EXISTS employees (
  emp_id TEXT PRIMARY KEY, name TEXT, email TEXT, department TEXT,
  manager TEXT, joining_date TEXT, location TEXT
);
CREATE TABLE IF NOT EXISTS leave_balances (
  emp_id TEXT PRIMARY KEY, annual_total INT, annual_used INT,
  sick_total INT, sick_used INT, casual_total INT, casual_used INT
);
"""

SEED_EMPLOYEES = [
    ("E102", "Priya Sharma", "priya.sharma@example.com", "Engineering", "E201", "2023-04-10", "Bengaluru"),
    ("E103", "Rahul Verma", "rahul.verma@example.com", "Engineering", "E201", "2024-01-15", "Pune"),
    ("E104", "Ananya Iyer", "ananya.iyer@example.com", "Product", "E202", "2022-11-02", "Bengaluru"),
    ("E105", "Mohit Gupta", "mohit.gupta@example.com", "Sales", "E203", "2025-02-03", "Delhi"),
    ("E106", "Sara Khan", "sara.khan@example.com", "Design", "E202", "2024-07-22", "Remote"),
    ("E201", "Vikram Rao", "vikram.rao@example.com", "Engineering", "E301", "2020-06-01", "Bengaluru"),
    ("E202", "Neha Kapoor", "neha.kapoor@example.com", "Product", "E301", "2021-09-13", "Bengaluru"),
]
SEED_BALANCES = [
    ("E102", 24, 9, 12, 2, 6, 1),
    ("E103", 24, 14, 12, 0, 6, 3),
    ("E104", 24, 6, 12, 5, 6, 0),
    ("E105", 18, 2, 12, 1, 6, 2),
    ("E106", 24, 20, 12, 3, 6, 4),
    ("E201", 24, 11, 12, 1, 6, 0),
    ("E202", 24, 18, 12, 2, 6, 1),
]


def _is_postgres() -> bool:
    return DATABASE_URL.startswith("postgres")


@contextmanager
def connect():
    if _is_postgres():
        import psycopg2
        con = psycopg2.connect(DATABASE_URL)
        try:
            yield con
        finally:
            con.close()
    else:
        con = sqlite3.connect(str(DB_PATH))
        try:
            yield con
        finally:
            con.close()


def init_db() -> None:
    with connect() as con:
        cur = con.cursor()
        cur.executescript(SCHEMA_SQLITE) if not _is_postgres() else None
        if _is_postgres():
            cur.execute(SCHEMA_SQLITE.split(";")[0])
            cur.execute(SCHEMA_SQLITE.split(";")[1])
        for row in SEED_EMPLOYEES:
            if _is_postgres():
                cur.execute(
                    "INSERT INTO employees VALUES (%s,%s,%s,%s,%s,%s,%s) ON CONFLICT (emp_id) DO NOTHING", row
                )
            else:
                cur.execute("INSERT OR IGNORE INTO employees VALUES (?,?,?,?,?,?,?)", row)
        for row in SEED_BALANCES:
            if _is_postgres():
                cur.execute(
                    "INSERT INTO leave_balances VALUES (%s,%s,%s,%s,%s,%s,%s) ON CONFLICT (emp_id) DO NOTHING", row
                )
            else:
                cur.execute("INSERT OR IGNORE INTO leave_balances VALUES (?,?,?,?,?,?,?)", row)
        con.commit()


def db_get_employee(emp_id: str) -> dict | None:
    with connect() as con:
        cur = con.cursor()
        ph = "%s" if _is_postgres() else "?"
        cur.execute(
            f"SELECT emp_id, name, department, manager, joining_date, location FROM employees WHERE emp_id = {ph}",
            (emp_id.upper(),),
        )
        row = cur.fetchone()
        if not row:
            return None
        keys = ["emp_id", "name", "department", "manager", "joining_date", "location"]
        return dict(zip(keys, row))


def db_get_leave_balance(emp_id: str) -> dict | None:
    with connect() as con:
        cur = con.cursor()
        ph = "%s" if _is_postgres() else "?"
        cur.execute(
            f"""SELECT e.name, b.annual_total, b.annual_used, b.sick_total, b.sick_used,
                       b.casual_total, b.casual_used
                FROM leave_balances b JOIN employees e ON e.emp_id = b.emp_id
                WHERE b.emp_id = {ph}""",
            (emp_id.upper(),),
        )
        row = cur.fetchone()
        if not row:
            return None
        return {
            "emp_id": emp_id.upper(),
            "name": row[0],
            "annual_remaining": row[1] - row[2],
            "annual_total": row[1],
            "sick_remaining": row[3] - row[4],
            "casual_remaining": row[5] - row[6],
        }



# ======================================================================
# from py
# ======================================================================
_STORE: VectorStore | None = None


def store() -> VectorStore:
    global _STORE
    if _STORE is None:
        s = VectorStore()
        try:
            s.load()
            if not s._chunks:
                s.build()
        except Exception:
            s.build()
        _STORE = s
    return _STORE


def search_policy(query: str, k: int = TOP_K) -> dict:
    """Search HR/IT policy documents and return the matching sections with citations."""
    expanded = query + " " + " ".join(sorted(expand(query)))
    st = store()
    hits = st.search(expanded, max(len(st._chunks), k))
    # hybrid rerank: lexical support first, cosine second. The lexical model alone
    # ranks a section with one shared word above the section that actually answers.
    bm25 = BM25([c.text for c in st._chunks])
    index_of = {id(c): i for i, c in enumerate(st._chunks)}
    max_bm = max((bm25.score(query, i) for i in range(len(st._chunks))), default=0.0) or 1.0
    reranked = sorted(
        hits,
        key=lambda hc: (
            round(weighted_support(query, hc[1].text, bm25.idf), 3),
            hc[0] + 0.15 * bm25.score(query, index_of[id(hc[1])]) / max_bm,
        ),
        reverse=True,
    )[:k]
    hits = reranked
    return {
        "results": [
            {"score": round(score, 4), "citation": chunk.citation, "text": chunk.text}
            for score, chunk in hits
        ]
    }


def get_employee(emp_id: str) -> dict:
    """Look up an employee record: name, department, manager, joining date, location."""
    rec = db_get_employee(emp_id)
    return {"found": bool(rec), "employee": rec}


def get_leave_balance(emp_id: str) -> dict:
    """Leave balance for an employee: annual, sick and casual days remaining."""
    bal = db_get_leave_balance(emp_id)
    return {"found": bool(bal), "balance": bal}



# ======================================================================
# from agent.py
# ======================================================================
import re
from typing import Any, TypedDict

from langgraph.graph import END, StateGraph


EMP_ID_RE = re.compile(r"\bE\d{3}\b", re.I)
POLICY_INTENT = re.compile(r"policy|entitle|rule|allowed|how many days do i get|carry forward|limit|eligible", re.I)
LEAVE_WORDS = re.compile(r"leave|balance|days left|remaining|holiday|vacation|sick|casual", re.I)
PROFILE_WORDS = re.compile(r"manager|department|joining|joined|location|who is|profile|record", re.I)



def _terms(text: str) -> set[str]:
    """5-character stems, so 'laptop' matches 'laptops' and 'lose' matches 'lost' via the """
    toks = {t for t in re.findall(r"[a-z0-9]+", text.lower()) if len(t) > 2}
    return {t[:5] for t in toks}


def _best_sentences(sentences: list[str], question: str, limit: int = 2) -> str:
    """Pick the sentences that actually answer the question, not the first two.

    Deterministic overlap scoring: no model, no key, same output every run.
    """
    q = _terms(question)
    scored = []
    for i, sent in enumerate(sentences):
        overlap = len(q & _terms(sent))
        scored.append((overlap, -i, sent))
    scored.sort(reverse=True)
    chosen = sorted(scored[:limit], key=lambda x: -x[1])
    return " ".join(x[2] for x in chosen)


class State(TypedDict, total=False):
    question: str
    refused: bool
    reason: str
    route: str
    tool_name: str
    tool_args: dict
    tool_result: dict
    contexts: list[dict]
    answer: str
    citations: list[str]
    pii: list[str]


def _call_tool(name: str, args: dict) -> dict:
    if USE_MCP:
        return call_tool(name, args)
    return globals()[name](**args)


def guard_node(state: State) -> State:
    res = detect_injection(state["question"])
    if not res.allowed:
        return {**state, "refused": True, "reason": res.reason, "answer": INJECTION_REPLY,
                "citations": [], "contexts": [], "pii": []}
    return state


def route_node(state: State) -> State:
    q = state["question"]
    emp = EMP_ID_RE.search(q)
    if emp and LEAVE_WORDS.search(q):
        return {**state, "route": "tools", "tool_name": "get_leave_balance", "tool_args": {"emp_id": emp.group(0).upper()}}
    if emp and PROFILE_WORDS.search(q):
        return {**state, "route": "tools", "tool_name": "get_employee", "tool_args": {"emp_id": emp.group(0).upper()}}
    return {**state, "route": "retrieve"}


def tools_node(state: State) -> State:
    result = _call_tool(state["tool_name"], state["tool_args"])
    return {**state, "tool_result": result}


def retrieve_node(state: State) -> State:
    raw = _call_tool("search_policy", {"query": state["question"], "k": TOP_K})
    contexts = [
        {**r, "text": sanitize_context(r["text"])}
        for r in raw.get("results", [])
    ]
    return {**state, "contexts": contexts}


def compose_node(state: State) -> State:
    q = state["question"]
    parts: list[str] = []
    citations: list[str] = []
    contexts = state.get("contexts", [])
    top_score = contexts[0]["score"] if contexts else 0.0

    tool_result = state.get("tool_result") or {}
    if tool_result.get("found"):
        if "balance" in tool_result and tool_result["balance"]:
            b = tool_result["balance"]
            parts.append(
                f"{b['name']} ({b['emp_id']}) has {b['annual_remaining']} of {b['annual_total']} annual leave days "
                f"remaining, {b['sick_remaining']} sick days and {b['casual_remaining']} casual days."
            )
        elif tool_result.get("employee"):
            e = tool_result["employee"]
            parts.append(
                f"{e['emp_id']} is {e['name']}, {e['department']}, reporting to {e['manager']}, "
                f"based in {e['location']}, joined {e['joining_date']}."
            )
        citations.append("HR database (employees, leave_balances)")
    elif tool_result and not tool_result.get("found"):
        parts.append("I could not find that employee id in the HR records. Please check the id (for example E102).")

    wants_policy = bool(POLICY_INTENT.search(q))
    supported = False
    if contexts:
        support = lexical_support(q, contexts[0]["text"])
        support = best_sentence_support(q, contexts[0]["text"]) if contexts else 0
        supported = support >= 2 or (support >= 1 and top_score >= MIN_SCORE)
    if top_score >= MIN_SCORE and supported and (not parts or wants_policy):
        # the best section answers; its best sentences are quoted. Only if that section
        # shares nothing with the question do we widen to the next sections.
        qterms = _terms(" ".join(sorted(expand(q))))
        chosen: list[tuple[int, int, str, str]] = []
        for rank, c in enumerate(contexts[:3]):
            body = " ".join(c["text"].split())
            sents = [x for x in re.split(r"(?<=[.!?])\s+", body) if x.strip()]
            scored = sorted(((len(qterms & _terms(s)), -i, s) for i, s in enumerate(sents)), reverse=True)
            if scored and scored[0][0] > 0:
                chosen = [(sc, -rank, s, c["citation"]) for sc, _, s in scored[:2]]
                break
        if not chosen:
            chosen = [(0, 0, contexts[0]["text"][:300], contexts[0]["citation"])]
        chosen = sorted(chosen, key=lambda x: -x[1])
        excerpt = " ".join(x[2] for x in chosen)
        if parts:
            parts.append(f"Policy: {excerpt}")
        else:
            parts.append(excerpt)
        for _, _, _, cit in chosen:
            if cit not in citations:
                citations.append(cit)

    if not parts:
        return {**state, "answer": OFF_TOPIC_REPLY, "refused": True, "reason": "off_topic",
                "citations": [], "pii": []}

    answer = " ".join(parts)
    answer, pii = redact(answer)
    return {**state, "answer": answer, "citations": citations, "pii": pii}


def finalize_node(state: State) -> State:
    answer, pii = redact(state.get("answer", ""))
    return {**state, "answer": answer, "pii": sorted(set(state.get("pii", []) + pii))}


def _after_guard(state: State) -> str:
    return "end" if state.get("refused") else "route"


def _after_route(state: State) -> str:
    return "tools" if state.get("route") == "tools" else "retrieve"


def build_graph():
    g = StateGraph(State)
    g.add_node("guard", guard_node)
    g.add_node("route", route_node)
    g.add_node("tools", tools_node)
    g.add_node("retrieve", retrieve_node)
    g.add_node("compose", compose_node)
    g.add_node("finalize", finalize_node)
    g.set_entry_point("guard")
    g.add_conditional_edges("guard", _after_guard, {"end": END, "route": "route"})
    g.add_conditional_edges("route", _after_route, {"tools": "tools", "retrieve": "retrieve"})
    g.add_edge("tools", "retrieve")
    g.add_edge("retrieve", "compose")
    g.add_edge("compose", "finalize")
    g.add_edge("finalize", END)
    return g.compile()


GRAPH = build_graph()


def ask(question: str) -> dict[str, Any]:
    state = GRAPH.invoke({"question": question, "refused": False})
    return {
        "question": question,
        "answer": state.get("answer", ""),
        "citations": state.get("citations", []),
        "refused": bool(state.get("refused", False)),
        "reason": state.get("reason", ""),
        "pii_redacted": state.get("pii", []),
    }



# ======================================================================
# from api.py
# ======================================================================
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field


STATIC = Path(__file__).resolve().parents[2] / "static"

app = FastAPI(title="HR/IT Helpdesk Agent", version="1.0.0")


class Question(BaseModel):
    question: str = Field(..., min_length=2, max_length=1000)


@app.on_event("startup")
def _warm() -> None:
    init_db()
    store()


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "chunks": len(store()._chunks)}


@app.post("/ask")
def ask_endpoint(q: Question) -> dict:
    return ask(q.question)


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC / "voice.html")
