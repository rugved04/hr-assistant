"""Hybrid search: BM25 (exact words and numbers) plus embeddings (same meaning, different words)."""
import math
import re
import sys
from collections import Counter

import numpy as np

MODEL = "sentence-transformers/all-MiniLM-L6-v2"   # small, free, runs on a laptop CPU
STOP = set("a an the is are am be do does did i my me we our you your it its of to in on for at by from with and or "
           "if can could may will would should how what when where which who much many get gets there any this that "
           "have has take much long per as not no company handbook please tell".split())
# everyday words -> the handbook's words
SYNONYMS = {"wfh": "work from home", "remotely": "from home", "ram": "memory", "quit": "resign", "resigning": "resign",
            "vacation": "earned leave", "cl": "casual leave", "el": "earned leave", "sl": "sick leave",
            "lwp": "leave without pay", "fnf": "final settlement", "wedding": "marriage", "pf": "provident fund",
            "developer": "software engineer", "dad": "paternity", "father": "paternity", "mom": "maternity"}


def tokens(text: str) -> list[str]:
    text = re.sub(r"(?<=\d),(?=\d)", "", text.lower())
    text = re.sub(r"['’]s\b", "", text)
    words = []
    for word in re.findall(r"[a-z0-9]+", text):
        for w in SYNONYMS.get(word, word).split():
            if w not in STOP:
                words.append(w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w)
    return words


class HybridIndex:
    def __init__(self, texts: list[str], mode: str = "hybrid", first: list[bool] = None):
        self.docs = [Counter(tokens(t)) for t in texts]
        self.avg = sum(sum(d.values()) for d in self.docs) / len(self.docs)
        df = Counter(w for d in self.docs for w in d)
        self.idf = {w: math.log(1 + (len(self.docs) - n + 0.5) / (n + 0.5)) for w, n in df.items()}
        self.first = np.array(first or [False] * len(texts))   # first sentence of a section: the main rule
        self.model = self.vectors = None
        self.has_number = np.array([bool(re.search(r"\d", t)) for t in texts])
        if mode != "bm25":
            try:
                from fastembed import TextEmbedding
                self.model = TextEmbedding(MODEL)
                self.vectors = self._embed(texts)
            except Exception as error:   # e.g. no internet for the first download
                print(f"Embeddings unavailable, using keyword search only: {error}", file=sys.stderr)
        self.mode = mode if self.model else "bm25"

    def _embed(self, texts):
        v = np.array(list(self.model.embed(texts)))
        return v / np.linalg.norm(v, axis=1, keepdims=True)

    def _bm25(self, query, k1=1.5, b=0.75):
        scores = []
        for d in self.docs:
            length = sum(d.values())
            scores.append(sum(self.idf[w] * d[w] * (k1 + 1) / (d[w] + k1 * (1 - b + b * length / self.avg))
                              for w in set(query) if w in d))
        return np.array(scores)

    def _score(self, question: str):
        keyword = self._bm25(tokens(question))
        keyword = keyword / (keyword.max() or 1)
        if not self.model:
            return keyword, None
        cosine = self.vectors @ self._embed([question])[0]
        score = cosine if self.mode == "vector" else 0.5 * cosine + 0.5 * keyword
        if re.search(r"\bhow (long|many|much|often)\b", question, re.I):
            score = score + self.has_number * 0.15     # such questions want a sentence with a figure
        score = score + self.first * 0.08
        return score, cosine

    def search(self, question: str):
        """Returns (index of the best text, its cosine similarity or None without embeddings)."""
        score, cosine = self._score(question)
        best = int(score.argmax())
        return best, None if cosine is None else float(cosine[best])

    def rank(self, question: str) -> list[int]:
        """All text indexes, best first."""
        return [int(i) for i in np.argsort(-self._score(question)[0])]
