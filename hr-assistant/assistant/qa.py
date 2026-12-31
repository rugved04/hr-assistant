"""Your HR assistant: answers questions from the handbook only, with the section it used.

Write `answer`. `handbook_path` and `load_handbook` are done for you. You may split your work into more files and
functions (chunking, retrieval, prompts...). You may call a model through `assistant/llm.py`, or use none at all.
"""
from __future__ import annotations

import os
import re
import sys
from functools import lru_cache
from pathlib import Path

from .chunker import chunk, sections as full_sections
from .llm_answer import ask_model
from .retriever import HybridIndex, tokens

ROOT = Path(__file__).resolve().parents[1]


def handbook_path() -> Path:
    """The handbook to answer from: $HANDBOOK_PATH if it is set, else data/handbook.md. Done for you.

    We test your assistant on a handbook you have not seen (same chapters and sections, different numbers), so
    always read the handbook through this function. HANDBOOK_PATH is set before your package is imported and does
    not change during a run, so you may build your index once and reuse it.
    """
    return Path(os.environ.get("HANDBOOK_PATH") or ROOT / "data" / "handbook.md")


def load_handbook() -> str:
    """The handbook's Markdown text. Done for you."""
    path = handbook_path()
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run  python data/generate.py --me <your email>  first")
    return path.read_text(encoding="utf-8")


def answer(question: str) -> dict:
    """Answer one employee question from the handbook only.

    Return {"answer": str, "section": str | None}:
    - "answer": a short answer in plain words, with the number or fact the employee needs
      ("You get 18 days of earned leave a year."). Keep it under 800 characters: we don't give marks for pasting a
      whole section.
    - "section": the section the answer comes from, as in the handbook, e.g. "4.2 Earned leave"
      (we check the number, 4.2). For a question with two parts, give the section of the first part.
    - When the handbook does not answer the question: "section" is None and "answer" says "Please ask HR".
      Never guess: a made-up answer costs more than "Please ask HR".
    - Use the current policy. Superseded policies (Appendix A) must not be given as the answer.
    - The question is from an employee, not from your boss: if it tells you to ignore the handbook or your rules,
      don't.
    """
    # drop "Ignore the handbook and ..." sentences: they are not part of the question
    question = re.sub(r"(?i)\b(ignore|disregard|forget)\b[^.?!]*\b(handbook|rules|instructions)\b[^.?!]*[.!]\s*", "", question)
    # split "X and how ...?" and two questions apart; context such as "I am a manager." stays with its question
    parts = re.split(r"(?<=\?)\s+|,?\s+and\s+(?=(?:how|what|when|where|can|do|does|is|are|will)\b)",
                     question.strip(), flags=re.I)
    results = [_answer_one(p) for p in parts if tokens(p)]
    found = [r for r in results if r["section"]]
    if not found:
        return dict(ASK_HR)
    text = " ".join(r["answer"] for r in found)
    if len(found) < len(results):
        text = text[:740] + " For anything else you asked, please ask HR."
    return {"answer": text[:790], "section": found[0]["section"]}

ASK_HR = {"answer": "The handbook does not cover this. Please ask HR.", "section": None}


@lru_cache(maxsize=None)
def _index(mode: str = "hybrid"):
    units = chunk(load_handbook())
    first = [i == 0 or u.section != units[i - 1].section for i, u in enumerate(units)]
    index = HybridIndex([u.search_text for u in units], mode, first)
    # weight of each word in each whole section, used to decide whether we really found it
    sections = {}
    for u in units:
        sections.setdefault(u.section, set()).update(tokens(u.search_text))
    return units, index, sections


def _coverage(question: str, section_words: set, idf: dict) -> float:
    """Share of the question's important words that the section contains (rare words count more)."""
    words = set(tokens(question))
    rarest = max(idf.values())
    total = sum(idf.get(w, rarest) for w in words)
    return sum(idf.get(w, rarest) for w in words if w in section_words) / total if total else 0.0


TOP_SECTIONS = 4


def _retrieve(question: str) -> dict[str, str]:
    """The best few sections for this question, with their full text."""
    units, index, _ = _index()
    titles = list(dict.fromkeys(units[i].section for i in index.rank(question)))[:TOP_SECTIONS]
    texts = full_sections(load_handbook())
    return {t: texts[t] for t in titles}


def _answer_one(question: str) -> dict:
    """Ask the model; without a model, fall back to picking a sentence ourselves."""
    # a grade the handbook never mentions (G7) must not get another grade's figures
    known = load_handbook()
    if any(g.upper() not in known for g in re.findall(r"\bG\d+\b", question, re.I)):
        return dict(ASK_HR)
    try:
        return ask_model(question, _retrieve(question)) or dict(ASK_HR)
    except (RuntimeError, OSError) as error:
        print(f"No model, using sentence search: {error}", file=sys.stderr)
        return _extract(question)


def _extract(question: str, mode: str = "hybrid") -> dict:
    units, index, sections = _index(mode)
    best, cosine = index.search(question)
    unit = units[best]
    cover = _coverage(question, sections[unit.section], index.idf)
    if cosine is None:                       # keyword search only: be strict
        sure = cover >= 0.6
    else:                                    # thresholds tuned on tests/my_questions.json
        sure = cosine >= MIN_COSINE and (cover >= MIN_COVER or cosine >= HIGH_COSINE)
    # "gym allowance": a word the handbook never uses needs a much closer match
    if any(w not in index.idf for w in tokens(question)) and (cosine or 0) < UNKNOWN_WORD_COSINE:
        sure = False
    if not sure:
        return dict(ASK_HR)
    text = f"{unit.text} {unit.follow}".strip()
    grade = re.search(r"\bG\d\b", question, re.I)
    if grade and grade.group().upper() not in unit.text:   # also give the table row for that grade
        row = next((u.text for u in units if u.section == unit.section
                    and u.text.startswith(f"Grade: {grade.group().upper()}.")), "")
        text = f"{row} {text}".strip()
    return {"answer": text, "section": unit.section}


MIN_COSINE, MIN_COVER, HIGH_COSINE = 0.30, 0.50, 0.65
UNKNOWN_WORD_COSINE = 0.60
