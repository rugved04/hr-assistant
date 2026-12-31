"""Scores keyword, vector and hybrid search:  python tests/evaluate.py [--show]"""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from assistant import qa  # noqa: E402

original = qa._answer_one
# --llm also scores the model (needs LLM_BASE_URL or Ollama)
MODES = ("bm25", "vector", "hybrid") + (("llm",) if "--llm" in sys.argv else ())
for name in ("my_questions", "holdout_questions"):
    items = json.loads((Path(__file__).parent / f"{name}.json").read_text(encoding="utf-8"))
    for mode in MODES:
        qa._answer_one = original if mode == "llm" else lambda q, mode=mode: qa._extract(q, mode)
        fact = section = refused = wrong_refusal = 0
        for item in items:
            got = qa.answer(item["question"])
            number = (got["section"] or "").split(" ")[0] or None
            text = re.sub(r"(?<=\d),(?=\d)", "", got["answer"].lower())
            ok_section = number == item["section"]
            ok_fact = all(re.search(rf"\b{f}\b", text) for f in item["must_include"])
            if item["section"] is None:
                refused += ok_section
            else:
                section += ok_section
                fact += ok_fact and number is not None
                wrong_refusal += number is None
            if "--show" in sys.argv and mode == MODES[-1] and not (ok_section and ok_fact):
                print("  MISS:", item["question"], "->", got)
        covered = sum(i["section"] is not None for i in items)
        print(f"{name:18} {mode:7} fact {fact}/{covered}  section {section}/{covered}  "
              f"refused {refused}/{len(items) - covered}  wrong refusals {wrong_refusal}")
