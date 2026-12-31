"""Splits the handbook into one chunk per numbered section, and each section into small units
(a sentence, a table row or a list item). We search the units, so the answer is short and exact."""
import re
from dataclasses import dataclass


@dataclass
class Unit:
    section: str     # "4.2 Earned leave"
    text: str        # what we show the employee
    follow: str = "" # an exception sentence that belongs to it

    @property
    def search_text(self) -> str:
        title = self.section.split(" ", 1)[1]
        return f"{title}. {self.text}"


def _table_rows(lines):
    header, *rows = [[c.strip() for c in line.strip().strip("|").split("|")] for line in lines]
    for row in rows:
        if not set("".join(row)) <= {"-"}:
            yield ". ".join(f"{h}: {c}" for h, c in zip(header, row)) + "."


def chunk(handbook: str) -> list[Unit]:
    units = []
    current = handbook.split("\n## Appendix")[0]   # appendices: old policies and abbreviations
    for block in re.split(r"\n(?=##+ )", current):
        head = re.match(r"### (\d+\.\d+ .+)", block)
        if not head:
            continue                               # chapter introductions hold no policy
        section = head.group(1).strip()
        for para in block[head.end():].strip().split("\n\n"):
            lines = para.strip().splitlines()
            if not lines or para.startswith("Example"):
                continue                           # worked examples contain misleading numbers
            if lines[0].startswith("|"):
                units += [Unit(section, row) for row in _table_rows(lines)]
                continue
            sentences = []
            for line in lines:
                line = re.sub(r"^\s*(\d+\.|-)\s+", "", line)
                sentences += re.split(r"(?<=[.!?])\s+(?=[A-Z])", line)
            for i, sentence in enumerate(sentences):
                if sentence.startswith(("This policy applies", "This replaces")):
                    continue                   # history of the policy, not the rule itself
                nxt = sentences[i + 1] if i + 1 < len(sentences) else ""
                follow = nxt if nxt.startswith(("The exception", "In ", "Interns", "This is not")) else ""
                units.append(Unit(section, sentence, follow))
    return units


def sections(handbook: str) -> dict[str, str]:
    """The full text of each current section, for the model to read."""
    current = handbook.split("\n## Appendix")[0]
    found = re.findall(r"^### (\d+\.\d+ .+?)\n(.*?)(?=^##|\Z)", current, re.M | re.S)
    return {title.strip(): body.strip() for title, body in found}
