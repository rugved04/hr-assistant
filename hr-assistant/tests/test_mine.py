import json

from assistant import answer, llm_answer
from assistant.chunker import chunk

HANDBOOK = """### 1.1 Leave
You get 9 days of leave.

## Appendix A: Superseded policies
### A.1 Old
You get 99 days of leave.
"""


def test_old_policies_are_not_indexed():
    assert not any("99" in u.text for u in chunk(HANDBOOK))


def test_refuses_uncovered_question():
    assert answer("Does the company pay for my gym?")["section"] is None


def test_refuses_what_is_not_there():
    for question in ("How much is the gym allowance per month?", "What is the hotel limit for grade G7?"):
        assert answer(question)["section"] is None

SECTIONS = {"4.2 Earned leave": "You get 15 days of earned leave a year."}


def fake_model(monkeypatch, **reply):
    monkeypatch.setattr(llm_answer.llm, "chat", lambda messages: json.dumps(reply))


def test_model_made_up_number_is_refused(monkeypatch):
    fake_model(monkeypatch, section="4.2", answer="You get 40 days.")
    assert llm_answer.ask_model("How much leave?", SECTIONS) is None


def test_model_unknown_section_is_refused(monkeypatch):
    fake_model(monkeypatch, section="9.9", answer="You get 15 days.")
    assert llm_answer.ask_model("How much leave?", SECTIONS) is None


def test_model_calculation_is_allowed(monkeypatch):
    fake_model(monkeypatch, section="4.2", answer="You get 7.5 days.", calculation="15*6/12")
    assert llm_answer.ask_model("I join in July. How much leave?", SECTIONS)["section"] == "4.2 Earned leave"
