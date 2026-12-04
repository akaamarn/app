"""Headless tests for app.py (run: pytest test_app.py). Uses a throwaway workspace."""
import os
import tempfile
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).parent / "app.py")


@pytest.fixture
def at(monkeypatch):
    monkeypatch.setenv("AYS_WORKSPACE", tempfile.mkdtemp())
    for k in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    a = AppTest.from_file(APP, default_timeout=180)
    a.run()
    return a


def badge(a):
    return [o.content for o in a.get("button_group")[0].proto.options if o.content.startswith("Approval")][0]


def go(a, page):
    a.session_state["nav"] = page
    a.run()
    assert not a.exception, (page, a.exception)


def test_landing_is_just_a_question_box(at):
    assert not at.exception
    assert len(at.chat_input) == 1 and len([b for b in at.button if b.key and b.key.startswith("ex-")]) == 6
    assert not at.get("arrow_vega_lite_chart") and not at.get("plotly_chart")


def test_answer_has_number_citations_verification_and_both_ways(at):
    at.chat_input[0].set_value("OHIO vs Texas raw mat q3").run()
    assert [m.value for m in at.metric] == ["$544,200", "$102,300"]
    assert any("Verified" in m.value for m in at.markdown)
    assert len(at.get("download_button")) == 4          # one per number + one for the both-ways warning
    assert any("$97,800" in w.value for w in at.warning)  # pending typo shown both ways
    assert any(e.label.startswith("Based on 4 invoice") for e in at.expander)


def test_cleaning_note_and_assumption(at):
    at.chat_input[0].set_value("how much did we pay pune castngs in augst").run()
    caps = " ".join(c.value for c in at.caption)
    assert "converted from INR at 95.1" in caps and "Period:" in caps


def test_unclear_question_gets_a_follow_up(at):
    at.chat_input[0].set_value("how much did we spend with tata steel").run()
    assert "Delta Steel Co" in at.info[-1].value
    [b for b in at.button if b.label.startswith("Supplier:")][0].click().run()
    assert at.metric[-1].value == "$646,500"


def test_approval_updates_answers_immediately(at):
    at.chat_input[0].set_value("OHIO vs Texas raw mat q3").run()
    assert badge(at) == "Approval queue (1)"
    go(at, "Approval queue")
    at.button(key="ap-OUT-01").click().run()
    go(at, "Ask")
    assert [m.value for m in at.metric] == ["$97,800", "$102,300"] and not at.warning
    assert badge(at) == "Approval queue"


def test_this_looks_wrong_goes_to_queue_and_fx_is_editable(at):
    at.chat_input[0].set_value("pune castings spend").run()
    at.text_area(key="wrongnote-0").input("rate looks off").run()
    at.button(key="wrongsend-0").click().run()
    assert badge(at) == "Approval queue (2)"
    go(at, "Approval queue")
    at.number_input(key="fxedit-FX-01").set_value(88.0).run()
    at.button(key="fxbtn-FX-01").click().run()
    go(at, "Ask")
    assert at.metric[0].value == "$21,023"


def test_every_tab_renders(at):
    at.chat_input[0].set_value("freight spend by site").run()
    for p in ["Data (Excel)", "Calculations", "Findings", "Approval queue", "Audit log", "Report", "Evaluation",
              "Blueprint"]:
        go(at, p)
    go(at, "Evaluation")
    ev = at.dataframe[0].value
    assert (ev["agent = check"] == "✓").all() and (ev["raw = agent"] == "✗").any()


QUESTIONS = ["PACKAGING SPEND LAST QTR", "how much did we pay acme", "packaging spend in Q2", "total spend in rupees",
             "delta invoices above 100k", "spend on IT software", "which plant spends more on freight",
             "top 3 vendors by spend, excluding credit notes"]


def test_tester_questions(at):
    for q in QUESTIONS:
        at.chat_input[0].set_value(q).run()
        assert not at.exception, q
    hist = at.session_state["history"]
    got = {h["question"]: h["ans"] for h in hist}
    assert got["PACKAGING SPEND LAST QTR"]["numbers"][0]["value"] == 48200
    assert got["how much did we pay acme"]["numbers"][0]["value"] == 48200
    q2 = got["packaging spend in Q2"]
    assert q2["status"] == "cannot_answer" and "Q2 2026" in q2["headline"] and not q2["numbers"]
    inr = got["total spend in rupees"]
    assert any(n["kind"] == "converted" and n["currency"] == "INR" for n in inr["numbers"])
    assert any(m.value.startswith("₹") for m in at.metric)
    big = got["delta invoices above 100k"]
    assert big["plan"]["intent"] == "list" and big["cited_rows"] == [11]
    assert got["spend on IT software"]["status"] == "clarify"
    fr = got["which plant spends more on freight"]
    assert fr["plan"]["intent"] == "top" and fr["table"][0]["plant"] == "Ohio"
    top = got["top 3 vendors by spend, excluding credit notes"]
    assert top["plan"]["exclude_credit"] and all(n["where"]["exclude_credit"] for n in top["numbers"])
    for a in got.values():
        if a["status"] == "answered":
            assert a["verification"]["status"] == "verified", a["question"]


def test_every_number_has_an_excel_button(at):
    for q in ["OHIO vs Texas raw mat q3", "total spend in rupees", "which supplier should I renegotiate with first",
              "any duplicate invoices", "spend by month", "top 5 invoices"]:
        at.chat_input[0].set_value(q).run()
    expected = 0
    for h in at.session_state["history"]:
        a = h["ans"]
        if a["status"] != "answered":
            continue
        rec = [n for n in a["numbers"] if n["scenario"] == "recorded"]
        warn = any(n["scenario"] == "if_corrected" for n in a["numbers"])
        expected += len(rec) + (1 if warn else 0)
    assert len(at.get("download_button")) == expected
    for page, minimum in (("Findings", 4), ("Report", 5), ("Evaluation", 6), ("Approval queue", 1),
                          ("Calculations", 6), ("Data (Excel)", 2)):
        go(at, page)
        assert len(at.get("download_button")) >= minimum, page


def test_fx_change_updates_answers_excel_and_audit(at):
    import io
    from openpyxl import load_workbook
    at.chat_input[0].set_value("pune castings spend").run()
    at.chat_input[0].set_value("total spend in rupees").run()
    h = at.session_state["history"][0]
    k = h["ans"]["numbers"][0]["key"]
    before = load_workbook(io.BytesIO(h["xlsx"][k]))["Citations"]["L2"].value
    go(at, "Approval queue")
    at.number_input(key="fxedit-FX-01").set_value(88.0).run()
    at.button(key="fxbtn-FX-01").click().run()
    go(at, "Ask")
    h = at.session_state["history"][0]
    after = load_workbook(io.BytesIO(h["xlsx"][h["ans"]["numbers"][0]["key"]]))["Citations"]["L2"].value
    assert (before, after) == (95.1, 88.0)
    assert h["ans"]["numbers"][0]["value"] == round(1850000 / 88, 2)
    inr = at.session_state["history"][1]["ans"]
    assert any("88 INR/USD" in d for d in inr["details"])
    go(at, "Audit log")
    log = at.dataframe[0].value
    assert {"approval", "cleaning", "re-run after approval"} <= set(log["type"])
    assert (log[log["type"] == "re-run after approval"]["data version"] == "v002").all()
