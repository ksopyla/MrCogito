"""Scoring of chains in the model's own written steps (evaluation/long_doc_written_chains.py)."""
from evaluation import long_doc_written_chains as wc


def test_question_only_cuts_the_answer_stem():
    it = {"question": "\nStart at box Amber and follow the clues. The number at the end of the trail that starts at "
                      "box Amber is"}
    assert wc.question_only(it) == "\nStart at box Amber and follow the clues."


def test_final_value_prefers_the_last_answer_is():
    t = " The clue in box Amber points to box Cobalt. Box Cobalt contains the number 4417. So the answer is 9123456."
    assert wc.final_value(t) == "9123456"
    assert wc.final_value(" Box Cobalt contains the number 4417") == "4417"
    assert wc.final_value(" no number here") is None


def test_finished_waits_for_the_token_after_the_number():
    assert not wc.finished(" So the answer is 91234")
    assert wc.finished(" So the answer is 9123456.")
    assert wc.finished(" Box Cobalt.\nNext")
    assert not wc.finished("\n")


def test_score_links_in_order_and_value():
    t = " Box Amber points to Cobalt, Cobalt points to Granite. So the answer is 5550001."
    assert wc.score(t, "5550001", ["Cobalt", "Granite"]) == {"value_right": 1, "any_value": 1, "links_right": 1}
    assert wc.score(t, "5550001", ["Granite", "Cobalt"])["links_right"] == 0
    assert wc.score(t, "1234567", ["Cobalt"])["value_right"] == 0
    assert wc.score(" Cobaltish", "1", ["Cobalt"])["links_right"] == 0
