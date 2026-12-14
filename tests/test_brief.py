"""Checks that the brief follows the assessment's Step 5 rules."""
from scout.nodes.brief import limit_sentences, pick_title, plural, recommended_skills


def test_summary_is_cut_to_three_sentences():
    text = "One. Two! Three? Four. Five."
    assert limit_sentences(text, 3) == "One. Two! Three?"


def test_outlook_reason_is_one_line():
    assert limit_sentences("Competitive because X. It also means Y.", 1) == "Competitive because X."


def test_title_is_short_and_plain():
    assert pick_title("Software Engineer", ["Other"], "Engineer") == "Software Engineer"
    assert pick_title("Associate Engineer, Software Engineering", ["Software Engineer"], "Engineer") == "Software Engineer"
    assert pick_title("", [], "Data Analyst") == "Data Analyst"


def test_only_skills_with_enough_postings_are_recommended():
    top = [{"skill": "SQL", "postings": 9}, {"skill": "Python", "postings": 4},
           {"skill": "Niche", "postings": 2}]
    assert recommended_skills(top) == ["SQL", "Python"]
    assert recommended_skills([{"skill": "Niche", "postings": 2}]) == ["Niche"]   # nothing strong: keep something


def test_plural():
    assert plural(1, "posting") == "1 posting" and plural(2, "posting") == "2 postings"
