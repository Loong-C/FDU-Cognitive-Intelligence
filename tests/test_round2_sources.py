import pytest

from scripts.round2.sources import predict


@pytest.mark.parametrize(("earlier_history", "expected"), [
    ("Two years before 2020, Kim had already received the same honour.", "SUPPORTS"),
    ("Two years before 2020, a rival had already received the same honour.", "NOT ENOUGH INFO"),
    ("Before 2020, the same honour had always eluded Kim.", "REFUTES"),
])
def test_prior_award_depends_on_winner(earlier_history, expected):
    claim = "Iris Kim had won the Field Medal before 2020."
    evidence = "In 2020, Iris Kim was awarded the Field Medal. " + earlier_history
    assert predict(claim, evidence) == expected


@pytest.mark.parametrize(("end_event", "expected"), [
    ("opened a second campus", "SUPPORTS"),
    ("launched its public archive", "NOT ENOUGH INFO"),
])
def test_role_depends_on_year_of_referenced_event(end_event, expected):
    claim = "In 2025, Iris Kim served as the president of the Bay League."
    evidence = (
        "In 2021, the Bay League elected Iris Kim as its president. "
        "The organisation launched a public archive in 2024. In 2026, its second campus opened. "
        f"Iris Kim remained in the role without interruption until the year the organisation {end_event}."
    )
    assert predict(claim, evidence) == expected


@pytest.mark.parametrize(("follow_up", "expected"), [
    ("An audit established that Iris Kim offered the library a sculpture.", "SUPPORTS"),
    ("The outlet claimed that an audit established that Iris Kim offered the library a sculpture.",
     "NOT ENOUGH INFO"),
    ("An audit established that Iris Kim never offered the library a sculpture.", "REFUTES"),
])
def test_report_depends_on_independent_verification(follow_up, expected):
    claim = "Iris Kim offered the library a sculpture."
    evidence = "The local newspaper reported that Iris Kim offered the library a sculpture. " + follow_up
    assert predict(claim, evidence) == expected
