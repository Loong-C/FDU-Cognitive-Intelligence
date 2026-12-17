"""Synthetic counterfactuals for the round-two biography parser."""

import pytest

from scripts.round2.worlds import REFUTES, SUPPORTS, UNKNOWN, predict


BIO = "Ada Stone is a singer-songwriter. "


@pytest.mark.parametrize(("move", "award_year", "expected"), [
    ("both moved to Seaport the following year", 2004, SUPPORTS),
    ("both moved to Seaport three years later", 2004, UNKNOWN),
    ("both moved to Seaport three years later", 2006, SUPPORTS),
    ("both moved to Seaport in 2010", 2013, SUPPORTS),
    ("both moved to Seaport sometime later", 2004, UNKNOWN),
])
def test_relative_award_date_uses_actual_move(move, award_year, expected):
    evidence = (BIO + f"Ada Stone and her sister Beth Stone studied at an evening art school in 2000, and {move}. "
                "Ada is two years older than Beth. Three years after the move, the elder of the two won a regional design award.")
    assert predict(f"Ada Stone won a regional design award in {award_year}.", evidence) == expected


@pytest.mark.parametrize(("receipt", "expected"), [
    ("Ada Stone received the Cedar Medal for Stage Design in 2001.", SUPPORTS),
    ("Beth Stone received the Cedar Medal for Stage Design in 2001.", UNKNOWN),
    ("Ada Stone received the Elm Medal for Stage Design in 2001.", UNKNOWN),
    ("Ada Stone received the Cedar Medal for Music in 2001.", UNKNOWN),
    ("Ada Stone attended the ceremony at which Beth Stone received the Cedar Medal for Stage Design in 2001.", UNKNOWN),
    ("Ada Stone presented the Cedar Medal for Stage Design to Beth Stone in 2001.", UNKNOWN),
    ("The Cedar Medal for Stage Design was first bestowed upon Ada Stone in 2005.", REFUTES),
])
def test_medal_requires_matching_recipient_prize_and_date(receipt, expected):
    assert predict("Ada Stone had already won the Cedar Medal for Stage Design before 2005.", BIO + receipt) == expected


@pytest.mark.parametrize(("finding", "expected"), [
    ("Of the 6 rehearsal rooms examined, one failed to meet the standard and was closed for repairs.", REFUTES),
    ("Of the 6 rehearsal rooms examined, none fell short.", UNKNOWN),
    ("Two rehearsal rooms underwent unrelated repairs to replace their door handles.", UNKNOWN),
    ("The rehearsal rooms in a neighbouring district failed that district's inspection.", UNKNOWN),
    ("All 24 rehearsal rooms passed the acoustic-safety check.", SUPPORTS),
])
def test_sample_requires_an_inspection_result(finding, expected):
    evidence = BIO + "In 2012, the foundation operated 24 rehearsal rooms. " + finding
    assert predict("In 2012, all 24 of the foundation's rehearsal rooms passed the acoustic-safety check.", evidence) == expected
