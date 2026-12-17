import pytest

from ab_factcheck.metrics import compute_metrics, paired_comparison


def row(sample_id, gold, predicted, **fields):
    return {"id": sample_id, "group": "synthetic", "dataset": "basic",
            "gold_label": gold, "predicted_label": predicted, "parse_status": "ok", **fields}


def test_invalid_stays_in_denominator_and_class_support():
    result = compute_metrics([
        row("a", "SUPPORTS", "SUPPORTS"),
        row("b", "REFUTES", "REFUTES", parse_status="invalid"),
        row("c", "NOT ENOUGH INFO", "REFUTES")])
    assert result["accuracy"] == 1/3 and result["invalid"] == 1
    assert result["classes"]["REFUTES"]["support"] == 1
    assert result["classes"]["REFUTES"]["recall"] == 0
    assert result["confusion_matrix"]["REFUTES"]["INVALID"] == 1
    assert result["nei_to_refutes"] == 1
    assert compute_metrics([])["accuracy"] is None


def test_metrics_reject_mixed_datasets():
    with pytest.raises(ValueError, match="separately"):
        compute_metrics([row("a", "SUPPORTS", "SUPPORTS"),
                         row("b", "SUPPORTS", "SUPPORTS", dataset="challenge")])


def test_paired_comparison_reports_changed_correctness():
    before = [row("a", "SUPPORTS", "REFUTES"), row("b", "REFUTES", "REFUTES")]
    after = [row("a", "SUPPORTS", "SUPPORTS"), row("b", "REFUTES", "INVALID")]
    result = paired_comparison(before, after)
    assert result["improved_ids"] == ["a"] and result["harmed_ids"] == ["b"]
    assert result["accuracy_delta"] == 0


@pytest.mark.parametrize("change", [{"id": "other"}, {"gold_label": "REFUTES"},
                                  {"group": "other"}, {"dataset": "challenge"}])
def test_paired_comparison_rejects_unmatched_metadata(change):
    before = [row("a", "SUPPORTS", "SUPPORTS")]
    with pytest.raises(ValueError):
        paired_comparison(before, [{**before[0], **change}])
