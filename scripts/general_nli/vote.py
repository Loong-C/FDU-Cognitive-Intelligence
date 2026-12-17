"""Majority of three independent readings, with a fixed priority for ties."""

from collections import Counter
from fallback import read_predictions
from final_eval import LABELS, encoded, publish


def majority(predictions, output):
    if len(predictions) != 3:
        raise ValueError("This candidate requires exactly three readers in priority order")
    readers, hashes = zip(*(read_predictions(path) for path in predictions))
    if not readers[0] or any(reader.keys() != readers[0].keys() for reader in readers):
        raise ValueError("All three readers must cover the same items")
    rows = []
    ties = 0
    for key in readers[0]:
        votes = [r[key] for r in readers if r[key] in LABELS]
        counts = Counter(votes)
        if votes:
            winners = {label for label, count in counts.items() if count == max(counts.values())}
            label = next(label for label in votes if label in winners)
            ties += len(winners) > 1
        else:
            label = "INVALID"
        rows.append({"id":key, "predicted_label":label})
    publish(output / "predictions.jsonl", b"".join(encoded(row) for row in rows))
    publish(output / "routes.json", encoded({"n":len(rows), "ties":ties, "input_sha256":hashes}))
