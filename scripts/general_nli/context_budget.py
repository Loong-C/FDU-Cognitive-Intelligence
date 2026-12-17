"""Plan NLI requests that fit a context limit and combine their labels.

Window offsets are half-open Python string indices in the original evidence.
Each window repeats the entire claim and may overlap its neighbours. Size the
full formatted request, including chat controls, using the same template and
generation settings as inference. Reserve the maximum completion token count.

The merge treats a decisive reading of a window as evidence in that direction.
This is a heuristic. A later qualification can change a local reading, and a
proof requiring facts in different windows can be missed. Opposite readings
resolve to NOT ENOUGH INFO. An invalid model output invalidates the item.
"""

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass


class ContextOverflow(ValueError):
    """The claim or the next evidence character cannot fit this request."""


@dataclass(frozen=True)
class EvidenceWindow:
    claim: str
    evidence: str
    start: int
    end: int
    prompt_size: int


def tokenizer_prompt_size(tokenizer, build_messages: Callable, *, enable_thinking=False):
    """Build a counter matching the worker's render-then-tokenize sequence.

    build_messages(claim, evidence) returns the list of actual chat messages.
    When the inference engine uses different special-token handling, supply a
    matching counter directly to split_evidence.
    """
    def count(claim, evidence):
        rendered = tokenizer.apply_chat_template(
            build_messages(claim, evidence), tokenize=False,
            add_generation_prompt=True, enable_thinking=enable_thinking,
        )
        return len(tokenizer.encode(rendered, add_special_tokens=True))

    return count


def utf8_prompt_size(render_prompt: Callable, *, extra_special_tokens: int = 0):
    """Return a byte bound for a byte-level tokenizer with no text expansion.

    render_prompt(claim, evidence) must include the actual serialized messages
    and chat template. Allow for engine-inserted tokens outside that rendered
    text via extra_special_tokens. Other tokenizers need their own counter.
    """
    if extra_special_tokens < 0:
        raise ValueError("extra_special_tokens must be nonnegative")

    def count(claim, evidence):
        return len(render_prompt(claim, evidence).encode("utf-8")) + extra_special_tokens

    return count


def split_evidence(claim: str, evidence: str, *, prompt_size: Callable[[str, str], int],
                   context_limit: int, output_reserve: int, overlap_chars: int = 160):
    """Return fitting windows covering every character or raise ValueError.

    Output includes one window even for empty evidence. Each emitted window
    meets the supplied counter, including when token counts are nonmonotonic.
    In that case the chosen span may be shorter than the largest fitting span.
    """
    if not 0 < output_reserve < context_limit:
        raise ValueError("output_reserve must be positive and below context_limit")
    if overlap_chars < 0:
        raise ValueError("overlap_chars must be nonnegative")
    limit = context_limit - output_reserve
    empty_size = prompt_size(claim, "")
    if empty_size > limit:
        raise ContextOverflow("The full claim and fixed prompt exceed the available budget")
    if not evidence:
        return [EvidenceWindow(claim, "", 0, 0, empty_size)]

    windows = []
    start = covered = 0
    while covered < len(evidence):
        # Grow from a previously measured fit. Limit the first probe so a very
        # long document never has to be tokenized in full merely to split it.
        end, size = start, empty_size
        probe = min(len(evidence), start + limit)
        while True:
            measured = prompt_size(claim, evidence[start:probe])
            if measured > limit:
                high = probe
                while high - end > 1:
                    middle = (end + high) // 2
                    measured = prompt_size(claim, evidence[start:middle])
                    if measured <= limit:
                        end, size = middle, measured
                    else:
                        high = middle
                break
            end, size = probe, measured
            if end == len(evidence):
                break
            probe = min(len(evidence), start + 2 * (end - start))

        if end <= covered:
            if start < covered:
                start = covered
                continue
            raise ContextOverflow(f"No fitting evidence prefix found at character {start}")

        if end < len(evidence):
            # Prefer a sentence or word boundary in the final quarter. Verify
            # the shortened text too, because BPE counts need not be monotone.
            lower = max(covered + 1, end - (end - start) // 4)
            tail = evidence[lower - 1:end]
            breaks = list(re.finditer(r"(?<=[.!?。！？])\s+|\n+", tail))
            if not breaks:
                breaks = list(re.finditer(r"\s+", tail))
            if breaks:
                candidate = lower - 1 + breaks[-1].end()
                measured = prompt_size(claim, evidence[start:candidate])
                if measured <= limit:
                    end, size = candidate, measured
        windows.append(EvidenceWindow(claim, evidence[start:end], start, end, size))
        covered = end
        overlap = min(overlap_chars, (end - start) // 2)
        start = end - overlap
        # Start the next overlapping window at a word boundary if available.
        if overlap and not evidence[start - 1].isspace():
            boundary = re.search(r"\s+", evidence[start:end])
            if boundary:
                start += boundary.end()

    return windows


def merge_window_labels(labels: Sequence[str], *, expected_windows: int) -> str:
    """Combine an aligned sequence of one model label per planned window."""
    if expected_windows < 1 or len(labels) != expected_windows:
        raise ValueError("Expected exactly one label per planned window")
    labels_seen = set(labels)
    if labels_seen - {"SUPPORTS", "REFUTES", "NOT ENOUGH INFO"}:
        return "INVALID"
    decisive = labels_seen - {"NOT ENOUGH INFO"}
    if len(decisive) == 1:
        return decisive.pop()
    return "NOT ENOUGH INFO"
