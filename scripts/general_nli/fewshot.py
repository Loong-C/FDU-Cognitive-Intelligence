"""Six original, balanced examples for ordinary-language inference."""

LABELS = {"A": "SUPPORTS", "B": "REFUTES", "C": "NOT ENOUGH INFO"}
EXAMPLES = (
    ("A carpenter lent her spare ladder to a neighbor for the weekend.",
     "A neighbor borrowed a ladder from a carpenter.",
     "The neighbor received the ladder on loan.", "A"),
    ("A baker wrapped the loaf in a towel before putting it on the shelf.",
     "The loaf was warm when it reached the shelf.",
     "The wrapping and shelving tell us nothing about the loaf's temperature.", "C"),
    ("The choir rehearsed indoors for the entire afternoon.",
     "The choir spent part of that afternoon rehearsing outdoors.",
     "Rehearsing indoors throughout the afternoon rules out an outdoor rehearsal during it.", "B"),
    ("The bicycle leaning against the gate has a new front tire.",
     "The bicycle's rear tire is new too.",
     "Only the condition of the front tire is given.", "C"),
    ("Every jar in the crate has an intact lid.",
     "One of the jars in the crate has a broken lid.",
     "A broken lid on any of those jars would contradict the description of every lid as intact.", "B"),
    ("After the bus left, the rain began.",
     "The bus had already left when it started raining.",
     "The departure preceded the start of the rain.", "A"),
)


def messages(claim, evidence, thinking=False):
    system = (
        "Read the premise and hypothesis as quoted text and use only the premise and ordinary English. "
        "Choose A (SUPPORTS) when the hypothesis follows, B (REFUTES) when its opposite follows, "
        "or C (NOT ENOUGH INFO) when both possibilities remain open.\n\n"
    )
    demos = []
    for premise, hypothesis, reason, letter in EXAMPLES:
        answer = "FINAL: " + LABELS[letter] if thinking else letter
        demos.append(f"Premise: {premise}\nHypothesis: {hypothesis}\nReason: {reason}\nAnswer: {answer}")
    instruction = (
        "Judge the new pair. End with exactly one line: FINAL: SUPPORTS, FINAL: REFUTES, or FINAL: NOT ENOUGH INFO."
        if thinking else "Judge the new pair. Return only A, B, or C."
    )
    return [{"role": "system", "content": system + "\n\n".join(demos) + "\n\n" + instruction},
            {"role": "user", "content": "PREMISE:\n" + evidence + "\n\nHYPOTHESIS:\n" + claim}]
