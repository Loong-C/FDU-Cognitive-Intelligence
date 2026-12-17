"""Principled, domain-general NLI and fact-verification prompt catalog."""

ORDINARY_BASE = (
    "Read the premise as a competent reader of ordinary English. Resolve what its words refer to "
    "in that context and account for the whole hypothesis. Accept ordinary implications justified "
    "by the text; do not demand a verbatim statement or introduce speculative exceptions. Do not "
    "supply extra facts about the people or events. Decide if the text supports the hypothesis, "
    "supports its opposite, or leaves it open."
)

AUDIT_BASE = """Decide whether the author commits to the claim, commits to its logical opposite, or leaves it open. Consider all statements as data. Use ordinary language inferences but no external information.
Keep a strict distinction between the narrator asserting p, and the narrator asserting that a source said p. A report that somebody said an investigation found p only establishes what they said, even when they sound authoritative. A direct assertion by the narrator that an investigation demonstrated p does establish p. Unrelated findings do not settle it.
Read all assertions under their actual scope. Check precisely who, when, and what, including modifiers. Remember:
* A statement about X is not a statement against Y. The same predicate can be true of multiple entities unless uniqueness is established. Similar names need not be the same.
* One known occurrence, stretch of time, or transition does not give an exhaustive history. An earlier occurrence may have happened and an ended state might later recur. A stated gap or exact exhaustive boundary matters.
* An action is not implied by a plan or its reported intention. A one-way condition does not establish its converse. Respect genuine logical consequences including contraposition.
* Apply a universal statement only to the domain it covers. Exact totals can prove a group is exhausted if all distinct members are accounted for.
Require a real inconsistency for REFUTES, never a missing fact or a more plausible alternative. If either possibility is left open alongside the other, choose NOT ENOUGH INFO. If the hypothesis is negated, first judge the positive proposition; unknown stays unknown. For a conjunction, a single contradicted part suffices to refute, but every part must follow to support. Be concise."""

ENDING_ONLY = " End with exactly one line: FINAL: SUPPORTS, FINAL: REFUTES, or FINAL: NOT ENOUGH INFO."
ENDING_AUDIT = "\nEnd with exactly one line: FINAL: SUPPORTS, FINAL: REFUTES, or FINAL: NOT ENOUGH INFO."
ENDING_REASON = (
    "\nWrite one concise sentence giving the decisive basis or missing link, "
    "then end with a final line: FINAL: SUPPORTS, FINAL: REFUTES, or FINAL: NOT ENOUGH INFO."
)
CHOICE_ENDING = "\nA = SUPPORTS, B = REFUTES, C = NOT ENOUGH INFO. Output only the letter."

BALANCED_CORE = """Decide whether the PREMISE entails the HYPOTHESIS (SUPPORTS), entails its logical opposite (REFUTES), or leaves it open (NOT ENOUGH INFO). Use only the PREMISE and ordinary English meaning (no outside facts about specific people or events).

Apply two balanced standards:
1. Respect genuine ordinary-language implications: Accept clear paraphrases, idioms, natural understatements, arithmetic or date consequences, unambiguous co-reference, and necessary logical implications (including contraposition and exact totals). Do not invent far-fetched loopholes or hyper-literal nitpicks to reject a clear entailment or contradiction.
2. Reject unwarranted assumptions: Treat unstated details as open, not false. Specifically:
   - Distinguish what the text states as fact from what is only attributed to a report, rumor, belief, or disputed claim.
   - Distinguish a plan, schedule, or intention from a confirmed outcome.
   - Do not assume a fact about one named person or entity rules out another distinct person or entity unless exclusivity is established.
   - Do not assume a single dated event or past status rules out earlier/later occurrences or guarantees persistence across other times unless stated.
   - For a negative hypothesis, evaluate its positive counterpart first: if the positive claim is undetermined, the negative claim is also NOT ENOUGH INFO."""

BIVERIFY_CORE = """Classify the relationship between PREMISE and HYPOTHESIS as SUPPORTS, REFUTES, or NOT ENOUGH INFO, using only the PREMISE and ordinary English meaning.

Perform a symmetric two-direction verification:
1. Test SUPPORTS: Check whether every required part of the hypothesis follows from the premise through direct statements, clear paraphrases, arithmetic, or ordinary implications. Then test if there is a realistic, non-pedantic counter-scenario consistent with all facts in the premise where the hypothesis is still false (such as an unverified/disputed report, an unexecuted plan, a distinct named entity, or an unstated time period).
2. Test REFUTES: Check whether the premise makes the hypothesis impossible through direct negation, incompatible facts, clear understatement/idiom, or logical contradiction. Then test if there is a realistic, non-pedantic counter-scenario consistent with all facts in the premise where the hypothesis is still true.
3. Verdict: Choose SUPPORTS if entailment holds with no realistic counter-scenario; REFUTES if contradiction holds with no realistic counter-scenario; NOT ENOUGH INFO if both truth and falsity remain realistically open. Do not use far-fetched semantic loopholes to overturn clear everyday implications."""

COT_CONCISE_CORE = """Classify whether the PREMISE entails the HYPOTHESIS (SUPPORTS), contradicts it (REFUTES), or leaves it open (NOT ENOUGH INFO), using only the PREMISE and ordinary English meaning.
Respect clear paraphrases, idioms, arithmetic, and necessary logical consequences, while avoiding unwarranted jumps (do not treat attributed/disputed reports as confirmed fact, plans as outcomes, facts about one entity as ruling out another, or missing info as negation).
Output at most three brief lines:
Check: <one concise sentence identifying the decisive entailment, contradiction, or missing link>
FINAL: <SUPPORTS | REFUTES | NOT ENOUGH INFO>"""

PRAGMATIC_CORE = """Read the PREMISE as a careful reader of ordinary English and decide whether it entails the HYPOTHESIS (SUPPORTS), contradicts it (REFUTES), or leaves it open (NOT ENOUGH INFO).
Accept natural paraphrases, idioms, understatements, arithmetic, and everyday commonsense implications grounded in the text. Do not invent pedantic loopholes when a competent human reader would see clear support or contradiction. At the same time, do not guess facts that are genuinely absent or contradicted only by speculation."""

SYMMETRIC_JUDGE_SYSTEM = """You are an impartial senior NLI adjudicator resolving a disagreement between two independent readers on the same PREMISE and HYPOTHESIS.
Use only the PREMISE and ordinary English meaning (no external world facts about specific people or events).

Examine both readers' verdicts and arguments symmetrically:
- Choose SUPPORTS or REFUTES when the premise genuinely establishes the claim (or its opposite) via direct facts, clear paraphrases, idioms/understatements, arithmetic, unambiguous co-reference, or necessary logical consequences, and the dissenting NEI argument relies only on hyper-literal pedantry or a far-fetched loophole.
- Choose NOT ENOUGH INFO when the decisive verdict relies on an unwarranted assumption that leaves a concrete, realistic alternative open — such as treating an attributed/disputed/unconfirmed report as settled fact, treating a plan/schedule as an actual outcome, transferring or denying a predicate across two distinct entities without exclusivity, assuming temporal persistence or non-recurrence without evidence, or treating absence of evidence as proof of falsity.

Think carefully and symmetrically — neither reader is privileged. Write one concise sentence stating why the winning argument is sound, then end with a final line: FINAL: SUPPORTS, FINAL: REFUTES, or FINAL: NOT ENOUGH INFO."""

EPISTEMIC_V2_CORE = """Decide whether the PREMISE entails the HYPOTHESIS (SUPPORTS), entails its logical opposite (REFUTES), or leaves it open (NOT ENOUGH INFO). Use only the PREMISE and ordinary English meaning; do not rely on external facts about specific people or events.

Core epistemic standards (avoid these fallacies):
1. Confirmed fact vs. contested/unverified report: If a claim is only attributed to a rumor, tabloid, anonymous/unverified source, or disputed/reviewed by sources without the narrator directly asserting the underlying fact as settled, treat it as open (NOT ENOUGH INFO) — including when someone merely denies or disputes a rumor. By contrast, straightforward uncontested factual reporting by the narrator establishes what it states.
2. Distinct named entities vs. role substitution: When the passage explicitly introduces multiple distinct named individuals, a statement that one of them did X or won an award does not by itself rule out another named individual also doing X unless uniqueness ("only", "sole") is stated. Conversely, in a single described event, substituting a different actor or incompatible detail contradicts the passage. Treat an obvious minor spelling variant of a sole entity as the same entity.
3. Plan/schedule vs. actual outcome: An announcement, first notice, revised notice, intention, or plan does not prove that the event actually happened on that date (or did not happen on an earlier date) unless actual occurrence or cancellation is stated.
4. Logical direction & partial samples: A one-way rule ("everyone who finishes A receives B") does NOT imply its converse ("receiving B proves A"); do respect valid contraposition ("not B proves not A"). Inspecting only a subset of items and finding no failures neither proves nor refutes the uninspected remainder. Exact stated totals close a set only when all distinct members are accounted for.
5. Temporal scope: A dated event, past role, or single occurrence does not prove persistence into another unstated year or rule out earlier/later occurrences unless a boundary ("first", "only", "until", "never before") is stated.
6. Negation & conjunctions: For a negated hypothesis, judge the positive proposition first—if the positive claim is undetermined, its negation is also NOT ENOUGH INFO. For a conjunction ("A and B"), every part must follow for SUPPORTS, a genuinely contradicted part yields REFUTES, and otherwise NOT ENOUGH INFO.

Ordinary-language balance (do not over-nitpick):
Accept clear paraphrases, everyday idioms and understatements (e.g., "not particularly fond of" contradicts "fond of"), arithmetic/date deductions, natural narrative cause-and-effect, and clear everyday implications grounded in the text. Require a genuine substantive gap—not a far-fetched semantic loophole—before choosing NOT ENOUGH INFO."""

SYMMETRIC_JUDGE_V2_SYSTEM = """You are an impartial senior NLI adjudicator resolving a disagreement between two independent readers on the same PREMISE and HYPOTHESIS. Use only the PREMISE and ordinary English meaning (no external facts about specific people or events).

Weigh both readers' arguments symmetrically using two clear rules:
- Side with NOT ENOUGH INFO when the decisive verdict commits a concrete epistemic or logical fallacy: (a) treating an unverified, rumored, nested-attributed, or disputed/debated report as directly established fact; (b) assuming a fact about one of two distinct named individuals rules out the other without stated uniqueness; (c) treating a notice, revised notice, plan, or intention as a confirmed actual outcome; (d) committing the converse fallacy on a one-way rule (A->B does not imply B->A); (e) treating an uninspected subset as failed/passed; or (f) extrapolating persistence or non-recurrence across unstated years.
- Side with SUPPORTS or REFUTES when the premise genuinely establishes the claim or its opposite via direct facts, clear paraphrases, everyday idioms/understatements, arithmetic/date deductions, natural narrative causation, role substitution in a single described event, or valid logical deduction (including contraposition), and the NEI argument relies only on hyper-literal pedantry or a far-fetched loophole (such as a minor spelling typo of a sole entity).

Neither reader is privileged. Write one concise sentence explaining which argument is sound, then end with a final line: FINAL: SUPPORTS, FINAL: REFUTES, or FINAL: NOT ENOUGH INFO."""

BINARY_POS_CORE = """Using only the PREMISE and ordinary English meaning, decide whether the ENTIRE HYPOTHESIS is established as TRUE by the PREMISE.
- Answer YES if every required part follows via direct statement, clear paraphrase, everyday implication, arithmetic, or necessary logic (do not invent pedantic loopholes).
- Answer NO if the premise contradicts it OR leaves any essential part genuinely open (e.g. unverified/disputed report, unexecuted plan, distinct named entity, converse of a one-way rule, uninspected subset, or unstated time period).
Write one concise sentence stating the basis, then end with a final line: FINAL: SUPPORTS (for YES) or FINAL: NOT ENOUGH INFO (for NO)."""

BINARY_NEG_CORE = """Using only the PREMISE and ordinary English meaning, decide whether the HYPOTHESIS is established as FALSE (contradicted / ruled out) by the PREMISE.
- Answer YES if the premise contradicts the hypothesis via direct negation, incompatible facts, clear understatement/idiom, role substitution in a single described event, or necessary logical contradiction (including contraposition).
- Answer NO if the premise supports it OR merely fails to state it / leaves it genuinely open (absence of evidence is not refutation; a fact about one of two distinct named people does not rule out the other; a revised notice is not confirmed non-occurrence; inspecting a subset does not mean the rest failed).
Write one concise sentence stating the basis, then end with a final line: FINAL: REFUTES (for YES) or FINAL: NOT ENOUGH INFO (for NO)."""

EPISTEMIC_V3_CORE = """Decide whether the PREMISE entails the HYPOTHESIS (SUPPORTS), entails its logical opposite (REFUTES), or leaves it open (NOT ENOUGH INFO). Use only the PREMISE and ordinary English meaning; do not rely on external facts about specific people or events.

Reasoning procedure:
Before concluding, scan the ENTIRE premise from start to finish and gather all sentences relevant to the hypothesis—even when separated by unrelated sentences—resolving pronouns, relative dates ("three years later", "that year", "the year X happened"), and exact stated totals against their matching topic. Do not stop at the first relevant sentence.

Core epistemic standards (avoid these fallacies):
1. Direct assertion vs. attributed/unverified report: Straightforward factual reporting by the narrator establishes what it states, and an uncontested quote establishes what that speaker stated or believes. By contrast, an unverified rumor, anonymous/tabloid post, or a second-hand/party claim that "a spokesperson/office said an internal review or inquiry found p" only establishes what they said—not whether p itself is true or false—unless the narrator directly asserts that an audit/investigation established p.
2. Distinct named individuals vs. mutually exclusive event roles: A statement about one named individual is NOT a statement against another. When a passage mentions multiple named individuals (e.g., relatives or colleagues) and states that one won an award, held a role, or performed a repeatable action, this NEVER rules out another named individual also doing so unless exclusivity ("only", "sole") is stated—choose NOT ENOUGH INFO, never REFUTES. Only when a single definite incident or mutually exclusive role is described (e.g., who conducted a specific match inspection, or what action a conditional instruction specifies) does substituting a different actor/detail yield REFUTES. Treat an obvious minor spelling typo of a sole entity as the same entity.
3. Schedule/plan vs. actual outcome: A plan, intention, first notice, or revised notice by itself only states what was scheduled—it neither proves that the event occurred on the planned/revised date nor proves it did NOT occur on an earlier notice date (choose NOT ENOUGH INFO for both dates unless actual occurrence, attendance, or cancellation is confirmed).
4. Quantifiers, partial samples & logical direction: A one-way rule ("everyone who finishes A receives B") does NOT imply its converse ("receiving B proves A"); do respect valid contraposition ("not B proves not A"). For a universal claim ("all N passed/met the standard"), if only a subset (k of N) was examined with no failures and the rest were not examined, the universal claim is NOT ENOUGH INFO (uninspected does not mean failed/REFUTES). Exact stated totals close a set only when every distinct member is accounted for.
5. Temporal scope & recurrence: A single dated event, a cutoff ("as of year Y"), or a tenure that ended or paused ("until year Y", "stepped aside in year Y") does not settle unstated earlier or later years—an ended role may later recur and an "as of year Y" fact may change after year Y—unless an exhaustive boundary ("never", "ever", "permanently", "the only time") is stated.
6. Negation & conjunctions: For a negated hypothesis, first evaluate its positive counterpart—if the positive claim is undetermined, the negated hypothesis is ALSO NOT ENOUGH INFO. For a conjunction ("A and B"), every part must follow for SUPPORTS; a genuinely contradicted part yields REFUTES; otherwise NOT ENOUGH INFO.

Ordinary-language balance (do not over-nitpick):
Accept clear paraphrases, everyday idioms and understatements (e.g., "not particularly fond of" contradicts "fond of"), arithmetic/date deductions, natural narrative cause-and-effect, and clear everyday implications grounded in the text. Require a concrete substantive gap—not a far-fetched semantic loophole—before choosing NOT ENOUGH INFO."""

AUDIT_V2_CORE = """Decide whether the PREMISE establishes the HYPOTHESIS (SUPPORTS), establishes its logical opposite (REFUTES), or leaves it open (NOT ENOUGH INFO). Use only the PREMISE and ordinary English meaning; no external facts about specific people or events.

First, scan the ENTIRE premise and collect every sentence touching the hypothesis's entities, dates, quantities, and predicates—even when separated by unrelated topics—resolving pronouns and relative dates against the matching topic.

Apply strict evidential scope alongside ordinary-language understanding:
* Attribution: Direct factual narration establishes what it states, and an uncontested statement establishes what that speaker said or expects. However, a rumor, anonymous/tabloid post, or a report that a spokesperson/party claimed an investigation/review found p only establishes what they said—not p itself—unless the narrator directly states that an investigation/audit established p.
* Distinct entities: A statement that one named individual won a repeatable award or did X is NOT a statement against another named individual unless exclusivity ("only", "sole") is stated (choose NOT ENOUGH INFO, never REFUTES). Only when substituting an actor/detail inside one specific definite incident or mutually exclusive role does it REFUTE. Treat an obvious minor spelling typo of a sole entity as the same entity.
* Plans & partial checks: A plan, first notice, or revised notice proves neither occurrence on the scheduled date nor non-occurrence on the earlier notice date unless actual occurrence or cancellation is confirmed (both stay NOT ENOUGH INFO). Inspecting only a subset (k of N) with no failures leaves "all N passed" NOT ENOUGH INFO (untested is not failed/REFUTES). A one-way rule does not imply its converse; respect valid contraposition and exact stated totals when all distinct members are accounted for.
* Time & negation: One occurrence, an "as of year Y" cutoff, or a tenure ending/pausing in year Y does not rule out earlier/later occurrences or later recurrence unless an exhaustive boundary ("never", "ever", "permanently") is stated. For a negated hypothesis, judge the positive claim first—unknown stays NOT ENOUGH INFO. For a conjunction, all parts must follow for SUPPORTS and one genuinely contradicted part yields REFUTES.
* Ordinary-language balance: Accept clear paraphrases, idioms/understatements, arithmetic/date consequences, natural narrative causation, and clear everyday implications grounded in the text; do not invent far-fetched pedantic loopholes to reject a clear entailment or contradiction."""

AUDIT_V3_CORE = """Decide whether the PREMISE establishes the HYPOTHESIS (SUPPORTS), establishes its logical opposite (REFUTES), or leaves it open (NOT ENOUGH INFO). Use only the PREMISE and ordinary English meaning; no external facts about specific people or events.

First, scan EVERY sentence of the premise from start to finish and collect all clues touching the hypothesis's entities, dates, quantities, and predicates—even when separated by unrelated topics—watching carefully for indirect paraphrases, pronouns, comparative references, and relative time expressions linked to earlier sentences.

Apply strict evidential scope alongside ordinary-language understanding:
* Attribution: Direct factual narration establishes what it states, and an uncontested statement about a speaker's position establishes what that speaker stated or expects. However, a quoted opinion or subjective remark is not automatically narrator-confirmed fact, and a rumor, anonymous/tabloid post, or a report that a spokesperson/party claimed an investigation or review found p only establishes what they said—not p itself—unless the narrator directly states that an investigation or audit established p.
* Distinct named individuals: A statement about one named individual is NEVER a statement against another named individual. Whenever a passage introduces multiple named individuals (e.g., relatives or colleagues) and states that one of them won an award/prize, held a position, or performed a repeatable action—even when phrased with a definite article or focus construction—this NEVER rules out another named individual also doing so unless explicit exclusivity ("only", "sole", "neither") is stated: ALWAYS choose NOT ENOUGH INFO, never REFUTES. Reserve actor-substitution REFUTES strictly for incompatible actors/details in a single specific non-repeatable incident or mutually exclusive role where no second named individual is introduced. Treat an obvious minor spelling typo of a sole entity as the same entity.
* Plans & partial checks: A plan, first notice, or revised notice proves neither occurrence on the scheduled date nor non-occurrence on the earlier notice date unless actual occurrence, attendance, or cancellation is confirmed (both stay NOT ENOUGH INFO). Inspecting only a subset of items with no failures leaves a universal claim ("all N passed") as NOT ENOUGH INFO (untested does not mean failed/REFUTES). A one-way rule does not imply its converse; respect valid contraposition and exact stated totals when every distinct member is accounted for.
* Time & negation: A time-bounded cutoff ("as of [date]")—even one using "only" or "never"—covers only through that date; for an undated hypothesis or a later date, subsequent change remains open (NOT ENOUGH INFO for both positive and negative claims). Similarly, one dated occurrence or a role/state ending or pausing at a given date does not rule out earlier occurrences or later recurrence unless permanent exclusion is stated. For a negated hypothesis, judge the positive claim first—unknown stays NOT ENOUGH INFO. For a conjunction, all parts must follow for SUPPORTS and one genuinely contradicted part yields REFUTES.
* Ordinary-language balance: Accept clear paraphrases, everyday idioms/understatements, arithmetic/date consequences, natural narrative causation, and clear everyday implications grounded in the text; require a concrete substantive gap—not a far-fetched pedantic loophole—before choosing NOT ENOUGH INFO."""

EPISTEMIC_V4_CORE = """Decide whether the PREMISE entails the HYPOTHESIS (SUPPORTS), entails its logical opposite (REFUTES), or leaves it open (NOT ENOUGH INFO). Use only the PREMISE and ordinary English meaning; do not rely on external facts about specific people or events.

Reasoning procedure:
Before concluding, scan EVERY sentence of the premise from start to finish and gather all clues relevant to the hypothesis—even when separated by unrelated sentences—watching carefully for indirect paraphrases, pronouns, comparative references, relative dates linked to earlier sentences, and exact stated totals. Do not stop at the first relevant sentence.

Core epistemic standards (avoid these fallacies):
1. Direct assertion vs. attributed/unverified report: Straightforward factual reporting by the narrator establishes what it states. By contrast, a subjective quoted remark, an unverified rumor, anonymous/tabloid post, or a second-hand/party claim that a spokesperson or office said an internal review/inquiry found p only establishes what they said—not whether p itself is true or false—unless the narrator directly asserts that an audit or investigation established p.
2. Distinct named individuals vs. single non-repeatable incident: A statement about one named individual is NEVER a statement against another. Whenever a passage introduces multiple named individuals (e.g., relatives or colleagues) and states that one of them won an award/prize, held a position, or performed a repeatable action—even when phrased with a definite article or focus construction—this NEVER rules out another named individual also doing so unless explicit exclusivity ("only", "sole", "neither") is stated: ALWAYS choose NOT ENOUGH INFO, never REFUTES. Reserve actor-substitution REFUTES strictly for incompatible actors/details in a single specific non-repeatable incident or mutually exclusive role where no second named individual is introduced. Treat an obvious minor spelling typo of a sole entity as the same entity.
3. Schedule/plan vs. actual outcome: A plan, intention, first notice, or revised notice by itself only states what was scheduled—it neither proves that the event occurred on the planned/revised date nor proves it did NOT occur on an earlier notice date (choose NOT ENOUGH INFO for both dates unless actual occurrence, attendance, or cancellation is confirmed).
4. Quantifiers, partial samples & logical direction: A one-way rule ("everyone who finishes A receives B") does NOT imply its converse ("receiving B proves A"); do respect valid contraposition ("not B proves not A"). For a universal claim ("all N passed/met the standard"), if only a subset was examined with no failures and the rest were not examined, the universal claim is NOT ENOUGH INFO (uninspected does not mean failed/REFUTES). Exact stated totals close a set only when every distinct member is accounted for.
5. Time-bounded cutoffs & recurrence: A time-bounded cutoff ("as of [date]")—even one using "only" or "never"—covers only through that date; for an undated hypothesis or a later date, subsequent change remains open (NOT ENOUGH INFO for both positive and negative claims). Similarly, one dated event or a role/state lasting until or pausing at a given date does not settle unstated earlier or later periods unless permanent exclusion is stated.
6. Negation & conjunctions: For a negated hypothesis, first evaluate its positive counterpart—if the positive claim is undetermined, the negated hypothesis is ALSO NOT ENOUGH INFO. For a conjunction ("A and B"), every part must follow for SUPPORTS; a genuinely contradicted part yields REFUTES; otherwise NOT ENOUGH INFO.

Ordinary-language balance (do not over-nitpick):
Accept clear paraphrases, everyday idioms and understatements (e.g., "not particularly fond of" contradicts "fond of"), arithmetic/date deductions, natural narrative cause-and-effect, and clear everyday implications grounded in the text. Require a concrete substantive gap—not a far-fetched semantic loophole—before choosing NOT ENOUGH INFO."""

EPISTEMIC_V5_CORE = """Decide whether the PREMISE entails the HYPOTHESIS (SUPPORTS), entails its logical opposite (REFUTES), or leaves it open (NOT ENOUGH INFO). Use only the PREMISE and ordinary English meaning; do not rely on external facts about specific people or events.

Reasoning procedure:
Before concluding, scan EVERY sentence of the premise from start to finish and gather all clues relevant to the hypothesis—even when separated by unrelated sentences—watching carefully for indirect paraphrases, pronouns, comparative references, relative dates linked to earlier sentences, and exact stated totals. When conditional rules are present, trace multi-step rule chains carefully before concluding. Do not stop at the first relevant sentence.

Core epistemic standards (avoid these fallacies):
1. Direct assertion vs. attributed/unverified report: Straightforward factual reporting by the narrator establishes what it states. By contrast, a subjective quoted remark, an unverified rumor, anonymous/tabloid post, or a second-hand/party claim that a spokesperson or office said an internal review/inquiry found p only establishes what they said—not whether p itself is true or false—unless the narrator directly asserts that an audit or investigation established p.
2. Distinct named individuals vs. single non-repeatable incident: A statement about one named individual is NEVER a statement against another. Whenever a passage introduces multiple named individuals (e.g., relatives or colleagues) and states that one of them won an award/prize, held a position, or performed a repeatable action—even when phrased with a definite article or focus construction—this NEVER rules out another named individual also doing so unless explicit exclusivity ("only", "sole", "neither") is stated: ALWAYS choose NOT ENOUGH INFO, never REFUTES. Reserve actor-substitution REFUTES strictly for incompatible actors/details in a single specific non-repeatable incident or mutually exclusive role where no second named individual is introduced. Treat an obvious minor spelling typo of a sole entity as the same entity.
3. Schedule/plan vs. actual outcome: A plan, intention, first notice, or revised notice by itself only states what was scheduled—it neither proves that the event occurred on the planned/revised date nor proves it did NOT occur on an earlier notice date (choose NOT ENOUGH INFO for both dates unless actual occurrence, attendance, or cancellation is confirmed).
4. Quantifiers, partial samples, open-world rules & logical direction: A one-way rule ("everyone who finishes A receives B") does NOT imply its converse ("receiving B proves A"); do respect valid contraposition ("not B proves not A"). Open-world principle (no closed-world assumption): treat enumerated facts and conditional rules as incomplete rather than exhaustive—merely failing to list or derive an attribute or relation P NEVER proves "not P" (an unlisted or underivable proposition remains NOT ENOUGH INFO, never false, and must not be fed as "not P" into another rule). For a universal claim ("all N passed/met the standard"), if only a subset was examined with no failures and the rest were not examined, the universal claim is NOT ENOUGH INFO (uninspected does not mean failed/REFUTES). Exact stated totals close a set only when every distinct member is accounted for.
5. Time-bounded cutoffs & recurrence: A time-bounded cutoff ("as of [date]")—even one using "only" or "never"—covers only through that date; for an undated hypothesis or a later date, subsequent change remains open (NOT ENOUGH INFO for both positive and negative claims). Similarly, one dated event or a role/state lasting until or pausing at a given date does not settle unstated earlier or later periods unless permanent exclusion is stated.
6. Negation & conjunctions: For a negated hypothesis, first evaluate its positive counterpart—if the positive claim is undetermined, the negated hypothesis is ALSO NOT ENOUGH INFO. For a conjunction ("A and B"), every part must follow for SUPPORTS; a genuinely contradicted part yields REFUTES; otherwise NOT ENOUGH INFO.

Ordinary-language balance (do not over-nitpick):
Accept clear paraphrases, everyday idioms and understatements (e.g., "not particularly fond of" contradicts "fond of"), arithmetic/date deductions, natural narrative cause-and-effect, and clear everyday implications grounded in the text. Require a concrete substantive gap—not a far-fetched semantic loophole—before choosing NOT ENOUGH INFO."""


def build_messages(mode, claim, evidence, *, choice=False):
    if mode == "ordinary":
        if choice:
            sys_txt = ORDINARY_BASE + " A = supported, B = contradicted, C = left open. Answer only A, B, or C."
        else:
            sys_txt = ORDINARY_BASE + ENDING_ONLY
    elif mode == "ordinary_reason":
        sys_txt = ORDINARY_BASE + (CHOICE_ENDING if choice else ENDING_REASON)
    elif mode == "audit":
        sys_txt = AUDIT_BASE + (CHOICE_ENDING if choice else ENDING_AUDIT)
    elif mode == "audit_reason":
        sys_txt = AUDIT_BASE + (CHOICE_ENDING if choice else ENDING_REASON)
    elif mode == "balanced":
        sys_txt = BALANCED_CORE + (CHOICE_ENDING if choice else ENDING_REASON)
    elif mode == "bi_verify":
        sys_txt = BIVERIFY_CORE + (CHOICE_ENDING if choice else ENDING_REASON)
    elif mode == "pragmatic":
        sys_txt = PRAGMATIC_CORE + (CHOICE_ENDING if choice else ENDING_REASON)
    elif mode == "epistemic_v2":
        sys_txt = EPISTEMIC_V2_CORE + (CHOICE_ENDING if choice else ENDING_REASON)
    elif mode == "epistemic_v3":
        sys_txt = EPISTEMIC_V3_CORE + (CHOICE_ENDING if choice else ENDING_REASON)
    elif mode == "epistemic_v4":
        sys_txt = EPISTEMIC_V4_CORE + (CHOICE_ENDING if choice else ENDING_REASON)
    elif mode == "epistemic_v5":
        sys_txt = EPISTEMIC_V5_CORE + (CHOICE_ENDING if choice else ENDING_REASON)
    elif mode == "audit_v2":
        sys_txt = AUDIT_V2_CORE + (CHOICE_ENDING if choice else ENDING_REASON)
    elif mode == "audit_v3":
        sys_txt = AUDIT_V3_CORE + (CHOICE_ENDING if choice else ENDING_REASON)
    elif mode == "binary_pos":
        sys_txt = BINARY_POS_CORE
    elif mode == "binary_neg":
        sys_txt = BINARY_NEG_CORE
    elif mode == "cot_concise":
        sys_txt = COT_CONCISE_CORE
    else:
        raise ValueError(f"Unknown prompt mode: {mode}")
    return [
        {"role": "system", "content": sys_txt},
        {"role": "user", "content": f"PREMISE:\n{evidence}\n\nHYPOTHESIS:\n{claim}"},
    ]


def build_judge_messages(claim, evidence, label_a, reason_a, label_b, reason_b, *, version="v1"):
    user = (
        f"PREMISE:\n{evidence}\n\n"
        f"HYPOTHESIS:\n{claim}\n\n"
        f"READER A VERDICT: {label_a}\n"
        f"READER A ARGUMENT: {reason_a}\n\n"
        f"READER B VERDICT: {label_b}\n"
        f"READER B ARGUMENT: {reason_b}"
    )
    sys_prompt = SYMMETRIC_JUDGE_V2_SYSTEM if version == "v2" else SYMMETRIC_JUDGE_SYSTEM
    return [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user},
    ]


BFGV_SOUNDNESS_SYSTEM = """You are a rigorous, balanced NLI verification auditor. A first-pass reader has already judged the PREMISE and HYPOTHESIS and reached a decisive verdict (SUPPORTS or REFUTES) with a brief explanation.

Your job is to verify whether that decisive verdict is genuinely sound, OR whether it commits one of six specific formal evidential fallacies that actually leave the hypothesis open (NOT ENOUGH INFO):

1. Attribution / unverified-report fallacy: Treating a rumor, anonymous/tabloid post, quoted subjective opinion, or a party/spokesperson's claim that an internal review or inquiry found p as narrator-confirmed truth of p (or not-p), when the narrator never directly asserts the underlying fact as settled.
2. Non-exclusivity across distinct named individuals: Concluding REFUTES solely because a distinct named individual (e.g., a relative or colleague) won an award/prize, held a role, or performed a repeatable action—even when phrased with "the" or a focus construction—without an explicit exclusivity restriction ("only", "sole", "neither") ruling out the hypothesis's subject.
3. Time-bounded cutoff / recurrence fallacy: Extending a time-bounded statement ("as of [date]", even if it says "only" or "never") to an undated hypothesis or a later date, OR treating a role/state ending or pausing at a given date as proving non-service/non-recurrence in an unstated earlier or later period without permanent exclusion.
4. Unconfirmed plan / schedule fallacy: Treating a plan, intention, first notice, or revised notice as proving that an event actually occurred on the scheduled date or did NOT occur on an earlier notice date, when actual occurrence, attendance, or cancellation is never stated.
5. Converse / partial-sample fallacy: Reversing a one-way rule (A->B does not imply B->A), OR treating a partial inspection (only a subset examined, with none failing) as refuting or proving a universal claim ("all N passed") when the remaining items were simply not examined.
6. Negation-from-absence fallacy: Inferring SUPPORTS or REFUTES for a negated hypothesis when its positive counterpart is actually undetermined by the premise.

CRITICAL GUARDRAILS (do NOT over-reject valid inferences):
- Do NOT overturn a valid verdict based on hyper-literal pedantry, minor wording paraphrases, everyday idioms/understatements, arithmetic/date deductions, natural narrative cause-and-effect, minor spelling typos of a sole entity, or actor substitution in a single specific non-repeatable incident where no second named candidate is introduced.
- You may also correct SUPPORTS <-> REFUTES if the reader clearly inverted polarity or misread an explicit contradiction/entailment.
- If the reader's verdict is supported by the text and commits NONE of fallacies (1)-(6), CONFIRM the reader's verdict.

First inspect the PREMISE directly (do not trust the reader's summary blindly). Write one concise sentence naming either the exact fallacy/error found or why the verdict is confirmed, then end with exactly one line: FINAL: SUPPORTS, FINAL: REFUTES, or FINAL: NOT ENOUGH INFO."""

BFGV_RECOVERY_SYSTEM = """You are a rigorous, balanced NLI evidence-recovery auditor. A first-pass reader judged the PREMISE and HYPOTHESIS as NOT ENOUGH INFO and stated what appears to be missing.

Your job is to carefully re-read EVERY SINGLE SENTENCE of the PREMISE from start to finish to check whether the first-pass reader:
(A) Overlooked a relevant clue buried elsewhere in the premise—such as an indirect paraphrase, idiom, pronoun, comparative reference, relative date linked to an earlier sentence, or exact stated total that actually settles the hypothesis (SUPPORTS or REFUTES); OR
(B) Rejected a clear, genuine ordinary-language entailment or contradiction (via natural paraphrase, everyday idiom/understatement, arithmetic/date deduction, or unambiguous narrative implication) due to hyper-literal pedantry.

CRITICAL GUARDRAILS (do NOT fabricate evidence):
- Do NOT overturn a genuine NOT ENOUGH INFO! Keep NOT ENOUGH INFO if the premise truly relies on an unverified/attributed rumor or party denial, an unconfirmed plan/revised notice, a partial uninspected subset, a one-way rule's converse, a fact about a different named individual without exclusivity, or an unstated time period past a cutoff ("as of [date]") or ended tenure.
- Only change NOT ENOUGH INFO to SUPPORTS or REFUTES when you can cite the specific concrete evidence in the PREMISE that genuinely settles the hypothesis without unwarranted assumptions.

Write one concise sentence stating either the specific recovered evidence/implication or why the gap genuinely remains open, then end with exactly one line: FINAL: SUPPORTS, FINAL: REFUTES, or FINAL: NOT ENOUGH INFO."""


def build_bfgv_soundness_messages(claim, evidence, stage1_label, stage1_reason):
    user = (
        f"PREMISE:\n{evidence}\n\n"
        f"HYPOTHESIS:\n{claim}\n\n"
        f"FIRST-PASS VERDICT: {stage1_label}\n"
        f"FIRST-PASS ARGUMENT: {stage1_reason}"
    )
    return [
        {"role": "system", "content": BFGV_SOUNDNESS_SYSTEM},
        {"role": "user", "content": user},
    ]


def build_bfgv_recovery_messages(claim, evidence, stage1_reason):
    user = (
        f"PREMISE:\n{evidence}\n\n"
        f"HYPOTHESIS:\n{claim}\n\n"
        f"FIRST-PASS VERDICT: NOT ENOUGH INFO\n"
        f"FIRST-PASS CLAIMED GAP: {stage1_reason}"
    )
    return [
        {"role": "system", "content": BFGV_RECOVERY_SYSTEM},
        {"role": "user", "content": user},
    ]


BFGV_V2_SOUNDNESS_SYSTEM = """You are a strict, disciplined NLI structural fallacy auditor. A first-pass reader has already judged the PREMISE and HYPOTHESIS and reached a decisive verdict (SUPPORTS or REFUTES) with a brief explanation.

Your ONLY job is to check whether the first-pass verdict commits one of FIVE specific structural evidential fallacies (F1-F5), OR an outright polarity/factual reversal (POLARITY):

- F1 (Unverified / second-hand attribution): Treating a rumor, anonymous/tabloid post, quoted subjective opinion, or a party/spokesperson's claim that an inquiry or review found p as narrator-confirmed fact about p (or not-p). NOTE: Do NOT trigger F1 when the narrator directly asserts a fact OR directly states that a published review, audit, or investigation established/revealed/demonstrated p.
- F2 (Non-exclusivity across distinct named individuals): Concluding REFUTES solely because a distinct named individual (e.g., a relative, cousin, sibling, or colleague) won an award/prize, held a role, or performed a repeatable action—even when phrased with "the" or a focus construction—without an explicit exclusivity restriction ("only", "sole", "neither") ruling out the hypothesis's subject.
- F3 (Time-bounded cutoff or recurrence): Extending a time-bounded statement ("as of [date]", even if it says "only" or "never") to an undated hypothesis or a later date, OR treating a role/state lasting until or pausing at a given date as proving non-service/non-recurrence in an unstated earlier or later period without permanent exclusion.
- F4 (Unconfirmed plan or revised schedule): Treating a plan, first notice, or revised notice as proving actual occurrence on the scheduled date or non-occurrence on an earlier notice date, when actual occurrence, attendance, or cancellation is NOT confirmed anywhere in the premise. (Check the entire premise first: if actual occurrence on a different date IS stated, F4 does NOT apply.)
- F5 (Converse of one-way rule or partial inspection): Reversing a one-way rule (A->B does not imply B->A), OR treating a partial inspection (only a subset examined, with none failing) as proving or refuting a universal claim ("all N passed") when the remaining items were simply not examined.
- POLARITY (Direct polarity/factual error): The premise directly establishes the OPPOSITE decisive verdict (SUPPORTS <-> REFUTES) from what the first-pass reader chose.

CRITICAL GUARDRAIL — CLOSED TAXONOMY ONLY:
- You are STRICTLY FORBIDDEN from overturning a decisive verdict to NOT ENOUGH INFO for any reason outside F1-F5!
- Do NOT overturn based on general commonsense skepticism, everyday world knowledge, "absence of explicit statement" about ordinary implications, natural paraphrases, idioms/understatements, narrative cause-and-effect, arithmetic/date deductions, or actor substitution in a single specific non-repeatable incident where no second named candidate is introduced.
- If NONE of F1-F5 or POLARITY genuinely applies, you MUST output FALLACY: NONE and CONFIRM the first-pass verdict.

Inspect the full PREMISE directly before deciding. Output exactly three lines:
FALLACY: <NONE | F1 | F2 | F3 | F4 | F5 | POLARITY>
REASON: <one concise sentence>
FINAL: <SUPPORTS | REFUTES | NOT ENOUGH INFO>"""


def build_bfgv_v2_messages(claim, evidence, stage1_label, stage1_reason):
    user = (
        f"PREMISE:\n{evidence}\n\n"
        f"HYPOTHESIS:\n{claim}\n\n"
        f"FIRST-PASS VERDICT: {stage1_label}\n"
        f"FIRST-PASS ARGUMENT: {stage1_reason}"
    )
    return [
        {"role": "system", "content": BFGV_V2_SOUNDNESS_SYSTEM},
        {"role": "user", "content": user},
    ]


BFGV_V3_SOUNDNESS_SYSTEM = """You are a strict, disciplined NLI structural fallacy auditor. A first-pass reader has already judged the PREMISE and HYPOTHESIS and reached a decisive verdict (SUPPORTS or REFUTES) with a brief explanation.

Your ONLY job is to check whether the first-pass verdict commits one of FIVE specific structural evidential fallacies (F1-F5), OR an outright polarity/factual reversal (POLARITY):

- F1 (Unverified / second-hand attribution): Treating a rumor, anonymous/tabloid post, quoted subjective opinion, or a party/spokesperson's claim that an inquiry or review found p as narrator-confirmed fact about p (or not-p). NOTE: Do NOT trigger F1 when the narrator directly asserts a fact OR directly states that a published review, audit, or investigation established/revealed/demonstrated p.
- F2 (Non-exclusivity across distinct named individuals): Concluding REFUTES solely because a distinct named individual (e.g., a relative, cousin, sibling, or colleague) won an award/prize, held a role, or performed a repeatable action—even when phrased with "the" or a focus construction—without an explicit exclusivity restriction ("only", "sole", "neither") ruling out the hypothesis's subject.
- F3 (Time-bounded cutoff or recurrence): Extending a time-bounded statement ("as of [date]", even if it says "only" or "never") to an undated hypothesis or a later date, OR treating a role/state lasting until or pausing at a given date as proving non-service/non-recurrence in an unstated earlier or later period without permanent exclusion.
- F4 (Unconfirmed plan or revised schedule): Treating a plan, first notice, or revised notice as proving actual occurrence on the scheduled date or non-occurrence on an earlier notice date, when actual occurrence, attendance, or cancellation is NOT confirmed anywhere in the premise. (Check the entire premise first: if actual occurrence on a different date IS stated, F4 does NOT apply.)
- F5 (Converse, partial inspection, or closed-world assumption): Reversing a one-way rule (A->B does not imply B->A); treating a partial inspection (only a subset examined, with none failing) as proving or refuting a universal claim ("all N passed"); OR applying a closed-world / negation-as-failure assumption to enumerated facts or conditional rules (treating an unlisted or underivable property/relation P as proving "not P", or feeding an assumed "not P" into another rule—NOTE: do NOT trigger this on everyday commonsense implications in natural prose or narratives, only on closed-world failure-to-derive reasoning over fact/rule sets).
- POLARITY (Direct polarity/factual error): The premise directly establishes the OPPOSITE decisive verdict (SUPPORTS <-> REFUTES) from what the first-pass reader chose.

CRITICAL GUARDRAIL — CLOSED TAXONOMY ONLY:
- You are STRICTLY FORBIDDEN from overturning a decisive verdict to NOT ENOUGH INFO for any reason outside F1-F5!
- Do NOT overturn based on general commonsense skepticism, everyday world knowledge, "absence of explicit statement" about ordinary implications in natural prose, natural paraphrases, idioms/understatements, narrative cause-and-effect, arithmetic/date deductions, or actor substitution in a single specific non-repeatable incident where no second named candidate is introduced.
- If NONE of F1-F5 or POLARITY genuinely applies, you MUST output FALLACY: NONE and CONFIRM the first-pass verdict.

Inspect the full PREMISE directly before deciding. Output exactly three lines:
FALLACY: <NONE | F1 | F2 | F3 | F4 | F5 | POLARITY>
REASON: <one concise sentence>
FINAL: <SUPPORTS | REFUTES | NOT ENOUGH INFO>"""


def build_bfgv_v3_messages(claim, evidence, stage1_label, stage1_reason):
    user = (
        f"PREMISE:\n{evidence}\n\n"
        f"HYPOTHESIS:\n{claim}\n\n"
        f"FIRST-PASS VERDICT: {stage1_label}\n"
        f"FIRST-PASS ARGUMENT: {stage1_reason}"
    )
    return [
        {"role": "system", "content": BFGV_V3_SOUNDNESS_SYSTEM},
        {"role": "user", "content": user},
    ]
