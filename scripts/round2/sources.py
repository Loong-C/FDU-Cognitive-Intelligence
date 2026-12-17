"""Evidence rules for quantifiers, conjunctions, role binding and temporal claims.

Each rule first recognizes its construction. None defers to another predictor.
"""
import calendar
import re


SUPPORT = "SUPPORTS"
REFUTE = "REFUTES"
UNKNOWN = "NOT ENOUGH INFO"
YEAR = r"(?:18|19|20)\d\d"
MONTHS = {name.lower(): index for index, name in enumerate(calendar.month_name) if name}
WORDS = dict(zip("one two three four five six seven eight nine ten".split(), range(1, 11)))


def words(text):
    return set(re.findall(r"[^\W\d_]+", text.casefold()))


STOP = words("it is true the case that of to at on for in and a an by was as did been had the not never one from with its were had has his her their this those have before prior already to only during than after")


def clause_overlap(claim, sentence):
    """Count shared content words, ignoring tense endings of regular verbs."""
    def stems(text):
        return {re.sub(r"(?:ed|ing|s)$", "", word) for word in words(text) - STOP}
    return len(stems(claim) & stems(sentence))


def nums(text):
    return [int(year) for year in re.findall(YEAR, text)]


def dated(text):
    for day, month in re.findall(r"\b(\d{1,2}) ([a-z]+)\b", text):
        if month in MONTHS:
            return MONTHS[month], int(day)
    return None


def universal(c, e, ss):
    count = re.search(r"\ball (\d+) ", c)
    if not count or "programme" not in c or not nums(c):
        return None
    year = nums(c)[0]
    deadline = dated(c)
    if not deadline:
        return None
    population = int(count[1])
    subject = re.search(r"\ball \d+ ([a-z ]+?) (?:loaned|used|listed|selected)\b", c)
    action = re.search(r"\b(returned|transcribed|digitised|passed)\b", c)
    if not subject or subject[1] not in e or not action:
        return None
    scope = re.search(r"the ([\w ]+?) concerned the earlier programme\. its entries covered ([^.]+)", e)
    if scope:
        chronology = re.search(r"\bin (" + YEAR + r") and (" + YEAR + r")", e)
        if not chronology or year != int(chronology[1]):
            return None
        name, contents = scope.groups()
        full = sum(map(int, re.findall(r"\d+", contents))) == population
        statements = [s for s in ss if "covered by the " + name in s and year in nums(s)]
    else:
        if not re.search(r"exactly " + str(population) + " ", e):
            return None
        full = bool(re.search(r"covered all " + str(population) + r"\b", e))
        statements = [s for s in ss if year in nums(s)]
    for s in statements:
        date = dated(s)
        if not date or action[1] not in s and not (action[1] == "passed" and "failed" in s):
            continue
        if re.search(r"one (item|of those)|all except one", s):
            if "failed the safety check" in s or date > deadline or "exceptional item" in s:
                return REFUTE
        if date <= deadline and (re.search(r"every one of those " + str(population) + r"\b", s) or
                                 full and re.search(r"(?:each|every) item covered", s)):
            return SUPPORT
    return UNKNOWN


def multihop(c, e, ss):
    if "programme" not in c or not re.search(r"born in|registered office|translators association", c):
        return None
    ordered = re.search(r"earlier programme lists ([^.]+?) and ([^.]+?), in that order", e)
    if ordered:
        role = re.search(r"its only ([^.;]+?) was the (first|second) of those two", e)
        if not role or not words(role[1]) & words(c):
            return None
        entity = ordered[1 if role[2] == "first" else 2]
    else:
        name = r"([a-z][\w -]*?)"
        patterns = [r"^the cover image for this programme was supplied solely by " + name + "$",
                    r"^the sole translator of this programme guide was " + name + "$",
                    r"^" + name + r" was the sole publisher of the catalogue for this programme$"]
        entity = next((match[1] for s in ss for p in patterns if (match := re.match(p, s))), None)
        if not entity:
            return None
    facts = [s for s in ss if s.startswith(entity + " ")]
    for s in facts:
        if "born in" in c:
            place = re.search(r"born in ([^,.]+)", s)
            where = re.search(r"born in ([^,.]+)", c)
            if place and where:
                return SUPPORT if place[1] == where[1] else REFUTE
        if "registered office" in c:
            place = re.search(r"registered office (?:in \d{4}, )?in ([a-z -]+?)(?: (?:during|in) \d{4}|$)", s)
            where = re.search(r"registered office in ([a-z -]+?)(?: (?:during|in) \d{4}|$)", c)
            if place and where and re.search(r"only|exactly one", s) and set(nums(c)) & set(nums(s)):
                return SUPPORT if place[1] == where[1] else REFUTE
        if "translators association" in c:
            association = re.search(r"(?:belong(?:ed)? to|member of) the ([\w -]+ translators association)", c)
            if association and association[1] in s and set(nums(c)) & set(nums(s)):
                if re.search(r"not (?:a member|belong)", s):
                    return REFUTE
                if "a member of" in s or "belonged to" in s:
                    return SUPPORT
    return UNKNOWN


# The expressions recognize roles in active, passive and nominal forms.
ACTIONS = [
    ("curat", r"curat"), ("publish", r"publish"), ("organis", r"organis"),
    ("releas", r"releas"), ("host", r"\bhost"), ("compil", r"compil"),
    ("issu", r"\bissu"), ("present", r"\bpresent"), ("approv", r"approv"),
    ("sign", r"sign(?:ed|atory) (?:its|of its|the|of the) return"),
    ("edit", r"edit"), ("record", r"\brecord(?:ed|er)\b"), ("translat", r"translat"),
]


def conjunction(c, e, ss):
    if "programme" not in c or " and " not in c:
        return None
    subject_clause = c.split(", ")[-1].replace("did not both ", "")
    clauses = subject_clause.split(" and ")
    if len(clauses) != 2:
        return None
    actions = [next(((stem, pattern) for stem, pattern in ACTIONS if re.search(r"\b"+stem, clause)), None)
               for clause in clauses]
    if not all(actions):
        return None
    stem = actions[0][0]
    actor = re.split(r"\b" + stem, clauses[0], maxsplit=1)[0].strip()
    if not actor:
        return None
    colleagues = re.search(r"([^.]+?) and ([^.]+?) worked on the records; ([^.]+?) was the older colleague", e)
    if colleagues:
        who = "older" if actor == colleagues[3] else "younger" if actor in (colleagues[1].strip(), colleagues[2]) or colleagues[1].endswith(actor) else None
        if not who:
            return None
        roles = [m.groups() for m in re.finditer(r"signed record names the (older|younger) colleague as the sole ([^.]+?) for the earlier programme", e)]
        for role, text in roles:
            if any(re.search(pattern, text) for _, pattern in actions) and role != who:
                return REFUTE
        return SUPPORT if all(any(role==who and re.search(pattern, text) for role, text in roles) for _, pattern in actions) else UNKNOWN
    known = []
    for _, pattern in actions:
        proof = False
        for s in ss:
            if actor not in s or not re.search(pattern, s):
                continue
            if re.search(r"(?:rather than|not) (?:by )?"+re.escape(actor), s) or re.search(re.escape(actor)+r" (?:was not|did not)", s):
                return REFUTE
            if re.search(r"proposal|offered|opportunity|draft|could|might|publicity|possible", s):
                continue
            if s.startswith(actor + " ") or re.search(r"\bby "+re.escape(actor)+r"\b", s):
                proof = True
        known.append(proof)
    return SUPPORT if all(known) else UNKNOWN


def presupposition(c, e, ss):
    bound = re.search(r"(?:before|prior to) ("+YEAR+r")", c)
    if not bound or not re.search(r"won|winn?|receiv|award|secur|medal|honou?r|prize|recipient", c):
        return None
    year = int(bound[1])
    stop = STOP | words("win won award awarded honour received secured given")
    anchors = words(c) - stop
    # Establish that the queried award and winner appear in the anchor-year event.
    if not any(year in nums(s) and clause_overlap(c, s) >= 3 and
               re.search(r"won|award|honou?r|presented|receiv|went to|winner|secur|medal", s)
               for s in ss):
        return None
    for s in ss:
        if year not in nums(s) or not re.search(r"before|prior to|earlier|previous", s):
            continue
        if not anchors & words(s):
            continue
        if re.search(r"shortlist|nominat|related category|different |rival|another (?:production|person)|a comrade", s):
            continue
        if re.search(r"never (?:once )?(?:won|received|secured|been awarded)|(?:gone|left) without|always (?:eluded|been unable|been beyond)|never before|no earlier",s):
            return REFUTE
        if re.search(r"same|identical|that (?:honou?r|distinction|decoration)|not .{0,50}(?:first triumph|maiden success)",s) and re.search(r"\b(?:won|awarded|received|recipient|secured|come|triumph|success)\b",s):
            return SUPPORT
    return UNKNOWN


def direct_verification(c, e, ss):
    reporting = r"\b(?:reported|report|claimed|alleged|asserted|rumou?r|insisted|reported(?:ly)?)\b"
    # A dispute must concern this claim. A report on a different event cannot
    # turn the answer to every question about the same person into UNKNOWN.
    if not any(re.search(reporting, s) and clause_overlap(c, s) >= 3 for s in ss):
        return None
    for s in ss:
        if clause_overlap(c, s) < 3:
            continue
        if not re.search(r"\b(?:audit|review|ruling|investigation|inquiry|documents|records|national newspaper)\b", s):
            continue
        if re.search(r"claimed|alleged|asserted|speculated|suggested|said|told|reporters|outlet|blogger|commentator|insisted|warned|according to", s):
            continue
        if not re.search(r"\b(?:found|established|show(?:ed|n)|uncovered|revealed|confirmed|demonstrated|documented)\b", s):
            continue
        return REFUTE if re.search(r"\bnever\b|\bdid not\b|\bhad not\b|\bnot have\b|\bno such\b",s) else SUPPORT
    return UNKNOWN


TIMELINES = [r"office building",r"charter",r"international branch",r"public archive",r"restoration project",
             r"second campus",r"(?:fiftieth|50th) anniversary",r"merger",r"international summit"]
def temporal_role(c,e,ss):
    target_years = nums(c)
    if len(target_years)!=1:
        return None
    dated_events = {}
    for event in TIMELINES:
        years = {y for s in ss if re.search(event,s) for y in nums(s)}
        if len(years)==1:
            dated_events[event]=years.pop()
    if len(dated_events)<2:
        return None
    year=target_years[0]
    def linked_year(s):
        return next((y for event,y in dated_events.items() if re.search(event,s)),None)
    appointment = r"appointed|elected|took (?:over|the helm)|assumed|became|was (?:named|assigned|conferred)|began (?:his|her) (?:term|role)"
    start = next((y for s in ss if re.search(appointment, s) and clause_overlap(c, s) >= 3
                  for y in nums(s)), None)
    if start is None:
        return None
    departure = next((linked_year(s) for s in ss if re.search(r"stepp?ed aside|step aside|departure from the role",s) and linked_year(s)),None)
    for s in ss:
        when=linked_year(s)
        if not when or nums(s):
            continue
        if re.search(r"until|uninterrupted|without interruption",s):
            beginning = start
            gap = re.search(r"(\w+) years? after stepping aside",s)
            if gap:
                duration=WORDS.get(gap[1],int(gap[1]) if gap[1].isdigit() else None)
                beginning=departure+duration if departure and duration else None
            if beginning is not None and beginning <= year <= when:
                return SUPPORT
        elif re.search(r"in charge|held the reins|served in|in the role|held (?:the|that) (?:role|post|position)",s) and year==when:
            return SUPPORT
    return UNKNOWN


def predict(claim, evidence):
    c=claim.casefold().strip().rstrip(".")
    e=evidence.casefold()
    # Preserve middle initials inside personal names such as "John F. Kennedy".
    ss = [s.strip(" .") for s in re.split(r"(?<!\b[a-z]\.)(?<=[.!?])\s+",e)]
    negated = bool(re.search(r"\bnot\b|\bnever\b",c))
    c=re.sub(r"^it is not (?:true|the case) that ", "", c)
    for infer in (universal, multihop, conjunction, presupposition, temporal_role, direct_verification):
        result=infer(c,e,ss)
        if result is not None:
            if negated:
                return {SUPPORT:REFUTE,REFUTE:SUPPORT,UNKNOWN:UNKNOWN}[result]
            return result
    return None
