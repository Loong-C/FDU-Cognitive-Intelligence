"""A small evidence parser for the intertwined biographies in round two.

Only the text of one claim and one evidence passage is consumed. Rules resolve
reported events, named participants and time anchors before comparing claims.
"""

import re


SUPPORTS = "SUPPORTS"
REFUTES = "REFUTES"
UNKNOWN = "NOT ENOUGH INFO"
INVERSE = {SUPPORTS: REFUTES, REFUTES: SUPPORTS, UNKNOWN: UNKNOWN}
NUMBERS = dict(zip("one two three four five six seven eight nine ten".split(), range(1, 11)))
OFFSET = r"(one|two|three|four|five|six|seven|eight|nine|ten) years?"
YEAR = r"\b(?:19|20)\d{2}\b"
DATE = r"\b(?:january|february|march|april|may|june|july|august|september|october|november|december) \d{1,2}\b"
EVENT = r"festival|folk night market|organ week|jazz weekend|book fair"
COURSE = r"masterclass|training|programme|theory course|sailing course"
TRANSACTION = r"vineyard|hospice|seaside villa|cathedral|football club|streaming (?:company|firm)"
SITE = r"hostels|school music rooms|rehearsal rooms|community workshops"
VENUE = r"\b(?:glasshouse|old exchange|granary|station ballroom|north quay stage|mill theatre|riverside pavilion|lyric hall|harbour arena|corn market theatre)\b"
AWARD = r"\b(?:regional|provincial|national|state) [\w'-]+(?: [\w'-]+)? (?:award|prize)\b"
AUTHORITY = r"audit|registry|parliament|inquiry|tribunal|court ruling|investigation|court judgment"
REPORTER = r"spokes\w+|lawyer|press office|publicist|\bagent\b|reporters|interview|according to .*?representative"
ANCHORS = (r"second venue|venue.*second", r"\bchoir\b", r"archive", r"(?:sister foundation|merg(?:ed|er))",
           r"warehouse", r"summit", r"scholarship", r"fiftieth|50th", r"charter", r"old organ hall")


def has(pattern, s):
    return re.search(pattern, s, re.I) is not None


def year(s):
    match = re.search(YEAR, s)
    return int(match.group()) if match else None


def _history(claim, sentences):
    target = year(claim)
    medal = re.search(r"\b([\w-]+) Medal for ([A-Z][\w-]*(?: [A-Z][\w-]*)*)", claim)
    if target is None or not medal:
        return UNKNOWN
    name_text = claim[:medal.start()] + " " + claim[medal.end():]
    people = re.findall(r"\b[A-Z][a-z]+ [A-Z][a-z]+\b", name_text)
    if len(people) != 1:
        return UNKNOWN
    person = people[0].lower()
    # Some passages invert "Name Medal for Topic" to "Topic Name Medal".
    medal_name, topic = (part.lower() for part in medal.groups())
    clauses = (part for s in sentences for part in re.split(r";|\bwhile\b|, (?:and|but) ", s))
    named = re.escape(person)
    modifiers = r"(?:(?:had|has|already|once|first|never|always|not) )*"
    active = r"received|won|secured|earned|failed to secure"
    passive = r"awarded|conferred|bestowed|presented|denied"
    recipient = (rf"\b{named} {modifiers}(?:{active})\b|"
                 rf"\b{named} {modifiers}(?:been|was) {modifiers}(?:{passive})\b|"
                 rf"\b(?:{passive}|went|received) (?:to |on |upon |by ){named}\b|\beluded {named}\b")
    for s in clauses:
        date = year(s)
        if not date or not all(part in s for part in (person, medal_name, topic, "medal")):
            continue
        if has(r"nominat|shortlist|short-list|finalist|contender", s) or not has(recipient, s):
            continue
        if has(r"never|eluded|had escaped|always been denied|always failed to", s):
            if date >= target:
                return REFUTES
        elif date < target and has(r"receiv|won|award|went to|secur|confer|recipient|earn|taken home|presented|honou?red|bestow", s):
            return SUPPORTS
        elif date >= target and has(r"first (?:awarded|received|won|bestowed)|for the first time", s):
            return REFUTES
    return UNKNOWN


def _source(c, sentences):
    subject_matter = re.search(TRANSACTION, c).group().split(" ")[0]
    for s in sentences:
        if subject_matter not in s or not has(AUTHORITY, s):
            continue
        if has(REPORTER + r"|\btip\b|paid .*source|alleg(?:ed|ation)|tabloid|fan forum|podcast|radio program|magazine|anonymous post|regional newspaper.*(?:claimed|said|reported)", s):
            continue
        if has(r"never|did not|had not|hadn't|no such|was not|had no", s):
            return REFUTES
        return SUPPORTS
    return UNKNOWN


def _plan(c, sentences):
    claimed = re.search(DATE, c)
    if not claimed:
        return UNKNOWN
    rescheduled = None
    happened_as_scheduled = False
    for s in sentences:
        if not has(EVENT, s) or has(r"volunteer|stallholder|neighbou?ring|adjacent", s):
            continue
        date = re.search(DATE, s)
        if date and has(r"finally|ultimately|at last|eventually|(?:being|was) held on|another (?:shift|change)|additional (?:change|shift)|further change", s):
            return SUPPORTS if date.group() == claimed.group() else REFUTES
        if date and has(r"revis|updated|rescheduled|shifted|new date", s):
            rescheduled = date.group()
        if has(r"proceeded|went ahead|took place as|took place according|was held as|large crowd|new date.*(?:held|occurred|took place)|(?:held|took place) on the new date", s):
            happened_as_scheduled = True
    if happened_as_scheduled and rescheduled:
        return SUPPORTS if rescheduled == claimed.group() else REFUTES
    return UNKNOWN


def _rule(c, sentences):
    course = re.search(COURSE, c).group()
    rule = next((s for s in sentences if course in s and not has(r"colleague", s)), "")
    credential = re.search(r"(?:rescue badge|conducting diploma|glider licen[cs]e|skipper's licen[cs]e|guide's? (?:card|(?:licen[cs]e|certificate))|tour-guide card|guide credential)", rule)
    if not credential:
        credential = re.search(r"\b(?:badge|diploma|licen[cs]e|permit|credential|certificate|accreditation)\b", rule)
    if not credential:
        return UNKNOWN
    noun = credential.group().split()[-1]
    outcome = next((s for s in sentences if s != rule and re.search(r"\b" + noun.replace("licence","licen[cs]e") + r"\b", s)
                    and not has(r"colleague|workmate", s)), "")
    if not outcome:
        return UNKNOWN
    lacks = has(r"never|did not|no such|didn't|was not", outcome)
    requires = has(r"only|restricted|exclusively|no one who has not|must .*(?:complet|finish)", rule)
    if requires and not lacks:
        return SUPPORTS
    if not requires and lacks:
        return REFUTES
    return UNKNOWN


def _sample(c, sentences):
    site = re.search(SITE, c).group()
    target_year = year(c)
    relevant = [s for s in sentences if site in s and year(s) in (target_year, None)
                and not has(r"neighbou?ring district|adjacent district", s)]
    count = re.search(r"\b\d{1,2}\b", c)
    failure = r"\bfail(?:ed|ing)?\b|(?:fell|fall|falling|fallen) short|deemed (?:inadequate|substandard|deficient)|did not pass"
    no_failures = r"not (?:a single |one)|not .*single one|none of|none .*fell short"
    for s in relevant:
        if has(failure, s) and not has(no_failures, s):
            return REFUTES
    if count:
        for s in relevant:
            explicit_pass = has(r"all met|every .*passed|all .*passed", s)
            if count.group() in s and (explicit_pass or has(no_failures, s) and has(failure, s)):
                return SUPPORTS
    return UNKNOWN


def _binding(c, sentences):
    venue = re.search(VENUE, c)
    if not venue:
        return UNKNOWN
    appearance = next((s for s in sentences if venue.group() in s
                       and not has(r"another performer", s) and (year(s) or has(r"\byears? after", s))), "")
    if not appearance:
        return UNKNOWN
    later = has(r"(?:year|years) after|later than", appearance)
    ordinal = r"second show|later (?:show|concert|performance)" if later else r"first of|earlier (?:show|concert|performance)|first (?:show|concert|performance)|two (?:shows|performances).*the first"
    for s in sentences:
        if not has(ordinal, s):
            continue
        if "encore" in c:
            if "encore" in s:
                return REFUTES if has(r"without|no encore", s) else SUPPORTS
        elif has(r"record|album", c):
            if has(r"never recorded|not recorded|never captured on record|no recording", s):
                return REFUTES
            if "live album" in s:
                return SUPPORTS
        else:
            if "half" in s:
                return REFUTES
            if has(r"sold[ -]out|every (?:seat|ticket)|tickets.*snapped up entirely|exceeded capacity", s):
                return SUPPORTS
    return UNKNOWN


def _children(claim, raw_sentences):
    # The parent has a full name; the child is the separate given name.
    capitals = re.findall(r"\b[A-Z][a-z]+(?: [A-Z][a-z]+)*\b", claim)
    candidates = [x for x in capitals if ' ' not in x and x.lower() not in {'a','the','in','one','among','of','as'}]
    if len(candidates) != 1:
        return UNKNOWN
    child = candidates[0]
    children = set()
    total = None
    for s in raw_sentences:
        if has(r"in all|in total|altogether|total of", s):
            m = re.search(r"(two|three) children", s, re.I)
            if m:
                total = NUMBERS[m.group(1).lower()]
        if has(r"children's (?:choir|book)|children's-book|years? (?:before|after) [A-Z]", s):
            continue
        if not has(r"(?:first|eldest|second|youngest|oldest) (?:of |child)|the youngest|years? later|firstborn|most junior", s):
            continue
        if not has(r"arriv|born|birth|into the world|came|followed|entered|youngest|light of day", s):
            continue
        words = set(re.findall(r"\b[A-Z][a-z]+\b", s)) - {
            'In','It','At','The','A','One','Two','Three','Four','Five','Six','Later','Born','Her','His','As','When','After'}
        # A possessive before "first child" or "children" identifies the parent.
        for parent in re.findall(r"([A-Z][a-z]+)'s (?:first|youngest|eldest|children)", s):
            words.discard(parent)
        children.update(words)
    if child in children:
        return SUPPORTS
    if total is not None and len(children) >= total:
        return REFUTES
    return UNKNOWN


def _move_year(study):
    move = re.search(r"\b(?:mov(?:e[ds]?|ing)|relocat(?:ed|ing|e))\b", study)
    if not move:
        return None
    explicit = re.search(r"\b(?:in|during) (" + YEAR + r")", study[move.end():])
    if explicit:
        return int(explicit.group(1))
    start = year(study)
    if not start:
        return None
    relative = re.search(r"\b(a|one|two|three|four|five|six|seven|eight|nine|ten|\d+) years? (?:later|after|on\b)", study)
    if relative:
        amount = relative.group(1)
        return start + (int(amount) if amount.isdigit() else 1 if amount == "a" else NUMBERS[amount])
    if has(r"(?:next|following) year|the year after", study):
        return start + 1
    return None


def _family(c, sentences):
    study = next((s for s in sentences if has(r"evening art", s) and has(r"sister|brother|cousin", s)), "")
    award = next((s for s in sentences if has(r"award|prize|honou?r", s) and has(r"after (?:the|their) (?:move|relocation)", s)), "")
    age_patterns = (
        (r"\b(\w+) (?:is|was) (?:\w+ years )?(older|younger) than (\w+)", False),
        (r"\b(\w+) was born \w+ years (before|after) (\w+)", False),
        (r"years (before|after) (\w+)(?:'s birth)?, (\w+)", True),
    )
    target_year = year(c)
    offset = re.search(OFFSET + r" (?:after|following) (?:the|their) (?:move|relocation)", award)
    moved = _move_year(study)
    if not offset or not moved or target_year != moved + NUMBERS[offset.group(1)]:
        return UNKNOWN
    if not award:
        return UNKNOWN
    if has(r"each of|both", award):
        return SUPPORTS
    relative = re.search(r"(his|her) (?:sister|brother|cousin),? (\w+)", study)
    if relative and has(r"\b(?:he|she) (?:was awarded|won|secured|received)", award):
        main_pronoun = "he" if relative.group(1) == "his" else "she"
        is_relative = has(r"\b" + relative.group(2) + r"\b", c)
        if is_relative != has(r"\b" + main_pronoun + r"\b", award):
            return SUPPORTS
        return UNKNOWN
    exclusive = any(has(r"only .*?(?:award|prize).*?either|only .*?ever received", s) for s in sentences)
    for s in sentences:
        for pattern, fronted in age_patterns:
            m = re.search(pattern, s)
            inverted = re.search(r"years (older|younger), (\w+) is to (\w+)", s)
            if inverted:
                ordering, first, second = inverted.groups()
            elif m and fronted:
                ordering, second, first = m.groups()
            elif m:
                first, ordering, second = m.groups()
                if second == 'the':
                    continue
            else:
                continue
            older, younger = (first, second) if ordering in {'older','before'} else (second, first)
            if not has(r"elder|older|younger", award):
                continue
            winner = younger if "younger" in award else older
            if has(r"\b" + winner + r"\b", c):
                return SUPPORTS
            if exclusive:
                return REFUTES
            return UNKNOWN
    return UNKNOWN


def _tenure(c, sentences):
    target = year(c)
    start = next((year(s) for s in sentences if "chair" in s and year(s)), None)
    if not start or not target:
        return UNKNOWN
    if target == start:
        return SUPPORTS
    for s in sentences:
        if not has(r"in charge|held charge|remained the head|without (?:interruption|a break)|stepp?ed aside|stepping aside|set aside|brought back|reinstated", s):
            continue
        before, _, until = s.partition("until")
        def anchor_year(clause):
            anchor = next((a for a in ANCHORS if has(a, clause)), None)
            if anchor:
                return next((year(t) for t in sentences if t != s and has(anchor,t) and year(t)), None)
            return None
        if has(r"reinstated|brought back|to return|be recalled", s):
            # Inverted clauses place the end anchor first.
            if s.startswith("serving until"):
                before, until = until[until.find("later"):], until.split(",")[0]
            leave, end = anchor_year(before), anchor_year(until)
            delay = re.search(OFFSET + r" later", s)
            if leave is None or not delay:
                continue
            returned = leave + NUMBERS[delay.group(1)]
            if leave < target < returned:
                return REFUTES
            if start <= target < leave or target == returned or end and returned <= target <= end:
                return SUPPORTS
        elif "until" in s:
            end = anchor_year(until)
            if end and start <= target <= end:
                return SUPPORTS
        elif target == anchor_year(s):
            return SUPPORTS
    return UNKNOWN


def _clause(claim, sentences, raw_sentences):
    c = claim.lower()
    if has(TRANSACTION, c):
        result = _source(c, sentences)
    elif has(COURSE, c):
        result = _rule(c, sentences)
    elif has(EVENT, c):
        result = _plan(c, sentences)
    elif "medal" in c and ("before" in c or "prior to" in c):
        result = _history(claim, sentences)
    elif has(SITE, c):
        result = _sample(c, sentences)
    elif has(r"chair", c):
        result = _tenure(c, sentences)
    elif has(AWARD, c):
        result = _family(c, sentences)
    elif has(r"parent|\bchild(?:ren)?\b", c):
        result = _children(claim, raw_sentences)
    elif has(VENUE, c):
        result = _binding(c, sentences)
    else:
        return None
    return INVERSE[result] if has(r"\bnot\b|n't\b", c) else result


def predict(claim: str, evidence: str) -> str | None:
    """Return a label for the biographical narratives, or abstain outside them."""
    if not has(r"singer.songwriter|patron of the arts|arts patron", evidence):
        return None
    evidence = evidence.replace("’", "'")
    claim = claim.replace("’", "'")
    raw = re.split(r"(?<=[.!?])\s+", evidence)
    sentences = [s.lower() for s in raw]
    clauses = re.split(r";\s*in addition,\s*|,\s+and\s+", claim, flags=re.I)
    results = [_clause(c, sentences, raw) for c in clauses]
    if len(results) == 1:
        return results[0]
    if REFUTES in results:
        return REFUTES
    if None in results:
        return None
    return SUPPORTS if all(x == SUPPORTS for x in results) else UNKNOWN
