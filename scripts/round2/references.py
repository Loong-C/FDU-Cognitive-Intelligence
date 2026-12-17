"""Small evidence readers for membership, named participants and relative ages."""

import re


YES, NO, UNKNOWN = "SUPPORTS", "REFUTES", "NOT ENOUGH INFO"
NEGATION = re.compile(r"\b(?:not|never|neither|no)\b|n['’]t\b", re.I)
NAME = r"[^\W\d_][\w’'-]*(?: [^\W\d_][\w’'-]*){0,5}"
RELATIVE = re.compile(r"\b(?:brothers?|sisters?|cousins?|siblings?|twins?|relatives?|father|mother|colleagues?|wife|husband|namesake)\b", re.I)
TIME = re.compile(r"\b(?:years?|months?|decades?) (?:later|after(?:ward| that|wards)?|on\b)|\bfollowing year\b", re.I)
AWARD = re.compile(r"\b(?:won|win|wins|secured|earned|recipient|awarded|went to|given to|granted|received|took home|captured|victor\w*|title|prize|founded|established|authored|published|appointed|became|patent|elected|medal|championship|penned|knighted|bestowed|played|playing|cast|lead role|conferred|honou?red)\b", re.I)
AGE = re.compile(r"\b(younger|elder|older|senior|junior) (?:of the (?:two|pair)|one\b)", re.I)
CONTEXT_WORDS = set("a an and as at by for from in is it of on or than that the this to was were with who not did does one among before after year his her their both alongside".split())
YEAR = re.compile(r"\b(?:1[5-9]|20)\d\d\b")
OFFSETS = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split()


def compatible_date(claim, event, introduction):
    target = set(YEAR.findall(claim))
    if not target:
        return True
    absolute = set(YEAR.findall(event))
    if absolute:
        return bool(target & absolute)
    anchor = YEAR.findall(introduction)
    offset = re.search(r"\b(\d+|[a-z]+) years? (?:after that|later|afterwards)\b", event, re.I)
    if len(set(anchor)) == 1 and offset:
        span = offset[1].lower()
        if span.isdigit() or span in OFFSETS:
            delta = int(span) if span.isdigit() else OFFSETS.index(span)
            return str(int(anchor[0]) + delta) in target
    return True


def oriented(value, claim):
    if NEGATION.search(claim):
        return {YES: NO, NO: YES}.get(value, value)
    return value


def words(text):
    return set(re.findall(r"[^\W_]+", text.casefold())) - CONTEXT_WORDS


def names(text):
    text = re.sub(r"['’]s\b", "", text)
    return {w for w in re.findall(r"[^\W\d_][\w'-]*", text) if w[0].isupper() and w.casefold() not in CONTEXT_WORDS}


def membership(claim, sentences):
    kind = re.search(r"\b(children|siblings|offspring|co-hosts)\b", claim, re.I)
    if not kind and re.search(r"\b(?:one of|among)\b", claim, re.I):
        kind = re.search(r"(?:'s|’s) ([a-z]+(?:-[a-z]+)?s)\b", claim)
    if not kind:
        return None
    plain = re.sub(r"^(?:it is (?:not true|false) that|it is not the case that) ", "", claim, flags=re.I)
    plain = re.sub(r"\bnot ", "", plain, flags=re.I).strip(" .")
    match = (re.search(r"^(?:one of|among) .+? (?:is|was) (.*)$", plain, re.I)
             or re.search(r"^(?:one of|among) .+?, (.*?) is one$", plain, re.I)
             or re.search(r"^(.*?) (?:is|was|counts as|belongs to) (?:also |among |one of )", plain, re.I)
             or re.search(r"(?:children|siblings|offspring) (?:is|was|include) (.*)$", plain, re.I))
    if not match:
        return None
    target = match[1].strip(" ,")
    if not names(target) or len(target.split()) > 5:
        return None
    category = {"children": r"child(?:ren)?|sons?|daughters?|offspring", "offspring": r"child(?:ren)?|offspring", "siblings": r"siblings?|brothers?|sisters?"}.get(kind[1].lower(), re.escape(kind[1].rstrip("s")) + "s?")
    membership_word = re.compile(r"\b(?:" + category + r")\b", re.I)
    member_sentences = [s for s in sentences if membership_word.search(s) or re.search(r"^so (?:is|was) |^(?:the )?same (?:applies|goes)", s, re.I)]
    for s in member_sentences:
        if re.search(r"\b" + re.escape(target) + r"\b", s, re.I):
            if re.search(r"rumou?r|alleged|unclear|whether|might|possibly|no evidence", s, re.I):
                continue
            if re.search(r"\b(?:is|was) not (?:one of|among|a child|a sibling)\b", s, re.I):
                return oriented(NO, claim)
            return oriented(YES, claim)
    number_words = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5}
    total, member_names = None, set()
    for s in member_sentences:
        if re.search(r"marriage|relationship|counting only|together|with (?:his|her)|from (?:his|her|the)|by (?:his|her)|that (?:year|season)|during |counting .*only", s, re.I):
            continue
        count = re.search(r"\b(one|two|three|four|five|\d+) (?:" + category + r")\b", s, re.I)
        if not count:
            count = re.search(r"\b(?:total number|number).*?\b(?:is|was) (one|two|three|four|five|\d+)\b", s, re.I)
        if count:
            n = count[1].lower()
            total = number_words.get(n, int(n) if n.isdigit() else None)
            continue
        for p in [r"(?:"+category+r") (?:also )?(?:include|is|was) ("+NAME+r")", r"^(?:In profiles, |Among them (?:was|is) )?("+NAME+r")(?:, too,|,| also)? (?:is|was|counts as) (?:also )?(?:one|among|another|a )", r"^(?:In profiles, )?("+NAME+r"), [^,]+(?:child|sibling),", r"^("+NAME+r"), too,", r"^There (?:is|was) also ("+NAME+r"), another"]:
            found = re.search(p, s)
            if found:
                member = found[1].strip()
                if member[:1].isupper():
                    member_names.add(member.casefold())
                break
    if total is not None and len(member_names) >= total:
        return oriented(NO, claim)
    return UNKNOWN


def person_events(claim, sentences):
    # Identify the participant from the intersection with the introduction. Shared
    # family names are harmless for a first-name reference only if unambiguous.
    anchors = [s for s in sentences if RELATIVE.search(s) and names(s) & names(claim)]
    time_events = [s for s in sentences if TIME.search(s) and AWARD.search(s)]
    age_events = [s for s in sentences if AGE.search(s)]
    relation_reference = re.compile(r"\bnamesake\b|['’]s (?:father|mother|wife|husband)\b", re.I)
    has_role = any(relation_reference.search(s) for s in anchors)
    if not anchors or not (time_events or age_events or has_role):
        return None
    introductions = [s for s in anchors if not AGE.search(s) and not (TIME.search(s) and AWARD.search(s))]
    if not introductions:
        return None
    anchor = max(introductions, key=lambda s: (bool(re.search(r"\b(?:his|her|older|younger|years (?:before|after))\b", s, re.I)), len(names(s) & names(claim))))
    subject = names(anchor) & names(claim)
    if not subject:
        return None
    subject = {x for x in subject if x.lower() not in {"award", "prize", "university", "national", "state"}}
    disambiguated = set(subject)
    for name in subject:
        preceding = re.findall(r"([^\W\d_][\w'-]*)\s+" + re.escape(name) + r"\b", anchor)
        if len({w for w in preceding if w[:1].isupper()}) > 1:
            disambiguated.discard(name)
    title_words = {w.casefold() for w in names(claim) - subject}
    award_words = (words(claim) - {x.casefold() for x in subject}
                   - set("has have had secured win won awarded received given granted recipient took home won captured among accolades prizes been named did does took never false true case become became win was is took held".split()))
    award_words = {w for w in award_words if not w.isdigit()}
    if age_events or has_role:
        # An ordinal identifies the other family member if their relationship and
        # age relative to the claimant are made explicit.
        age = re.search(r"\b(younger|older|elder)\b", anchor, re.I)
        born = re.search(r"\b(?:born|birth)\b.*?\b(before|after)\b", anchor, re.I)
        other_age = None
        if age:
            other_age = "young" if age[1].lower() == "younger" else "old"
        elif born:
            other_age = "old" if born[1].lower() == "before" else "young"
        for s in sentences:
            if re.search(r"\b(?:nomina\w*|shortlist\w*|audience|attend\w*|only member|nobody else|no one else|no other|only one|presented .*?winner)\b", s, re.I):
                continue
            ordinal = AGE.search(s)
            related = bool(award_words & words(s)) and bool(AWARD.search(s)) and title_words <= words(s)
            same_event = re.search(r"(?:do|did) (?:likewise|too|the same)|followed suit|as well", s, re.I)
            if (not related and not same_event) or not compatible_date(claim, s, anchor):
                continue
            if ordinal and other_age and (("young" if ordinal[1].lower() in {"younger","junior"} else "old") != other_age):
                return oriented(YES, claim)
            # Direct first-name credit or a shared credit in the activity clause.
            participants = re.sub(r"\b[^\W\d_][\w-]*['’]s (?:father|mother|wife|husband)\b", "", s, flags=re.I)
            if s != anchor and disambiguated & names(participants) and (related or same_event):
                return oriented(YES, claim)
        return UNKNOWN
    target_gender = re.search(r"\b(his|her)\s+(?:[\w-]+\s+)?(?:brother|sister|cousin|colleague|sibling|relative)\b", anchor, re.I)
    claim_specific = {w for w in names(claim) - subject if w.lower() not in {"year","one"}}
    for s in time_events:
        if not compatible_date(claim, s, anchor):
            continue
        participants = disambiguated & names(s)
        shared = re.search(r"\b(?:each|both)\b", s, re.I)
        pronouns = set(re.findall(r"\b(?:he|she|him)\b", s.lower()))
        pronominal = target_gender and bool(pronouns & ({"she"} if target_gender[1].lower() == "her" else {"he","him"}))
        if not (participants or shared or pronominal):
            continue
        if not (award_words & words(s)):
            continue
        # Specific titles in the claim need grounding even if a generic event is present.
        if claim_specific and not {w.casefold() for w in claim_specific}.issubset(words(s)):
            continue
        return oriented(YES, claim)
    return UNKNOWN


def predict(claim, evidence):
    sentences = re.split(r"(?<=[.!?])\s+", evidence.strip())
    member = membership(claim, sentences)
    if member is not None:
        return member
    return person_events(claim, sentences)
