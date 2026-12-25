"""Hand-written goal-string rules. Inputs: the goal text only. No task params, state, checker or labels.

app_for_goal : app vocabulary = AndroidWorld's open_app name patterns (adb_utils) + a small keyword table
               for system-settings goals that do not name an app.
texts_for_goal: quoted strings, in goal order, then 'named/called/titled/with name/text X' captures.
Both return None/[] when nothing matches; the caller records that as unsupported.
"""
import re
KEYWORD_APPS = {"contact": "contacts", "filesystem": "files"}
SETTINGS_KW = ("wifi", "wi-fi", "bluetooth", "brightness", "volume", "airplane", "do not disturb", "dark mode")

def _vocab():
    from android_world.env import adb_utils
    names = []
    for pat in adb_utils._PATTERN_TO_ACTIVITY.keys():
        names += [p.strip() for p in pat.split("|")]
    return sorted(set(names), key=len, reverse=True)

_VOCAB = None
def app_for_goal(goal):
    global _VOCAB
    if _VOCAB is None: _VOCAB = _vocab()
    g = goal.lower()
    for n in _VOCAB:
        if re.search(r"(?<![a-z0-9_.\-/])" + re.escape(n.lower()) + r"(?![a-z0-9_.\-/])", g):
            return n
    for k, a in KEYWORD_APPS.items():
        if k in g: return a
    if any(k in g for k in SETTINGS_KW):
        return "settings"
    return None

_Q = re.compile(r"""["“'‘]([^"”’\n]{1,200}?)["”’'](?![a-z])""")
_N = re.compile(r"(?:named|called|titled|with (?:the )?(?:name|title|text)|text)\s+([A-Za-z0-9_.@+\- ]{1,60}?)(?=(?:\s+(?:and|with|in|to|at|on|for)\b)|[.,;](?=\s|$)|$)", re.I)
def texts_for_goal(goal):
    out = [m.group(1).strip() for m in _Q.finditer(goal)]
    if not out:
        out = [m.group(1).strip() for m in _N.finditer(goal)]
    return [t for t in out if t]

_PHONE = re.compile(r"\+?\d[\d\s().\-]{6,}\d")
_EMAIL = re.compile(r"[\w.+\-]+@[\w\-]+\.[\w.\-]+")
_NAME_UPPER = r"A-Z\u00C0-\u00D6\u00D8-\u00DE"
_NAME_LOWER = r"a-z\u00DF-\u00F6\u00F8-\u00FF"
_NAME_PART = rf"(?:[{_NAME_UPPER}][{_NAME_LOWER}]+(?:[-'’][{_NAME_UPPER}]?[{_NAME_LOWER}]+)*|[{_NAME_UPPER}][-'’][{_NAME_UPPER}]?[{_NAME_LOWER}]+)"
_NAME = re.compile(rf"\b(?:for|named|called|contact|person)\s+({_NAME_PART}(?:\s+{_NAME_PART})+)")
_NAME_TRIGGER_RE = re.compile(r"\b(?:for|named|called|contact|person)\s+", re.I)
_CAMEL_RE = re.compile(r"([a-z0-9])([A-Z])")


def _label_tokens(label):
    parts = []
    for raw in (label or "").split():
        if ":id/" in raw:
            raw = raw.split(":id/", 1)[1]
        raw = _CAMEL_RE.sub(r"\1 \2", raw)
        parts.extend(t for t in re.split(r"[^a-z0-9]+", raw.lower()) if t)
    return set(parts)


def _is_unicode_name_part(tok):
    segs = re.split(r"[-'’]", tok)
    if not segs or any(not s for s in segs):
        return False
    first = segs[0]
    if not (first[0].isupper() and all(ch.isalpha() for ch in first)):
        return False
    if len(segs) == 1 and len(first) < 2:
        return False
    return len(segs[-1]) >= 2 and all(all(ch.isalpha() for ch in s) for s in segs[1:])


def _extract_person_name(goal):
    m = _NAME.search(goal or "")
    if m:
        return m.group(1)
    for tm in _NAME_TRIGGER_RE.finditer(goal or ""):
        tail = (goal or "")[tm.end():]
        parts = []
        for raw in tail.split():
            tok = raw.rstrip(".,;:!?\"'”’)")
            if _is_unicode_name_part(tok) and tok == raw.rstrip(".,;:!?"):
                parts.append(tok)
                if tok != raw:
                    break
            else:
                break
        if len(parts) >= 2:
            return " ".join(parts)
    return None


def field_values(goal):
    """Typed values found in the goal: quoted strings (ordered), phone, email, person name."""
    v = {"quoted": texts_for_goal(goal), "phone": None, "email": None, "name": None}
    m = _EMAIL.search(goal);  v["email"] = m.group(0) if m else None
    m = _PHONE.search(goal);  v["phone"] = m.group(0).strip() if m else None
    v["name"] = _extract_person_name(goal)
    return v


def value_for_field(goal, label, used, extra_slots=None, n_editable=None):
    """label: the editable field's own text/description/hint/resource id (lowercased inside).
    Returns a string or None (unsupported). `used` is a set of already-typed values."""
    l = (label or "").lower(); ltoks = _label_tokens(label); v = field_values(goal)
    def pick(x): return x if x and x not in used else None
    is_type_or_label = bool({"label", "type"} & ltoks)
    if "email" in l and not is_type_or_label: return pick(v["email"])
    if ("phone" in l or "number" in l) and not is_type_or_label and not ({"servings", "portions", "count", "items", "quantity"} & ltoks):
        return pick(v["phone"])
    is_first = "first" in l or "fname" in ltoks or ("given" in ltoks and "name" in ltoks)
    is_last = (
        ("last" in l and "name" in l)
        or "surname" in ltoks
        or "lname" in ltoks
        or "lastname" in ltoks
        or ("family" in ltoks and "name" in ltoks)
        or (l.strip() == "family")
    )
    if v["name"] and is_first and not is_last: return pick(v["name"].split()[0])
    if v["name"] and is_last and not is_first: return pick(v["name"].split()[-1])
    if v["name"] and "name" in l and not is_type_or_label and not v["quoted"]:
        if not ({"file", "filename", "folder", "title", "category", "recipe", "expense", "event"} & ltoks):
            return pick(v["name"])
    has_quotes = bool(_Q.search(goal))
    if extra_slots:
        import param_extractor as _pe
        matched = _pe.match_label_to_slots(label, extra_slots, used, n_editable=n_editable)
        if matched is not None:
            return matched
        if _pe._matches_used_slot(label, extra_slots, used):
            return None
        slot_norms = {" ".join(_pe._norm_tokens(str(sv))) for sv in extra_slots.values()}
        used_slot_norms = [
            " ".join(_pe._norm_tokens(str(sv)))
            for sv in extra_slots.values()
            if _pe.is_value_used(sv, used)
        ]
        if has_quotes and n_editable is not None and n_editable > 1:
            for q in v["quoted"]:
                if q in used or _pe.is_value_used(q, used):
                    continue
                if " ".join(_pe._norm_tokens(q)) not in slot_norms:
                    return q
            return None
        for q in v["quoted"]:
            if q in used or _pe.is_value_used(q, used):
                continue
            q_norm = " ".join(_pe._norm_tokens(q))
            if q_norm and any(q_norm in usn for usn in used_slot_norms):
                continue
            return q
        return None
    for q in v["quoted"]:
        if q not in used: return q
    return None
