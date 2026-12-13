"""Hand-written goal-string rules. Inputs: the goal text only. No task params, state, checker or labels.

app_for_goal : app vocabulary = AndroidWorld's open_app name patterns (adb_utils) + a small keyword table
               for system-settings goals that do not name an app.
texts_for_goal: quoted strings, in goal order, then 'named/called/titled/with name/text X' captures.
Both return None/[] when nothing matches; the caller records that as unsupported.
"""
import re
KEYWORD_APPS = {"contact": "contacts"}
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
        if re.search(r"(?<![a-z0-9])" + re.escape(n.lower()) + r"(?![a-z0-9])", g):
            return n
    for k, a in KEYWORD_APPS.items():
        if k in g: return a
    if any(k in g for k in SETTINGS_KW):
        return "settings"
    return None

_Q = re.compile(r"""["“'‘]([^"”’\n]{1,200}?)["”’'](?![a-z])""")
_N = re.compile(r"(?:named|called|titled|with (?:the )?(?:name|title|text)|text)\s+([A-Za-z0-9_.@+\- ]{1,60}?)(?=(?:\s+(?:and|with|in|to|at|on|for)\b)|[.,;]|$)", re.I)
def texts_for_goal(goal):
    out = [m.group(1).strip() for m in _Q.finditer(goal)]
    if not out:
        out = [m.group(1).strip() for m in _N.finditer(goal)]
    return [t for t in out if t]

_PHONE = re.compile(r"\+?\d[\d\s().\-]{6,}\d")
_EMAIL = re.compile(r"[\w.+\-]+@[\w\-]+\.[\w.\-]+")
_NAME = re.compile(r"(?:for|named|called|contact|person)\s+((?:[A-Z][a-z]+)(?:\s+[A-Z][a-z]+)+)")

def field_values(goal):
    """Typed values found in the goal: quoted strings (ordered), phone, email, person name."""
    v = {"quoted": texts_for_goal(goal), "phone": None, "email": None, "name": None}
    m = _EMAIL.search(goal);  v["email"] = m.group(0) if m else None
    m = _PHONE.search(goal);  v["phone"] = m.group(0).strip() if m else None
    m = _NAME.search(goal);   v["name"] = m.group(1) if m else None
    return v

def value_for_field(goal, label, used, extra_slots=None, n_editable=None):
    """label: the editable field's own text/description/hint/resource id (lowercased inside).
    Returns a string or None (unsupported). `used` is a set of already-typed values."""
    l = (label or "").lower(); v = field_values(goal)
    def pick(x): return x if x and x not in used else None
    if "email" in l: return pick(v["email"])
    if "phone" in l or "number" in l: return pick(v["phone"])
    if v["name"] and "first" in l: return pick(v["name"].split()[0])
    if v["name"] and "last" in l and "name" in l: return pick(v["name"].split()[-1])
    if v["name"] and "name" in l and not v["quoted"]: return pick(v["name"])
    # Prefer quoted strings verbatim; if extra_slots was extracted by the generative
    # parameter-extractor, let it take precedence over the loose unquoted `_N` fallback
    # (which can truncate filenames like `note.md` at the dot).
    has_quotes = bool(_Q.search(goal))
    if has_quotes:
        for q in v["quoted"]:
            if q not in used: return q
    if extra_slots:
        import param_extractor as _pe
        matched = _pe.match_label_to_slots(label, extra_slots, used, n_editable=n_editable)
        if matched is not None:
            return matched
    if not has_quotes:
        for q in v["quoted"]:
            if q not in used: return q
    return None
