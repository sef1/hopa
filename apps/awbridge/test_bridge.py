"""Contract tests: real Kotlin AgentLoop driven through the RPC bridge against a fake device."""
import sys, copy
import hopa_rpc

BIN = sys.argv[1]

def node(ref, type_="Button", text="", clickable=False, bounds=None, scrollable=False, children=()):
    return {"ref": ref, "type": type_, "text": text, "clickable": clickable, "scrollable": scrollable,
            "bounds": bounds or [0, 0, 100, 100], "children": list(children)}

class Fake(hopa_rpc.Device):
    """Home screen with Settings + Dead; Settings screen has an edit field + Save."""
    def __init__(self, pay=False):
        self.screen = "home"; self.typed = ""; self.saved = False; self.log = []; self.pay = pay
    def observe(self):
        if self.screen == "home":
            kids = [node("n1", text="Settings", clickable=True, bounds=[0, 0, 200, 100]),
                    node("n2", text="Dead", clickable=True, bounds=[0, 200, 200, 300])]
            if self.pay:
                kids.append(node("n9", text="Pay now $9.99 card number", clickable=True, bounds=[0, 400, 200, 500]))
        else:
            kids = [node("n3", "EditText", text=self.typed, bounds=[0, 0, 300, 100]),
                    node("n4", text="Save" + (" done" if self.saved else ""), clickable=True, bounds=[0, 200, 200, 300])]
        return {"width": 1080, "height": 2400, "app": "fake.app", "text": "",
                "tree": node("root", "root", children=kids)}
    def tap(self, ref, x, y):
        self.log.append(("tap", ref, x, y))
        if ref == "n1": self.screen = "settings"
        if ref == "n4": self.saved = True
    def type(self, text, ref):
        self.log.append(("type", text, ref)); self.typed = text
    def back(self): self.log.append(("back",)); self.screen = "home"
    def home(self): self.log.append(("home",)); self.screen = "home"
    def launch(self, app): self.log.append(("launch", app))
    def apps(self): return []

def scripted(order):
    """Score candidates by position in a script of candidate-id prefixes (first unmet wins)."""
    state = {"i": 0}
    def f(req):
        want = order[state["i"]] if state["i"] < len(order) else "finish"
        state["i"] += 1
        return [1.0 if c["id"] == want else 0.0 for c in req["candidates"]]
    return f

def run(dev, order, text="hello", goal="set name", max_steps=14):
    return hopa_rpc.run(BIN, goal, dev, scripted(order), lambda g, r: text, lambda g: "done-ans", max_steps=max_steps)

fails = []
def check(name, cond, extra=""):
    print(("PASS " if cond else "FAIL ") + name, extra)
    if not cond: fails.append(name)

# 1 normal flow: post-action observation comes from the device, verification reflects real change
d = Fake(); r = run(d, ["node:n1", "node:n3", "node:n4", "finish"])
st = r["done"]["steps"] if r["done"] else []
check("1 flow completes with answer", r["done"] and r["done"]["answer"] == "done-ans", str(r["done"] and r["done"]["answer"]))
check("1 device saw tap,type,tap", [x[0] for x in d.log] == ["tap", "type", "tap"], str(d.log))
check("1 typed text from text source", d.typed == "hello")
check("1 all executed+verified (screen really changed)", all(s["executed"] and s["verified"] and s["changed"] for s in st), str(st))
check("1 hash chain verifies", r["done"]["chain_ok"] is True)
check("1 tap resolved ref->center point", d.log[0][2:] == (100, 50), str(d.log[0]))

# 2 no-op action: executed but NOT verified, changed=false
d = Fake(); r = run(d, ["node:n2", "finish"]); s0 = r["done"]["steps"][0]
check("2 no-op tap executed but not verified", s0["executed"] and not s0["verified"] and not s0["changed"], str(s0))

# 3 repeated same action x3 triggers HOPA's own guard
d = Fake(); r = run(d, ["node:n2"] * 6)
check("3 repeat guard stops loop", r["done"] and "repeated" in (r["done"]["answer"] or "") + (r["done"]["error"] or ""), str(r["done"] and (r["done"]["answer"], r["done"]["error"])))

# 4 text source returns None: ranker's pick of the editable field is unresolved, explicit in events, next best taken
def sc(req):
    ids=[c["id"] for c in req["candidates"]]
    pref=["node:n1"] if req["step"]==0 else ["node:n3","node:n4","finish"]
    out=[0.0]*len(ids)
    for k,p in enumerate(pref):
        if p in ids: out[ids.index(p)]=10.0-k
    return out
d = Fake(); r = hopa_rpc.run(BIN, "g", d, sc, lambda *a: None, lambda g: None, max_steps=2)
pol = [e["body"] for e in r["events"] if e["event"] == "policy"]
check("4 unresolved editable pick reported and skipped", len(pol)>=2 and pol[1]["picked"]=="node:n4" and any("n3" in x for x in pol[1]["skipped_unresolved"]), str(pol[1:2]))
check("4 no ui.type issued", not any(x[0]=="type" for x in d.log), str(d.log))

# 5 step cap
d = Fake(); r = run(d, ["node:n1", "back", "node:n1", "back", "node:n1", "back"], max_steps=3)
check("5 step limit respected (<=3 executed)", r["done"] and len(r["done"]["steps"]) <= 3, str(len(r["done"]["steps"])))

# 6 payment-looking screen: HOPA gate denies, nothing executes on device
d = Fake(pay=True); r = run(d, ["node:n9", "finish"])
s = r["done"]["steps"]
den = [e for e in r["events"] if e["event"] == "approval_denied"]
check("6 payment tap denied by HOPA gate, not executed", s and not s[0]["executed"] and s[0]["approved"] is False and not d.log, str((s, d.log)))
check("6 denial reported", len(den) == 1)

# 7 scorer returning wrong length surfaces as error, not silent
d = Fake(); r = hopa_rpc.run(BIN, "g", d, lambda req: [1.0], lambda *a: "x", lambda g: "")
check("7 bad scorer output fails loudly", r["rc"] != 0 or (r["done"] is None), f"rc={r['rc']} done={r['done']}")

print("FAILURES:", fails); sys.exit(1 if fails else 0)
