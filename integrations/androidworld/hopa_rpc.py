"""Python side of the HOPA AgentLoop bridge.

The Kotlin process owns the loop (real AgentLoop + ActionExecutor). This module
spawns it, serves its device / scorer / text / answer calls, and returns the
final result. Device implementations must return the live screen on observe().
"""
import json, subprocess, sys


class Device:
    """Interface the harness implements (AndroidWorld env wrapper or a fake)."""
    def observe(self): raise NotImplementedError   # {width,height,app,text,tree}
    def tap(self, ref, x, y): raise NotImplementedError
    def double_tap(self, ref, x, y): raise NotImplementedError
    def long_press(self, ref, x, y): raise NotImplementedError
    def press_key(self, key): raise NotImplementedError
    def type(self, text, ref): raise NotImplementedError
    def swipe(self, x1, y1, x2, y2): raise NotImplementedError
    def back(self): raise NotImplementedError
    def home(self): raise NotImplementedError
    def launch(self, app): raise NotImplementedError
    def stop(self, app): pass
    def foreground(self): return self.observe().get("app", "")
    def apps(self): return []                       # [{package,label}]
    def screenshot(self): return None               # base64 PNG/JPEG string or raw bytes


def run(bin_path, goal, device, scorer, text_source, answer_source, app_source=lambda g: None,
        max_steps=14, settle_ms=0, run_id="aw-run", log=None,
        vlm_source=None, vlm_fallback=False, confidence_threshold=None,
        min_margin=None, telemetry_log=None, auto_approve=False):
    """scorer(req)->list[float]; text_source(goal,ref)->str|None; app_source(goal)->package|None; answer_source(goal)->str|None."""
    p = subprocess.Popen([bin_path], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE, text=True, bufsize=1)
    cmd = {"cmd": "run", "goal": goal, "max_steps": max_steps,
           "settle_ms": settle_ms, "run_id": run_id, "vlm_fallback": bool(vlm_fallback),
           "auto_approve": bool(auto_approve)}
    if confidence_threshold is not None:
        cmd["confidence_threshold"] = confidence_threshold
    if min_margin is not None:
        cmd["min_margin"] = min_margin
    if telemetry_log:
        cmd["telemetry_log"] = telemetry_log
    p.stdin.write(json.dumps(cmd) + "\n")
    p.stdin.flush()
    events, done = [], None
    while True:
        line = p.stdout.readline()
        if not line:
            break
        msg = json.loads(line)
        if "event" in msg:
            events.append(msg)
            if msg["event"] == "done":
                done = msg["body"]
                break
            continue
        mid, method, prm = msg["id"], msg["method"], msg["params"]
        try:
            res = _dispatch(method, prm, device, scorer, text_source, answer_source, app_source, vlm_source)
            reply = {"id": mid, "result": res}
        except Exception as e:  # reported to Kotlin as an RPC error
            reply = {"id": mid, "error": f"{type(e).__name__}: {e}"}
        if log: log(method, prm, reply)
        p.stdin.write(json.dumps(reply) + "\n")
        p.stdin.flush()
    try:
        p.stdin.close()
    except Exception:
        pass
    p.wait(timeout=30)
    return {"done": done, "events": events, "stderr": p.stderr.read(), "rc": p.returncode}


def _dispatch(m, prm, d, scorer, text_source, answer_source, app_source, vlm_source=None):
    if m == "device.observe": return d.observe()
    if m == "device.tap": d.tap(prm.get("ref"), prm.get("x"), prm.get("y")); return {}
    if m == "device.double_tap": d.double_tap(prm.get("ref"), prm.get("x"), prm.get("y")); return {}
    if m == "device.long_press": d.long_press(prm.get("ref"), prm.get("x"), prm.get("y")); return {}
    if m == "device.type": d.type(prm["text"], prm.get("ref")); return {}
    if m == "device.swipe": d.swipe(prm["x1"], prm["y1"], prm["x2"], prm["y2"]); return {}
    if m == "device.back": d.back(); return {}
    if m == "device.home": d.home(); return {}
    if m == "device.key": d.press_key(prm["key"]); return {}
    if m == "device.launch": d.launch(prm["app"]); return {}
    if m == "device.stop": d.stop(prm["app"]); return {}
    if m == "device.foreground": return {"app": d.foreground()}
    if m == "device.apps": return {"apps": d.apps()}
    if m == "device.screenshot":
        import base64
        shot = d.screenshot()
        if shot is None:
            return {"b64": None}
        if isinstance(shot, (bytes, bytearray)):
            return {"b64": base64.b64encode(bytes(shot)).decode("ascii")}
        return {"b64": str(shot)}
    if m == "scorer.rank":
        res = scorer(prm)
        if isinstance(res, dict):
            return res
        return {"scores": res}
    if m == "vlm.decide":
        if vlm_source is None:
            raise RuntimeError("vlm.decide requested but no vlm_source configured")
        return vlm_source(prm)
    if m == "text.propose": return {"text": text_source(prm["goal"], prm["ref"])}
    if m == "app.propose": return {"app": app_source(prm["goal"])}
    if m == "answer.propose": return {"answer": answer_source(prm["goal"])}
    raise ValueError(f"unknown method {m}")
