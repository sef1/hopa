"""Pure settle guard (no android, no model, no task state). Decides when a post-action observation may be accepted.
Inputs per poll: time, B (raw-forest fingerprint incl. is_checked of all nodes), P (hash of cropped screenshot), app_ok (app nodes present and foreground consistent).
Policy-invisible: the verdict is logged only and never enters the model input or the stop rules.
Verdicts: ok | no_effect | stale_suspected | timeout_unstable. Limits: a stable Loading page can pass; exact pixel equality can time out on animations;
tree-unchanged/pixels-changed can be a real visual-only change; no proof the screenshot and forest belong to the same instant."""
import hashlib

def pix_fp(pixels, top_frac=0.04, step=4):
    """Hash of the screenshot below the status bar, subsampled every `step` px (numpy array HxWxC)."""
    h = pixels.shape[0]; return hashlib.md5(pixels[int(h * top_frac)::step, ::step].tobytes()).hexdigest()[:12]

def tree_fp(forest):
    """Raw-forest fingerprint including is_checked of every node (the candidate sig drops non-clickable Switch nodes)."""
    return hashlib.md5(repr([(n.class_name, n.text, n.content_description, n.view_id_resource_name, n.is_checked)
                             for w in forest.windows for n in w.tree.nodes]).encode()).hexdigest()[:12]

class SettleGuard:
    def __init__(self, pre, t_act, settle_min=2.0, stable_gap=1.0, timeout=12.0, visual_timeout=4.0, t_start=0.0):
        self.pre, self.t_act, self.settle_min, self.gap, self.timeout, self.visual_timeout, self.t0 = pre, t_act, settle_min, stable_gap, timeout, visual_timeout, t_start
        self.polls = []
    def _stable(self, t, B, P):
        # Stability is keyed on the tree fingerprint only: exact pixel equality never
        # settles on cursor-blink / animation screens, which would force a full timeout.
        run = []
        for p in reversed(self.polls):
            if p["B"] != B: break
            run.append(p)
        return bool(run) and (t - run[-1]["t"]) >= self.gap
    def feed(self, t, B, P, app_ok):
        """Returns (done, verdict). Call after each poll; the current poll is included."""
        self.polls.append(dict(t=t, B=B, P=P, app_ok=app_ok))
        # the run test must see the current poll as part of the run, so evaluate with the previous polls plus this one
        stable = self._stable(t, B, P) if len(self.polls) > 1 else False
        waited_ok = self.t_act is None or t - self.t_act >= self.settle_min
        changed_tree = self.pre is None or B != self.pre["B"]
        changed_pix = self.pre is None or P != self.pre["P"]
        timed_out = t - self.t0 > self.timeout
        if waited_ok and app_ok and stable:
            if changed_tree: return True, "ok"
            if changed_pix:
                # visual-only change (ripple/cursor/toast/animation): don't stall the
                # full timeout; give it a short window then accept via stale_suspected.
                if t - self.t0 > self.visual_timeout: return True, "stale_suspected"
                return False, "wait_tree_unchanged_pixels_moved"
            return True, "no_effect"  # tree + pixels unchanged and stable: action had no effect
        if timed_out: return True, ("no_effect" if not (changed_tree or changed_pix) else "timeout_unstable")
        return False, "wait"
