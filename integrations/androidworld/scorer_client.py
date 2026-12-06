"""Python client for scorer_server (GGUF mmbert ranker). Texts carry the training prefixes."""
import subprocess

class Scorer:
    def __init__(self, server, gguf, threads=4):
        self.p = subprocess.Popen([server, gguf, str(threads)], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1)
        assert self.p.stdout.readline().strip() == "READY"
        self.last = {}
    def score(self, goal_text, hist_text, screen_text, cand_texts):
        h = lambda s: s.encode("utf-8").hex()
        self.p.stdin.write("\t".join([h(goal_text), h(hist_text), h(screen_text)] + [h(c) for c in cand_texts]) + "\n")
        self.p.stdin.flush()
        r = self.p.stdout.readline().split()
        if not r or r[0] != "OK":
            raise RuntimeError("scorer error: " + " ".join(r))
        self.last = dict(ms=float(r[1]), trimmed=int(r[2]), prefix_tokens=int(r[3]))
        return [float(x) for x in r[4:]]
    def close(self):
        self.p.stdin.close(); self.p.wait(timeout=10)

def node_text(n):
    """Mirror hopa_exp1/01_prep.py node_text: text | content_description | hint | tooltip | resource-id tail."""
    parts = [str(n[k]) for k in ("text", "content_description", "hint_text", "tooltip_text") if n.get(k)]
    rid = n.get("resource_id") or n.get("view_id_resource_name")
    if rid: parts.append(str(rid).split("/")[-1])
    return " | ".join(parts)[:200]
