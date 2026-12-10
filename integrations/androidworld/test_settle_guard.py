"""Unit tests for settle_guard: tree-keyed stability + early no_effect short-circuit."""
import sys; sys.path.insert(0, '.')
from settle_guard import SettleGuard


def main():
    ok = []
    def chk(n, c):
        print(("PASS " if c else "FAIL ") + n); ok.append(c)

    # Cursor-blink screen: tree stable, pixels keep changing -> should settle "ok" on tree.
    pre = {"B": "tree_old", "P": "pix_old"}
    g = SettleGuard(pre, t_act=0.0, settle_min=2.0, stable_gap=1.0, timeout=12.0, t_start=0.0)
    d, v = g.feed(2.0, "tree_new", "pix_a", True)
    d, v = g.feed(2.7, "tree_new", "pix_b", True)
    chk("cursor-blink not settled yet", d is False)
    d, v = g.feed(3.4, "tree_new", "pix_c", True)
    chk("cursor-blink settles ok on tree stability", d is True and v == "ok")

    # No-effect: tree + pixels unchanged from pre -> early "no_effect", not 12s timeout.
    pre2 = {"B": "tree", "P": "pix"}
    g2 = SettleGuard(pre2, t_act=0.0, settle_min=2.0, stable_gap=1.0, timeout=12.0, t_start=0.0)
    g2.feed(2.0, "tree", "pix", True)
    g2.feed(2.7, "tree", "pix", True)
    d2, v2 = g2.feed(3.4, "tree", "pix", True)
    chk("no-effect short-circuits early", d2 is True and v2 == "no_effect")

    return all(ok)


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
