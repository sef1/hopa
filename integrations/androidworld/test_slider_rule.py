"""Unit tests for slider_rule (SeekBar target parsing + slide geometry)."""
import sys

import slider_rule as s


def main():
    ok = []
    def chk(n, c):
        print(("PASS " if c else "FAIL ") + n); ok.append(c)

    chk("max -> 1.0", s.parse_target("Turn brightness to the max value.") == 1.0)
    chk("maximum -> 1.0", s.parse_target("Set brightness to maximum") == 1.0)
    chk("min -> 0.0", s.parse_target("Turn brightness to the min value.") == 0.0)
    chk("lowest -> 0.0", s.parse_target("Set the volume to the lowest") == 0.0)
    chk("percent -> 0.5", s.parse_target("Set brightness to 50%") == 0.5)
    chk("no level -> None", s.parse_target("Turn wifi off.") is None)

    chk("SeekBar is slider", s.is_slider("android.widget.SeekBar"))
    chk("Switch is not slider", not s.is_slider("android.widget.Switch"))
    chk("None is not slider", not s.is_slider(None))

    b = [100, 200, 700, 260]
    (sx, sy), (ex, ey) = s.slide_plan(b, 1.0)
    chk("max overshoots right", ex > 700 and sx == 400 and sy == 230 and ey == 230)
    (sx, sy), (ex, ey) = s.slide_plan(b, 0.0)
    chk("min overshoots left", ex < 100 and sx == 400)
    (sx, sy), (ex, ey) = s.slide_plan(b, 0.5)
    chk("50% lands at mid", ex == 400 and sx == 400)

    return all(ok)


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
