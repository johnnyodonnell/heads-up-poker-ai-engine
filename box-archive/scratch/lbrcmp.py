"""Paired comparison of saved `hu lbr` runs (same seed/deals): B - A per deal, bb/100 (LBR's side)."""
import sys, math
def load(p):
    return [tuple(map(float, l.split())) for l in open(p)]
def stat(xs):
    n = len(xs); m = sum(xs) / n
    v = sum((x - m) ** 2 for x in xs) / (n - 1)
    return m * 50, 1.96 * math.sqrt(v / n) * 50   # chips/deal -> bb/100 (2 chips = 1bb)
a, b = load(sys.argv[1]), load(sys.argv[2])
assert len(a) == len(b)
for i, name in [(0, "chips"), (1, "range-scored")]:
    ma, ca = stat([x[i] for x in a]); mb, cb = stat([x[i] for x in b])
    md, cd = stat([y[i] - x[i] for x, y in zip(a, b)])
    print(f"{name:13s} A {ma:+7.1f} ± {ca:5.1f}   B {mb:+7.1f} ± {cb:5.1f}   B - A {md:+7.1f} ± {cd:5.1f} bb/100")
