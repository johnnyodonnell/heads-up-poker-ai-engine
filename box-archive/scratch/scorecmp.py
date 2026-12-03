import sys, math
d = sys.argv[1]
tag = sys.argv[2] if len(sys.argv) > 2 else "river-safe"
btag = sys.argv[3] if len(sys.argv) > 3 else "table"
span = sys.argv[4] if len(sys.argv) > 4 else "50000-1"
def load(p): return [float(x) for x in open(p)]
for opp in ["run_v1c", "run_v1a"]:
    base = f"{d}/{btag}--vs-{opp}--100bb-{span}.txt"
    live = f"{d}/{tag}--vs-{opp}--100bb-{span}"
    T = load(base); L = load(live + ".txt"); A = load(live + ".adv"); F = load(live + ".advfull")
    n = len(T)
    D = [l - t for l, t in zip(L, T)]
    def st(x):
        m = sum(x) / n; v = sum((y - m) ** 2 for y in x) / (n - 1)
        return m / 2 * 100, 1.96 * math.sqrt(v / n) / 2 * 100, math.sqrt(v) / 2
    print(f"{tag} {opp}: {n} deals (bb/100 ± 95%; per-deal SD in bb)")
    for name, x in [("raw paired live - table", D), ("scored, opponent's range", A), ("scored, its real hand", F),
                    ("raw - scored(range)  [bias check, ~0]", [a - b for a, b in zip(D, A)]),
                    ("raw - scored(real)   [bias check, ~0]", [a - b for a, b in zip(D, F)]),
                    ("scored real - range  [bias check, ~0]", [a - b for a, b in zip(F, A)])]:
        m, c, sd = st(x)
        print(f"  {name:40s} {m:+7.2f} ± {c:5.2f}   SD {sd:6.2f}")
    nz = sum(1 for x in D if x != 0) / n
    print(f"  deals where raw differs: {nz:.1%}; deals with nonzero score: {sum(1 for x in A if x != 0)/n:.1%}")
    md, cd, sdd = st(D); ma, ca, sda = st(A)
    print(f"  error bar ratio raw/scored: {cd/ca:.2f}x  -> {(cd/ca)**2:.1f}x fewer deals")
