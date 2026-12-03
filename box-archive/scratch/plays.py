import math, sys
d = sys.argv[1]
def rows(p):
    return [list(map(float, l.split())) for l in open(p)]
def stat(x):
    n = len(x); m = sum(x) / n
    v = sum((y - m) ** 2 for y in x) / (n - 1)
    return f"{m/2*100:+7.2f} ± {1.96*math.sqrt(v/n)/2*100:5.2f}"
for seed in sys.argv[2:]:
    T = rows(f"{d}/table--vs-run_v1c--100bb-400000-{seed}.plays")
    L = rows(f"{d}/it10--vs-run_v1c--100bb-400000-{seed}.plays")
    print(f"seed {seed} (bb/100 per play, 95%)")
    for seat in (0, 1):
        raw = [l[seat*3] - t[seat*3] for l, t in zip(L, T)]
        g = [l[seat*3+1] for l in L]
        f = [l[seat*3+2] for l in L]
        print(f"  live in seat {seat}: raw live-table {stat(raw)}  scored {stat(g)}  raw-scored {stat([a-b for a,b in zip(raw,g)])}  raw-scored(real) {stat([a-b for a,b in zip(raw,f)])}")
        # by whether the live player made a scored decision in this play
        has = [i for i in range(len(L)) if L[i][seat*3+1] != 0 or L[i][seat*3+2] != 0]
        no = [i for i in range(len(L)) if not (L[i][seat*3+1] != 0 or L[i][seat*3+2] != 0)]
        print(f"    plays with a nonzero score: {len(has)}; raw-table where the score is 0: sum {sum(raw[i] for i in no):+.1f} chips over {len(no)} plays (nonzero ones: {sum(1 for i in no if raw[i] != 0)})")
    tsum = [t[0] + t[3] for t in T]
    print(f"  table run: seat0+seat1 per deal nonzero in {sum(1 for x in tsum if abs(x) > 1e-9)} deals; mean seat0 {stat([t[0] for t in T])}")
