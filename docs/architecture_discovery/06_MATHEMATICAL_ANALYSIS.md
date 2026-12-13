# What the operators can establish

## Exact repair of one source

Let I be the active window of valid closed boxes in a bounded domain. With lower ends lᵢ and upper ends uᵢ, their intersection is [L,U], where Lⱼ=maxᵢ lᵢⱼ and Uⱼ=minᵢ uᵢⱼ. An empty window has the full domain. The decoder gives precedence to agreement of all sources. Only an empty intersection opens the repair branch.

Choose any conflicting coordinate j with Lⱼ>Uⱼ. Let a achieve Lⱼ and b achieve Uⱼ. They are distinct because every input box is valid. Deleting any other row leaves both inequalities in place. Therefore **all single-row repairs are among {a,b}**. For each candidate, recover the new extrema from the top two *distinct row IDs* per side and coordinate. Check every coordinate after removing the same ID. This remains valid with tied endpoints. For any feasible box its Euclidean projection is the elementwise clipping of q. Taking the smaller of the two distances implements the exact nearest admissible read under the specified agreement-first policy. Earliest row wins a score tie.

This is a special case of robust set membership. The protected quantity is the set of endpoint witnesses sufficient for this decision. The rule proves neither that a dropped fact was false nor that the remaining result is the correct semantic answer. Two disjoint boxes can each accuse the other. If both removals are impossible, the fallback has no certificate. If the full intersection is feasible, the priority rule may pick a point farther from q than a voluntary deletion would.

## Window algebra and causal implementation

For disjoint sets A,B, top₂(A∪B)=top₂(top₂(A)∪top₂(B)) under a fixed total order on (value, ID). The same holds for the two minima. The merge is associative, permits a parallel scan, and uses O(d) work per merge. Overlapping summaries require deduplication. A width-W interval ends within one aligned block or spans a suffix of the previous block and a prefix of the current one. At a new document truncate at its start. This permits all training windows in O(Td) work with work-efficient segmented scans and O(log W) parallel depth after block boundaries are known. The raw-ring decode implementation trades O(Wd) comparisons for much simpler storage and exact eviction. A different rolling algorithm would need its own cache estimate and validation.

## Gradient and expressivity

Away from ties, decision boundaries and clipping kinks, gradients follow the selected endpoint when q is clipped or q itself inside. IDs, feasibility flags and rejected boxes receive no gradient through their discrete selection. Identical initialization of all boxes can starve the writers. At ties, define a deterministic subgradient by the chosen source and verify FP64 finite differences on interior assignments. FP16 rounding can change a witness or a branch; store endpoints and evaluate comparisons in FP32. Counters and IDs must be integers. A single layer is permutation invariant in its set of boxes except for tie policy, query and window selection. Context-sensitive projections from preceding layers can reintroduce order. That observation needs an intervention to establish actual use.

A composes diagonal affine maps (a₂,b₂)∘(a₁,b₁)=(a₂a₁,a₂b₁+b₂). A child intervention has zero direct effect on a restored cached parent. C annihilates a constant interior history in every contrast channel, giving an exact counterexample for sustained levels. D contracts total variation under a common row-stochastic transition: ||pM−qM||₁≤||p−q||₁. E has maximal backward reach 1+2+4 per layer by induction on its fixed DAG. Each of these bounds applies to the temporal operator before the shared token-wise wrapper.

## CPU reference and adversarial inputs

Executed locally, standard Python, seed 731, zero parameter updates. Compared witness recovery against exhaustive deletion and disjoint merges against recomputation on 1,920 integer instances. Both checks passed. A four-row case with separate x and y contradictions rejected a false coordinate-wise repair. A two-row ambiguous case retained both repair candidates. This is exact arithmetic on tiny windows. Neither floating gradients nor the full decoder were exercised.

In a second probe a distinguished bad row constrains all eight coordinates to [1,3]. Each of the 15 clean rows nominally constrains them to [−2,0]. Independently move a clean coordinate to [1,3] with probability p. The result counts trials where deleting the distinguished row restores feasibility. At p=0, 0.01, 0.05, 0.20 the counts were **300, 101, 0, 0 out of 300**, respectively. With this generator the exact success probability is ((1−p)^15+p^15)^8. Even individually reliable encodings can make joint repair brittle. The generator uses dimension eight, far below the proposed model widths. It contains no language.

<details><summary>Reproduce both checks from the project root with Python on CPU</summary>

~~~python
from random import Random
rng = Random(731)
# A row is (stable id, tuple of lower bounds, tuple of upper bounds).
def envelope(rows, d):
    return tuple((tuple(sorted(((r[1][j], r[0]) for r in rows),
                               key=lambda v: (-v[0], v[1]))[:2]),
                  tuple(sorted((r[2][j], r[0]) for r in rows)[:2]))
                 for j in range(d))

def merge(a, b):
    # Disjoint row sets, unique IDs.
    return tuple((tuple(sorted(x+u, key=lambda v: (-v[0], v[1]))[:2]),
                  tuple(sorted(y+v)[:2])) for (x,y),(u,v) in zip(a,b))

def box(summary, skip):
    lo = tuple(next((v for v,i in x if i != skip), -10) for x,y in summary)
    hi = tuple(next((v for v,i in y if i != skip), 10) for x,y in summary)
    return lo, hi

def valid(b):
    return all(x <= y for x,y in zip(*b))

def fast(s):
    l,u = box(s, None)
    if valid((l,u)):
        return [(None,l,u)]
    j = next(i for i in range(len(l)) if l[i] > u[i])
    ids = (s[j][0][0][1], s[j][1][0][1])
    return [(i,*box(s,i)) for i in ids if valid(box(s,i))]

def oracle(rows,d):
    def intersect(skip):
        keep = [r for r in rows if r[0] != skip]
        return (tuple(max([-10]+[r[1][j] for r in keep]) for j in range(d)),
                tuple(min([10]+[r[2][j] for r in keep]) for j in range(d)))
    full = intersect(None)
    if valid(full):
        return [(None,*full)]
    return [(r[0],*intersect(r[0])) for r in rows if valid(intersect(r[0]))]

n = 0
for d in [1,2,4,8]:
    for t in range(1,13):
        for rep in range(40):
            rows = []
            for i in range(t):
                pairs = [sorted(rng.choices(range(-8,9), k=2)) for j in range(d)]
                rows.append((i,tuple(p[0] for p in pairs),tuple(p[1] for p in pairs)))
            s = envelope(rows,d)
            assert sorted(fast(s)) == sorted(oracle(rows,d))
            k = rng.randrange(t+1)
            assert merge(envelope(rows[:k],d),envelope(rows[k:],d)) == s
            n += 1
print("oracle and disjoint merge cases:", n)
# Same token ID must repair every coordinate. Independent x/y repairs give a false positive.
bad = [(0,(0,-9),(0,9)),(1,(1,-9),(1,9)),
       (2,(-9,0),(9,0)),(3,(-9,1),(9,1))]
assert not fast(envelope(bad,2))
assert all(fast((col,)) for col in envelope(bad,2))
# With two incompatible singleton boxes, both possible culprit IDs survive.
assert len(fast(envelope([(0,(0,),(0,)),(1,(1,),(1,))],1))) == 2
print("disjoint culprits rejected; ambiguous pair retained")
# Probe the representational bottleneck under a common latent center with one corrupt row.
for rate in [0, 0.01, 0.05, 0.2]:
    successful = 0
    for rep in range(300):
        rows = []
        for i in range(16):
            ends = [(1,3) if i == 0 or rng.random() < rate else (-2,0) for j in range(8)]
            rows.append((i,tuple(x for x,y in ends),tuple(y for x,y in ends)))
        successful += any(i == 0 for i,l,u in fast(envelope(rows,8)))
    print("extra coordinate corruption",rate,"recoverable",successful,"/ 300")
~~~

</details>

## Additional CPU operator checks

The following reduced scalar/channel examples passed on CPU for all five designs. Run after the previous block in the same Python process. They cover parent selection, disjoint window merges, ring wraparound, transition order and incremental state. Learned representations and accelerator kernels require different tests.

~~~python
from math import tanh
from random import Random
r = Random(89)
# Compare a streaming snapshot stack to a precomputed parent forest with affine doubling.
events = "oo.oc..c..c.o..c."
g = [r.uniform(.1,.9) for _ in events]
v = [r.uniform(-1,1) for _ in events]
saved, serial, parents, stack = [], [0.], [0], []
for t,event in enumerate(events, 1):
    old, parent = serial[-1], t-1
    if event == "o":
        saved.append(old)
        stack.append(parent)
    elif event == "c" and saved:
        old, parent = saved.pop(), stack.pop()
    serial.append(g[t-1]*old+v[t-1])
    parents.append(parent)
a,b = [1.]+g, [0.]+v
while any(parents):
    a,b,parents = ([a[i]*a[j] for i,j in enumerate(parents)],
                   [b[i]+a[i]*b[j] for i,j in enumerate(parents)],
                   [parents[j] for j in parents])
assert max(abs(x-y) for x,y in zip(serial,b)) < 1e-12
# B: every sliding window uses disjoint pieces, including aligned blocks and short prefixes.
for T in [1,7,17,33]:
    rows = [(i,(i%3,-i%5),(i%3+1,5)) for i in range(T)]
    for W in [1,2,4,8,16]:
        for t in range(T):
            start = max(0,t-W+1)
            cut = max(start,(t//W)*W)
            s = merge(envelope(rows[start:cut],2),envelope(rows[cut:t+1],2))
            assert sorted(fast(s)) == sorted(oracle(rows[start:t+1],2))
# C: ring output versus direct differences of adjacent half-windows.
xs = [r.random() for _ in range(150)]
ring = [0.] * 65
p = 0.
for t,x in enumerate(xs):
    p += x
    ring[t%65] = p
    prev = lambda i: ring[i%65] if i>=0 else 0.
    for h in [1,2,4,8,16,32]:
        a = (p-2*prev(t-h)+prev(t-2*h))/h
        b = (sum(xs[max(0,t-h+1):t+1])-sum(xs[max(0,t-2*h+1):max(0,t-h+1)]))/h
        assert abs(a-b) < 1e-11
# D: stochastic products are associative but need not commute.
def mm(a,b):
    return [[sum(x*y for x,y in zip(row,col)) for col in zip(*b)] for row in a]
a,b,c = [[1,0],[1,0]], [[0,1],[1,0]], [[.5,.5],[0,1]]
assert mm(mm(a,b),c) == mm(a,mm(b,c)) and mm(a,b) != mm(b,a)
# E: compare complete three-round convolution with incremental ring reads.
layers = [xs]
for lag in [1,2,4]:
    w = layers[-1]
    layers.append([tanh(xs[t]+.5*w[t]+.25*(w[t-lag] if t>=lag else 0))
                   for t in range(len(xs))])
rings = [[0.]*lag for lag in [1,2,4]]
for t,x in enumerate(xs):
    w = x
    for ring in rings:
        idx = t % len(ring)
        old,ring[idx] = ring[idx],w
        w = tanh(x+.5*w+.25*old)
    assert abs(w-layers[-1][t]) < 1e-12
print("A parent parity, B window parity, C ring parity, D order, E decode parity: pass")
~~~
