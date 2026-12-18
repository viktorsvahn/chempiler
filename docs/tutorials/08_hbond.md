# 08 — Hydrogen bond dynamics

An H-bond is a D–H···A triplet: a donor heavy atom D carrying the hydrogen, and an
acceptor heavy atom A. There is no unique way to decide which triplets count, and
the choice is not a detail. Published definitions disagree by roughly 15% in the
number of H-bonds per molecule in ambient water — from 3.37 to 3.95 — and the
disagreement grows with temperature.[^quest]

Chempiler therefore takes the definition as an argument, `mode`, rather than
hard-coding one. The chosen criterion is recorded on the returned object
(`.criterion`) and in every cache key, so a cache written under one definition
cannot be read back under another. **Report which mode a number came from.**

```python
from chempiler import HBOND_CRITERIA, hbond_criterion

for name, crit in HBOND_CRITERIA.items():
    print(crit.describe())

hbond_criterion("luzar-chandler").reference
# 'Luzar & Chandler, Phys. Rev. Lett. 76, 928 (1996)'
```

---

## The two angles

Two different angles appear in the literature, and they are **not**
interchangeable. Confusing them is the most common implementation error in this
area.

| name | vertex | linear bond | criterion form |
|---|---|---|---|
| `angle_min` — the D–H···A angle | the **hydrogen** | 180° | lower bound |
| `theta_max` — theta, between the D–H bond and the D···A axis | the **donor heavy atom** | 0° | upper bound |

`theta_max` is the angle Luzar & Chandler call θ and Wernet et al. call δ.

---

## Available modes

### Cutoff-based (`kind='geometric'`)

| mode | criterion | reference |
|---|---|---|
| `'buch'` | `r(H···A) < 2.3 Å`, no angle | Buch[^buch] |
| `'dha'` | `r(H···A) < 2.5 Å`, `D–H···A > 150°` | convention — see below |
| `'luzar-chandler'` | `r(D···A) < 3.5 Å`, `theta < 30°` | Luzar & Chandler[^lc] |
| `'wernet'` | `r(D···A) < 3.3 Å − 0.00044·(theta/deg)²` | Wernet et al.[^wernet] |
| `'skinner'` | `r(D···A) < 3.30 Å`, `r(H···A) < 2.41 Å`, `D–H···A > 130°` | Kumar, Schmidt & Skinner[^kss] |
| `'rode'` | `2.5 < r(D···A) < 3.5 Å`, `1.5 < r(H···A) < 2.5 Å`, `D–H···A > 100°` | Xenides, Randolf & Rode[^rode] |

Notes on each:

- **`'buch'`** puts the cutoff at the first minimum of the O–H radial distribution
  function, derived from amorphous ice at 10 K.
- **`'dha'`** is the convention most MD analysis packages use. It is **not** the
  definition of any one paper, so cite one of the others when a cited criterion is
  needed. It is `DEFAULT_HBOND_MODE`, chosen for backward compatibility rather
  than on the merits.
- **`'luzar-chandler'`** takes the distance from the first minimum of the O–O RDF,
  but the angle from experiment rather than from a minimum, because the angular
  distribution has no clear bimodal signature to put a cut in.
- **`'wernet'`** is one *coupled* criterion — a cone around the donating O–H —
  rather than two independent ones, so a short bond may be more bent than a long
  one.
- **`'skinner'`** is the most restrictive geometric set, and is the geometric
  companion to that paper's primary definition: the occupancy of the acceptor's
  σ\*(OH) antibonding orbital, bonded above 0.0085. The orbital criterion needs an
  electronic structure and is not implemented.
- **`'rode'`** is deliberately generous, and is useful as an upper bound in a
  sensitivity test.

### Cutoff-free (`kind='topological'`)

These have **no parameters at all**, so there is nothing to tune and nothing that
drifts with temperature or water model.

| mode | criterion | reference |
|---|---|---|
| `'henchman'` | each H to its nearest acceptor; one bond per molecule pair, the shortest | Henchman & Irudayam[^tp] |
| `'hammerich'` | each H to its nearest acceptor, if that H is among the acceptor's two nearest foreign H | Hammerich & Buch[^da] |
| `'smith'` | each H to its nearest acceptor, if `theta < 60°` | Smith et al.[^smith] |

`'smith'` is topological in the distance and geometric in the angle, and tracks
`'luzar-chandler'` closely over 220–400 K.[^quest]

> **`'hammerich'` caps the accepted count at 2.** Its rank condition is what gives
> the original its 2 accepted + 2 donated = 4 for water, but it makes the mode
> unable to represent hypercoordination: hydroxide, which accepts about 4, comes
> out at exactly 2 in every single frame. Do not use it for a defect. It remains
> useful for bulk water, where the cap is the intended physics.

The two remaining topological modes **overestimate** four-coordination relative to
the geometric ones — a known property, along with a non-negligible five-partner
population and essentially no two-coordinated molecules.[^quest] They buy
parameter-freedom, not accuracy; the point is that the number cannot drift with a
cutoff, not that it is closer to the truth.

### Not implemented, and why

The **energetic** criterion (a pair interaction energy below about
−12.9 kJ/mol[^kss]) and the **orbital-occupancy** criterion both need quantities a
machine-learned potential does not expose: its energy is not a sum of pair terms,
and it has no orbitals. The unsupervised alternative of Gasparotto &
Ceriotti,[^pamm] which clusters the proton-sharing coordinates instead of cutting
them, is a better fit for that gap — and the antisymmetric coordinate it needs is
already available as `transfer_coordinate` ([12](12_proton_hops.md)).

---

## Choosing a mode

Where `g_AH(r)` has a clean first minimum, every geometric mode agrees and the
choice does not matter much. Derive the cutoff from that minimum **for the system
in hand** rather than taking it from a paper: the optimal cutoff for a geometric
definition depends on both temperature and water model.[^quest]

Where there is no minimum — a weakly bound or radical acceptor, whose profile rises
monotonically into the bulk — no cutoff-based mode can give a stable number, and
the count will simply track whatever cutoff was chosen. Use a topological mode
there, and for any comparison across species that has to rest on a single
definition.

A cheap diagnostic: compare a geometric mode against `defect_contacts`
([15](15_defect_transport.md)), which counts the same neighbours with **no** angular
criterion, so the pair brackets how much work the angle is doing.

```python
import numpy as np

for mode in ("buch", "dha", "luzar-chandler", "wernet", "skinner", "henchman"):
    hb = hbonds_at(traj.frames, {"H2O": "O"}, mode=mode)
    print(f"{mode:16s} {hb.accepted.mean():.2f} accepted, "
          f"{hb.donated.mean():.2f} donated")
```

If those numbers move by more than the effect being reported, the effect is a
property of the cutoff and not of the liquid.

---

## H-bond count

```python
from chempiler.hbond import hbond_count

n_hb = hbond_count(traj.frames, mode="luzar-chandler")

print(f"Mean H-bonds: {n_hb.mean():.1f} ± {n_hb.std():.1f}")
```

For a system of N water molecules, expect roughly 1.8–2 × N.

> **Default mismatch.** With no arguments, `hbond_count` and `hbond_acf` use
> Buch's distance-only criterion at their own historical 2.4 Å cutoff — it reports
> as `'buch*'`, the `*` marking the altered distance — while `hbonds_at` and
> `defect_hbonds` default to `'dha'`. The defaults are kept as they were so that
> old results reproduce. Pass the same explicit `mode` to all of them before
> comparing their numbers.

---

## H-bond autocorrelation

The **intermittent** ACF answers: given that bond (D, H, A) exists at time t₀, what
is the probability it also exists at t₀ + τ, regardless of what happened in
between?

```python
from chempiler.hbond import hbond_acf

lags, C = hbond_acf(traj.frames[:1000], max_lag=100, mode="luzar-chandler")

print(f"C(τ=1):   {C[0]:.3f}")
print(f"C(τ=100): {C[-1]:.3f}")
```

**Interpretation:**
- C(τ) starts at 1 by definition.
- C(τ) decays as bonds break and reform. The decay timescale τ_HB characterises the
  lifetime of the H-bond network configuration.
- A fast initial drop followed by a slower tail indicates two relaxation processes:
  libration (sub-picosecond) and network restructuring (picosecond).
- If C(τ) does not reach zero within `max_lag`, increase `max_lag` or use a longer
  trajectory.

A bond is identified by its (D, H, A) triplet, so **the mode changes C(τ) itself**,
not just its normalisation: the cutoff-based modes show sub-200 fs oscillations
that the topological ones do not, because a bond sitting at the cutoff flickers
across it.[^quest] If a lifetime is the result being reported, report it under a
topological mode too.

---

## Extracting the relaxation time

```python
import numpy as np
from scipy.optimize import curve_fit

def exp_decay(t, tau):
    return np.exp(-t / tau)

valid = C > 0.05
popt, _ = curve_fit(exp_decay, lags[valid], C[valid], p0=[10.0])
tau_hb = popt[0]

dt = 5e-15   # s per frame
print(f"τ_HB ≈ {tau_hb * dt * 1e12:.2f} ps")
```

---

## Overriding a mode's cutoffs

`r_HA` and `angle_min` override the resolved criterion. The result is named
`"<mode>*"`, so a modified criterion is never mistaken for the published one.
Passing `mode` alone never alters that mode's published cutoffs — in particular
a topological mode stays cutoff-free:

```python
hbond_criterion("dha", r_HA=2.2).name          # 'dha*'
hbond_criterion("dha", r_HA=2.2).parameters    # {'r_HA': 2.2, 'angle_min': 150.0}

n_hb_tight = hbond_count(traj.frames, r_HA=2.0)
n_hb_loose = hbond_count(traj.frames, r_HA=2.6)

hbond_count(traj.frames, mode="henchman")             # still cutoff-free
hbond_count(traj.frames, mode="henchman", r_HA=2.4)   # 'henchman*' — don't
```

`angle_min=None` cannot *remove* an angle bound; use a mode that has none.

---

## Caching the series

Every H-bond analysis takes a `cache_file`:

```python
counts = hbond_count(traj.frames, cache_file="hb_count.json")
lags, C = hbond_acf(traj.frames, max_lag=200, cache_file="hb_acf.json")
hb = traj.hbonds_at({"HO": "O"}, cache_file="hb_HO.json")
```

The criterion's name and every one of its cutoffs go into the stored key alongside
the number of frames, so a cache from a different definition raises `ValueError`
rather than being reused. Caches written before `mode` existed will not load; delete
them.

---

## References

Every entry below was checked against Crossref.

[^buch]: V. Buch, "Growth and structure of amorphous ice condensates: A
    computational study," *J. Chem. Phys.* **96**, 3814–3823 (1992).
    doi:10.1063/1.461884
[^lc]: A. Luzar and D. Chandler, "Hydrogen-bond kinetics in liquid water,"
    *Phys. Rev. Lett.* **76**, 928–931 (1996). doi:10.1103/PhysRevLett.76.928
    See also A. Luzar and D. Chandler, *Nature* **379**, 55–57 (1996).
[^wernet]: Ph. Wernet, D. Nordlund, U. Bergmann et al., "The structure of the
    first coordination shell in liquid water," *Science* **304**, 995–999
    (2004). doi:10.1126/science.1096205
[^kss]: R. Kumar, J. R. Schmidt and J. L. Skinner, "Hydrogen bonding
    definitions and dynamics in liquid water," *J. Chem. Phys.* **126**,
    204107 (2007).
[^rode]: D. Xenides, B. R. Randolf and B. M. Rode, "Hydrogen bonding in liquid
    water," *J. Mol. Liq.* **123**, 61–67 (2006).
[^tp]: R. H. Henchman and S. J. Irudayam, "Topological hydrogen-bond definition
    to characterize the structure and dynamics of liquid water," *J. Phys.
    Chem. B* **114**, 16792–16810 (2010).
[^da]: A. Hammerich and V. Buch, "Hydrogen bonding definition in liquid water,"
    *J. Chem. Phys.* **128**, 111101 (2008).
[^smith]: J. D. Smith, C. D. Cappa, K. R. Wilson et al., "Unified description of
    temperature-dependent hydrogen-bond rearrangements in liquid water,"
    *Proc. Natl. Acad. Sci. USA* **102**, 14171–14174 (2005).
[^quest]: D. Prada-Gracia, R. Shevchuk and F. Rao, "The quest for
    self-consistency in hydrogen bond definitions," *J. Chem. Phys.* **139**,
    084501 (2013). doi:10.1063/1.4818885
[^pamm]: P. Gasparotto and M. Ceriotti, "Recognizing molecular patterns by
    machine learning: an agnostic structural definition of the hydrogen bond,"
    *J. Chem. Phys.* **141**, 174110 (2014).

---

## Next steps

- [07 — Kinetics](07_kinetics.md): lifetime and rate of reactive intermediates
- [09 — ADF](09_adf.md): intramolecular geometry alongside H-bond statistics
- [03 — RDF](03_rdf.md): the O–H RDF integrates over the same H-bond shell, and its
  first minimum is where a geometric cutoff belongs
- [15 — Defect transport](15_defect_transport.md): `defect_hbonds`, which takes the
  same `mode`
