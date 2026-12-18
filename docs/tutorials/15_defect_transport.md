# 15 — Defect transport

A **defect** is a host atom carrying an abnormal number of mobile atoms. In water,
oxygen normally carries two hydrogens, so an oxygen carrying one is hydroxide
(`charge=-1`) and one carrying three is hydronium (`charge=+1`). Nothing in this
module is specific to water or to OH⁻ — `host`, `tracked`, the reference
coordination and the charge are all parameters.

The defect is located **geometrically**, by assigning every tracked atom to its
nearest host, and never from molecular perception. That is the whole point:

```python
# OH⁻ in water
track = traj.defect_track(persistence=40)

# H₃O⁺ in the same trajectory
track = traj.defect_track(persistence=40, charge=+1)

# NH₄⁺ in ammonia
track = traj.defect_track(persistence=40, host="N", charge=+1)

# a lithium interstitial on an oxide lattice
track = traj.defect_track(persistence=40, host="O", tracked="Li", charge=+1)
```

---

## Why not just use the molecular formula?

While a proton is shared between two oxygens, distance-based perception merges the
hydroxide and its partner water into a single `H3O2` molecule, and the formula `"HO"`
disappears for a few frames. Every analysis keyed on that formula silently drops
exactly those frames — the transfer events — and so is biased toward
non-transferring configurations:

| Formula-based | Problem |
|---|---|
| `msd(frames, "HO")` | covers only lifetime segments of `"HO"`; no structural contribution |
| `hbonds_at(frames, {"HO": "O"})` | contributes no sample in merged frames, and treats the partner's H as intramolecular |
| `rdf(center={"HO": "O"})` | same frame-selection bias |
| `stitch_identity_tracks(frames, "HO")` | bridges the gaps heuristically (`max_gap`, `max_jump`), and uses the HO centre of mass rather than O* |

A nearest-host assignment is defined in **every** frame. Keep
`stitch_identity_tracks` as a cross-check, not as the primary method.

---

## Basic usage

```python
from chempiler import defect_track, defect_hops, defect_diffusion, yeh_hummer

dt = 0.005                       # ps per SAVED frame — see the warning below

track = traj.defect_track(persistence=40, cache_file="defect.npz")
print(track.filter_log)          # n_raw, n_rattles, n_pass_through, n_committed
```

`track` holds the continuous, unwrapped defect position split into its two parts:

| Attribute | Meaning |
|---|---|
| `x` | unwrapped defect position, `x[0] + x_veh + x_str`, shape `(n_frames, n_defects, 3)` |
| `x_veh` | cumulative **vehicular** displacement — the host atom itself diffusing |
| `x_str` | cumulative **structural** (Grotthuss) displacement — the identity jumping |
| `committed` | persistence-filtered host atom index per frame |
| `identity` | the raw, unfiltered `DefectIdentity` |

Arrays are always 2-D or 3-D in `(n_frames, n_defects, ...)`, even for a single
defect. Use `track.x[:, 0, :]` for the single-defect case.

---

## Choosing `persistence`

> **`dt` is the interval between *saved* frames, not the MD timestep.** A 0.5 fs
> timestep written every 10 steps gives `dt = 0.005` ps, not `0.0005`. Get this
> wrong and every threshold below is off by the dump interval — a factor of 10 in
> the headline parameter. Check it against `host_D` (see the end of this page).

There is **no default**, deliberately: the right value depends on the saved-frame
interval. A proton often moves A→B→A within tens of femtoseconds; these *rattles*
produce no net transport and must be filtered out before a hop rate means anything.

The filter collapses a short dwell two ways:

- **rattle** (A→B→A): all three dwells merge into one on A, both raw hops discarded.
- **pass-through** (A→B→C): dwell B is deleted, its frames split between A and C, and
  the committed transfer A→C records B as an intermediate.

### Do not pick a number by eye

`scan_persistence` returns the committed rate and three diagnostics that each have
a target known *in advance*, so nothing has to be tuned:

| Column | Target | What it says |
|---|---|---|
| `rate` | plateau | insensitive to the threshold once rattling is gone |
| `back_transfer` | ≈ 1/⟨n neighbours⟩ | successive hops are no longer correlated reversals |
| `dwell_cv` | 1 | the excess dwell times are memoryless |
| `dwell_ks_p` | ≥ 0.05 | …and not distinguishable from exponential |

```python
from chempiler import scan_persistence, select_persistence

scan = scan_persistence(track, [1, 2, 5, 10, 20, 40, 80, 160], dt=dt)
sel  = select_persistence(scan)

print(sel["persistence"], sel["window"], sel["rate_spread"])
```

`select_persistence` takes the longest run of consecutive thresholds where every
criterion holds and returns the smallest value in it — the least filtering that is
already on the plateau.

**Quote `rate_spread`, not the threshold.** It is how much the committed rate
varies across the whole window, i.e. the systematic uncertainty your choice
carries. A result reported as "0.40 /ps, varying by a factor 1.1 over thresholds
10–40 frames" is defensible; the same number with a bare `persistence=40` is not.

### When the plateau does not resolve

The per-step slope test does not bound the end-to-end variation: a rate falling
as $p^{-0.4}$ passes it at every step and still moves several-fold across the
window. `max_spread` (default 1.5) is the guard — the longest window that *also*
keeps the rate within that factor is preferred, and when none does you get the
least-bad window, a `UserWarning`, and `converged=False`:

```python
sel = select_persistence(scan)
if not sel["converged"]:
    ...        # report the spread and say the plateau is unresolved
```

This is a real outcome, not an edge case. A system can be fast enough that
transfers span a continuum of timescales with no flat region on the grid you
scanned. Widen `values` first; if it still does not resolve, say so and quote
the spread rather than presenting the threshold as converged.

### When there is nothing to choose

A defect that never changes host has no raw transfers to filter, and every
criterion fails — `select_persistence` raises rather than inventing a threshold.
That is the correct answer for a species that does not migrate by proton
transfer at all, and the caller should branch on it:

```python
if scan["n_committed"][0] == 0:
    ...        # no structural transport; the threshold is irrelevant
```

Both are computed from the committed transfers alone, so the scan is cheap and
needs no frames. Add `diffusion=True` (with `frames`) for the strongest check —
that D_str, an observable, does not move either — at the cost of one unwrapping
and MSD per value.

The dwell diagnostics need events: below ~8 committed dwells they return NaN and
the criterion simply fails. If `select_persistence` raises, the trajectory is
usually too short to resolve a plateau rather than the scan being wrong.

You can give the threshold as a time instead of frames:

```python
track = traj.defect_track(tau_commit=0.2, dt=dt)      # → persistence = 40 frames
```

~0.2 ps is the usual literature starting point in liquid water. Treat it as a
cross-check on the scan, not as a substitute for it.

---

## MSD and the vehicular/structural split

```python
from chempiler import defect_msd

res = defect_msd(track, max_lag=2000, n_blocks=5, dt=dt)
```

Because `x = x(0) + x_veh + x_str`, the curves satisfy

$$\mathrm{MSD}_\mathrm{total} = \mathrm{MSD}_\mathrm{veh} + \mathrm{MSD}_\mathrm{str} + 2C(\tau)$$

exactly at every lag, with $C(\tau) = \langle \Delta x_\mathrm{veh} \cdot \Delta x_\mathrm{str}\rangle$
returned as `res["cross"]`. A positive cross term means vehicular and structural
motion reinforce each other.

**Interpretation:** for OH⁻ the structural part dominates at long lags — that is the
Grotthuss mechanism. If `res["structural"]` is negligible, either `persistence` is
too large or the trajectory is too short to contain committed transfers.

For the full displacement distribution behind these curves, `defect_van_hove(track,
lags=[...], dt=dt)` returns $p(r, \tau) = 4\pi r^2 G_s(r, \tau)$ for the same three parts
(see [11 — Van Hove](11_vanhove.md)). The structural part peaks near multiples of the
host–host distance at short lags.

---

## Diffusion coefficient

$D = \mathrm{slope} / 2d$ with $d = 3$, i.e. slope/6 — the Einstein relation in the
form used by TRAVIS.

```python
res = traj.defect_diffusion(track, dt=dt, n_blocks=5, host_reference=True)

print(f"D(defect) = {res['D_1e9_m2_s']:.3f} x 1e-9 m²/s")
print(f"alpha     = {res['alpha']:.2f}      (1 = Fickian)")
print(f"fit       = {res['fit_window']}")
```

| Key | Meaning |
|---|---|
| `D`, `D_err` | Å²/frame, or Å²/`dt`-unit when `dt` is given |
| `D_m2_s`, `D_1e9_m2_s` | SI value; `dt_unit="ps"` by default (1 Å²/ps = 10 × 10⁻⁹ m²/s) |
| `alpha` | log–log slope over the fit window; warns if it differs from 1 by >0.1 |
| `host_D` | self-diffusion of the host atoms, for comparison in the same run |

`D_err` comes from fitting D separately in each of `n_blocks` contiguous blocks.
If the fit window reaches beyond a tenth of a block the blocks share most of their
origins and the error is optimistic — you get a warning.

Leave `fit_window=None` to have it chosen by `diffusive_window`, or set it
explicitly once you have looked at the curve.

---

## Finite-size correction — do not skip this

Hydrodynamic interaction with the periodic images makes D from a periodic box too
small by a term scaling as 1/L (Yeh & Hummer 2004):

$$D_\infty = D_\mathrm{PBC} + \frac{k_B T \xi}{6\pi\eta L},\qquad \xi = 2.837297$$

```python
D_inf = yeh_hummer(res["D_m2_s"], res["box_length"], 300.0, 0.85e-3)
print(f"D_inf = {D_inf * 1e9:.3f} x 1e-9 m²/s")
```

For a 10.8 Å box of water at 300 K the correction is about **0.7 × 10⁻⁹ m²/s** —
roughly **30% of the experimental self-diffusion coefficient of water**
(2.3 × 10⁻⁹ m²/s). In a box this small it is not a refinement, it is the dominant
systematic. Quoting an uncorrected D against experiment is misleading.

Two caveats: `viscosity` must be the viscosity of the **simulated** liquid, not the
experimental one, or the correction inherits the force field's error; and ξ is the
cubic-lattice value, so a non-cubic box needs care. For a charged defect in a
neutralising background there are electrostatic finite-size effects on top of this
leading hydrodynamic term.

---

## Hop statistics

```python
hops = defect_hops(track, dt=dt)
print(hops.summary())
```

| Field | Meaning |
|---|---|
| `n_raw`, `n_committed`, `n_rattles`, `n_pass_through` | totals |
| `committed_frames`, `from_host`, `to_host`, `via_host` | per committed transfer |
| `jump_lengths` | \|J\| in Å — the **net** vector, so a pass-through gives the net, not the sum of its legs |
| `dwell_times` | committed dwell durations (the first and last are censored) |
| `rate` | committed transfers per defect per unit time |
| `multi_hop_groups` | group id; consecutive transfers within `concerted_window` frames share one |
| `back_transfer_fraction` | fraction of i→j immediately followed by j→i |

A high `back_transfer_fraction` means `persistence` is still admitting rattling.
`jump_lengths` should cluster near the host–host distance (~2.5–2.8 Å for O–O in
water).

---

## Solvation structure

Ownership comes from the nearest-host assignment, so these work in the
shared-proton frames too:

```python
from chempiler import defect_hbonds, defect_contacts, conditional_coordination

counts = traj.defect_hbonds(track, mode="dha")
acc, don = counts.per_frame()        # one sample per frame — no NaN gaps
counts.distribution()                # P(n_accepted, n_donated)
counts.acf(max_lag=400)              # intermittent H-bond ACF
counts.criterion.describe()          # which definition these came from
```

`counts` is an ordinary `HBondCounts`, so everything in tutorial 08 applies —
including the `mode` argument and the nine cited H-bond definitions behind it.

**A charged or radical defect is exactly where the definition stops being a
detail.** A cutoff-based mode is only meaningful where `g_AH(r)` has a first
minimum to put the cutoff in. Hydroxide has a sharp one: the accepted count is
flat to within a few per cent across any sensible cutoff, and the hypercoordinated
mean near 4 is robust. A neutral hydroxyl radical does not — the profile rises
monotonically into the bulk — so its accepted count simply tracks whichever cutoff
was chosen, and no cutoff-based mode can give a defensible number. Use a
topological mode (`'henchman'`, `'hammerich'`, `'smith'`) there, and for any table
that puts several defect species on one definition.

Check it before quoting a number: `defect_rdf` gives `g_AH(r)` for the defect, and
if it has no first minimum, say so instead of quoting a cutoff-based count.

```python
# distance-only count, directly comparable with the defect_rdf integral
contacts = traj.defect_contacts(track, r_max=2.5)

# is the defect under- or over-coordinated just before it hops?
cc = conditional_coordination(counts, hops, pre_hop_window=40)
print(cc["conditional_mean"], "vs", cc["unconditional_mean"])
```

A difference between the two means shows the defect must change its coordination
before the identity can transfer — the standard way to demonstrate the
hyper-coordinated resting state of OH⁻.

```python
r, g, n = traj.defect_rdf(track, target="O", r_max=6.0, dr=0.02)
```

One reference point per frame per defect, so every frame contributes. The host
itself and the tracked atoms it owns are excluded (`exclude_own=False` brings back
the covalent peak at ~0.97 Å).

---

## Cross-check against `stitch_identity_tracks`

```python
from chempiler import stitch_identity_tracks
import numpy as np

tracks, log = stitch_identity_tracks(traj.frames, "HO")
stitch_jumps = np.array([e["jump_ang"] for e in log])

print(f"{len(log)} stitches, median jump {np.median(stitch_jumps):.2f} Å")
print(f"{hops.n_committed} committed, median jump {np.median(hops.jump_lengths):.2f} Å")
```

**Do not expect these counts to agree.** On the 39-water + OH test trajectory
(4000 frames) stitching reports 163 "hops" with a **median jump of 0.37 Å**, while
this module finds 38 raw transfers and 8 committed ones with a **median jump of
2.50 Å**.

The median jump is the tell. A Grotthuss hop must move the identity by about one
O–O distance (~2.5 Å). A 0.37 Å "hop" is the same molecule being re-identified
after the perceived `"HO"` formula flickered out and back — perception fragments
the hydroxide into 182 lifetime segments over those 4000 frames, and stitching
bridges each gap as if it were an event. Compare the jump-length distributions, not
the counts.

---

## Anomalous frames

```python
print(f"{track.identity.anomalous_fraction * 100:.2f}% anomalous")
import collections
print(collections.Counter(e["kind"] for e in track.identity.anomaly_log))
```

| Kind | Meaning |
|---|---|
| `no_candidate` | no host had the expected coordination; the previous host is kept |
| `extra_candidates` | more candidates than `n_defects`; the previous host is kept if it is still one, else the nearest |
| `odd_coordination` | a host had a coordination that is neither the reference nor a tracked charge |
| `unassigned_tracked` | a tracked atom was further than `cutoff` from every host |

Above 1% you get a warning. A transient simultaneous OH⁻/H₃O⁺ pair from a strongly
compressed H-bond shows up as both `extra_candidates` and `odd_coordination`;
these are the rattling events, and the persistence filter is what removes them from
the transport result.

On the 39-water + OH test trajectory the anomalous fraction is **0.00%** over all
4000 frames: the defect is unambiguous in every single frame. By contrast,
`hbonds_at(frames, {"HO": "O"})` contributes a sample in only **1507 of 4000
frames** — it silently discards 62% of the trajectory, and the frames it discards
are the transfer events.

---

## A warning about `dt`

Everything above is in frames until you supply `dt`, and the SI value of D is only
as good as that number. If `host_D` comes out far from the known self-diffusion
coefficient of your solvent, suspect `dt` before suspecting the analysis — the
saved-frame interval is often a multiple of the MD timestep. Compute `host_D` in
the same run and use it as a sanity check:

```python
res = traj.defect_diffusion(track, dt=dt, host_reference=True)
print(f"host D = {res['host_D_m2_s'] * 1e9:.2f} x 1e-9 m²/s")   # water: ~2.3
```

---

## Multiple defects

```python
# one OH⁻ and one H₃O⁺, followed simultaneously
ident = traj.defect_identity(charge=(-1, +1), n_defects=1)
track = traj.defect_track(persistence=40, identity=ident)
```

Frame 0 must actually contain the number of defects of each charge you ask for,
or you get a `ValueError` listing the candidates it did find. Asking for a
`+1` defect in a trajectory that only has a hydroxide is an error, not an empty
result.

Identities are carried across frames by minimum-cost bipartite matching (Hungarian
algorithm) on minimum-image host–host distance, as in `stitch_identity_tracks`.
Recombination of defects of opposite charge is **not** handled — the slots are
followed independently.

---

## PIMD trajectories

The i-PI centroid output (`x_centroid`) is an ordinary trajectory and loads with
`ChempilerTrajectory` as usual. Dynamical quantities from path-integral runs are
only meaningful for RPMD/TRPMD/CMD; a plain PIMD run gives correct statics but not
correct dynamics. Per-bead identity with a majority vote is not implemented.

---

## References

- Tuckerman, Marx & Parrinello, *Nature* **417**, 925 (2002) — OH⁻ transport mechanism.
- Chen et al., *Nat. Chem.* **10**, 413 (2018) — OH⁻ vs H₃O⁺ diffusion and correlated transfer.
- Shao et al., *Phys. Chem. Chem. Phys.* **22**, 10426 (2020) — Hungarian-algorithm tracking of OH⁻.
- Yeh & Hummer, *J. Phys. Chem. B* **108**, 15873 (2004) — finite-size correction.

---

## Next steps

- [04 — MSD](04_msd.md): the molecule-based MSD, for comparison
- [08 — Hydrogen bonds](08_hbond.md): everything `HBondCounts` can do
- [12 — Proton hops](12_proton_hops.md): per-H transfers, without a defect identity
- [06 — Statistics](06_statistics.md): block averaging and error estimates
