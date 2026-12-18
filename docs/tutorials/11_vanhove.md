# 11 — Van Hove self-correlation

The self part of the Van Hove correlation function $G_s(r, \tau)$ is the probability
density of finding a molecule at distance $r$ from its own position $\tau$ frames earlier:

$$G_s(r, \tau) = \frac{1}{N} \sum_i \left\langle \delta\!\left(r - |\mathbf{r}_i(t+\tau) - \mathbf{r}_i(t)|\right) \right\rangle$$

It gives a richer picture than the MSD alone: the MSD is the second moment of $G_s$,
but $G_s$ also reveals the shape of the displacement distribution, showing directly
whether diffusion is Gaussian (normal) or has structure (caging, heterogeneity).

---

## Basic usage

```python
lags = [1, 10, 50, 200]
r, p = traj.van_hove("H2O", lags=lags)

# p.shape == (4, len(r)); each row is p(r, τ) = 4πr² G_s(r, τ), with ∫ p dr = 1
print(f"r range: {r[0]:.2f}–{r[-1]:.2f} Å  ({len(r)} bins)")
```

`traj.van_hove` is a thin wrapper around `chempiler.vanhove.van_hove(traj.frames, ...)`,
as `traj.msd` is around `chempiler.msd.msd`.

Returns:

- `r` — bin centres in Å
- `p` — array of shape `(len(lags), len(r))`; each row is the radial displacement
  probability $p(r, \tau) = 4\pi r^2 G_s(r, \tau)$ at one lag, normalised so that
  $\int p(r, \tau)\, \mathrm{d}r = 1$. Unlike $G_s$ itself it has no $1/r^2$ pile-up
  at small $r$, and for Fickian diffusion it peaks at $r = \sqrt{2D\tau}$.
  Divide by $4\pi r^2$ if you need $G_s$.

Pass `return_peaks=True` for the peak position per lag and `return_n=True` for the
number of displacement samples per lag. `ax.van_hove_heatmap(r, p, lags)` plots all
lags at once.

---

## Parameters

```python
r, p = traj.van_hove(
    "H2O",            # molecular species to track
    lags=(1, 10, 50, 200),    # lag times in frames
    rmax=6.0,                 # Å — maximum displacement distance
    dr=0.1,                   # Å — bin width
)
```

**Choosing `lags`:** pick a range that spans from sub-collision (a few frames) to
well into the diffusive regime (hundreds of frames). The MSD plot is a good guide:
the linear region of MSD corresponds to the lag range where $G_s$ is roughly Gaussian.

**Choosing `rmax`:** must be larger than the typical displacement at the longest lag.
A rough estimate: $r_\mathrm{max} \approx \sqrt{6D\tau_\mathrm{max}} + 2$ Å.

---

## Interpreting the curves

- **Short lags (1–5 frames):** narrow peak near $r = 0$. The molecule has barely moved.
- **Intermediate lags:** the peak shifts outward and broadens. If a shoulder or
  secondary peak appears, it indicates caging — the molecule is trapped in the first
  coordination shell before escaping.
- **Long lags (diffusive regime):** $G_s$ approaches a Gaussian, so $p$ approaches
  $4\pi r^2$ times it:

  $$G_s(r, \tau) \approx (4\pi D\tau)^{-3/2} \exp\!\left(-\frac{r^2}{4D\tau}\right)$$

  Deviation from Gaussian at long lags signals heterogeneous dynamics.

---

## Checking for Gaussian diffusion

Compute the Gaussian prediction and compare numerically:

```python
import numpy as np

lag = 200
D = 1e-7   # m²/s — from MSD fit
dt = 5e-15 # s per frame
tau = lag * dt

D_AA = D * 1e20                 # m²/s → Å²/s
G_gauss = np.exp(-r**2 / (4 * D_AA * tau)) / (4 * np.pi * D_AA * tau) ** 1.5  # Å⁻³
p_gauss = 4 * np.pi * r**2 * G_gauss                                         # Å⁻¹

# Compare values: close agreement indicates Gaussian (normal) diffusion
residual = np.abs(p[lags.index(lag)] - p_gauss).mean()
print(f"Mean |p - Gaussian|: {residual:.3e} Å⁻¹")
```

---

## Reactive trajectories

Molecules are tracked within their lifetime segments using the same COM-matching
algorithm as `msd()`. When a molecule undergoes a reactive event (H₂O ↔ HO), its
track ends and the displacement sample set is truncated. This means $G_s$ at long lags
is computed from fewer samples; pass `return_n=True` to see where statistics become
sparse.

For a charge defect such as OH⁻ the molecule-level picture breaks down: the
hydroxide's *identity* moves by proton transfer, so its HO track keeps ending.
`stitch=True` glues the segments back together heuristically, but use it only as a
cross-check. Follow the defect itself with a `DefectTrack` instead (see
[15 — Defect transport](15_defect_transport.md)):

```python
track = traj.defect_track(persistence=20)
res = traj.defect_van_hove(track, lags=[1, 10, 50, 200], dt=dt)

ax.van_hove_heatmap(res["r"], res["structural"], res["lags"])
```

`res` holds `p(r, τ)` for the `"total"`, `"vehicular"` and `"structural"`
displacements on one shared r grid, plus `*_peak` per lag. The structural part is
made of whole host-to-host jumps, so its peaks sit near multiples of the O–O
distance (~2.5–2.8 Å) — the Grotthuss signature, without the stitching heuristics.

---

## Caching the result

`traj.van_hove` tracks molecules frame by frame like `msd`, so cache it the same way:

```python
r, p = traj.van_hove("H2O", lags=[1, 10, 50, 200], cache_file="vh_H2O.json")
```

`lags` is part of the cache key, so ask for every lag you want in one call rather than
one call per lag. `defect_van_hove` needs no cache: its input, the `DefectTrack`,
is what is expensive, and `traj.defect_track(cache_file=...)` caches that.

---

## Next steps

- [04 — MSD](04_msd.md): the second moment of $G_s$ gives the diffusion coefficient
- [15 — Defect transport](15_defect_transport.md): `defect_msd`, the MSD counterpart of `defect_van_hove`
- [07 — Kinetics](07_kinetics.md): reactive events that truncate molecule tracks
- [06 — Statistics](06_statistics.md): block-average $G_s$ over segments for error bands
