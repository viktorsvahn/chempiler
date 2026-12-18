# 12 — Proton hops

`host_exchange` records every transfer of a tracked atom (default: H) between
host atoms (default: O). Each tracked atom is assigned to its nearest host in
every frame — geometry only, no molecular perception — and that series is passed
through the commitment filter.

This is the **defect-free** view: it counts transfers wherever they happen,
including water-to-water exchange in neutral water where there is no defect to
follow. To follow one defect's identity, and to split its motion into vehicular
and structural parts, use [15 — Defect transport](15_defect_transport.md)
instead.

Both use the same filter (`commit_identity`), so they agree about what counts as
a transfer. Only the thing being followed differs.

| You want | Use |
|---|---|
| every proton transfer in the box | `host_exchange` (this page) |
| the transport of one OH⁻ / H₃O⁺ | `defect_track` ([15](15_defect_transport.md)) |
| whether a molecular formula changed | `ligand_exchange` ([07](07_kinetics.md)) |

---

## Basic usage

```python
from chempiler import host_exchange

ex = host_exchange(traj.frames, tracked="H", host="O", persistence=40)
print(ex.summary())
```

`persistence` is the number of frames a tracked atom must stay on its new host
for the transfer to count. There is **no default** — see
[Choosing `persistence`](15_defect_transport.md#choosing-persistence), which
applies here unchanged, including `scan_persistence` and `select_persistence`.
Give it as a time instead with `tau_commit=0.2, dt=0.005`.

> `persistence` here is unrelated to the `persistence` of `traj.build()`. That
> one de-blips the *perceived molecular connectivity*; this one sets the chemical
> commitment time. Nothing on this page reads perception at all.

| Attribute | Meaning |
|---|---|
| `committed` | `(n_frames, n_tracked)` filtered host atom index per tracked atom |
| `atom_index` | atom index of each tracked atom, in column order of `committed` |
| `atom`, `committed_frames` | which atom moved, and on which frame |
| `from_host`, `to_host`, `via_host` | donor, acceptor, and any passed-through hosts |
| `jump_lengths` | donor–acceptor distance at the transfer frame, Å |
| `dwell_times` | committed dwell durations (first and last are censored) |
| `rate` | committed transfers per tracked atom per unit time |
| `back_transfer_fraction` | fraction of i→j immediately reversed |
| `n_raw`, `n_committed`, `n_rattles`, `n_pass_through` | filter totals |

---

## Check `jump_lengths` first

```python
import numpy as np
print(np.nanmedian(ex.jump_lengths))      # ~2.5 Å for O–O in water
```

A real transfer moves the atom by about one host–host distance. A distribution
piled up near zero means the series is being cut by something other than
chemistry — almost always perception flicker leaking in, or a cutoff set between
the covalent and H-bond distances. This single number is the fastest check that
the analysis is measuring what you think.

---

## Which hosts are most active?

```python
from collections import Counter

involvement = Counter()
for a, b in zip(ex.from_host, ex.to_host):
    involvement[int(a)] += 1
    involvement[int(b)] += 1

for o_idx, count in involvement.most_common(5):
    print(f"O atom {o_idx:3d}: {count} events")
```

---

## Distance to a species at the moment of transfer

```python
from chempiler.defect import hop_species_distances

d = hop_species_distances(traj.frames, ex, formula="HO", reference="tracked")
print(f"{d['n_measured']} / {d['n_hops_total']} measured, mean {d['mean']:.2f} Å")
```

`reference` is `"tracked"` (the hopping atom), `"from"` (donor host) or `"to"`
(acceptor host).

**Read `n_measured` before `mean`.** Transfers in frames where the formula is
absent are skipped, and on a reactive trajectory those are usually the transfer
events themselves — perception loses `"HO"` exactly while the proton is shared.
On the 39-water + OH test trajectory `n_measured` is **0 of 10**: the species you
are measuring against does not exist at any moment of transfer. That is a
statement about perception, not about the chemistry, and it is the reason the
defect module exists.

---

## Hop rate vs. time

```python
import numpy as np

counts, edges = np.histogram(ex.committed_frames, bins=40)
print(f"Mean hops/bin: {counts.mean():.1f},  max: {counts.max()}")
```

A non-stationary rate signals composition changes; combine with
`segment_by_molecule_count` to restrict the analysis to stable windows.

---

## Caching

The assignment runs on every tracked atom in every frame, so cache it:

```python
ex = host_exchange(traj.frames, persistence=40, cache_file="hops_p40.npz")
```

Every call parameter and the number of frames are part of the key, so a
persistence scan wants one file per value — or use `scan_persistence`, which
re-filters an identity in memory and needs no cache at all.

---

## Unassigned atoms

With `cutoff` set, a tracked atom further than that from every host is
*unassigned*, and unassigned is a state of its own: leaving and re-entering the
host set are each counted as a transfer, with `-1` as the host and `nan` as the
jump length. Without a cutoff (the default) every atom is always assigned to its
nearest host and this cannot happen.

---

## Next steps

- [15 — Defect transport](15_defect_transport.md): follow one defect, with the
  vehicular/structural split and the diffusion coefficient
- [07 — Kinetics](07_kinetics.md): molecular-level lifetime statistics
- [08 — H-bond dynamics](08_hbond.md): H-bond network context for each transfer
