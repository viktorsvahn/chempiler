"""Topological defect transport in reactive trajectories.

A *defect* here is a host atom whose number of attached mobile ("tracked")
atoms deviates from the normal, modal coordination of that host element.
In water, oxygen normally carries two hydrogens, so an oxygen carrying one
is a ``charge = -1`` defect (hydroxide) and one carrying three is a
``charge = +1`` defect (hydronium). Nothing in this module is specific to
water or to OH-: ``host``, ``tracked``, the reference coordination and the
charge are all parameters, so the same code follows NH4+ in ammonia
(``host="N", tracked="H", charge=+1``), F- in HF, or a lithium
interstitial in an oxide (``host="O", tracked="Li"``).

The defect identity is defined **geometrically**, from nearest-host
assignment of every tracked atom, and never from molecular perception.
That matters in reactive trajectories: while a proton is shared between
two oxygens, distance-based perception merges hydroxide and its partner
water into a single ``H3O2`` molecule and the formula ``"HO"`` disappears
for a few frames. Analyses keyed on a formula (``msd(frames, "HO")``,
``hbonds_at(frames, {"HO": "O"})``, ``rdf(center={"HO": "O"})``) silently
drop exactly those frames -- the transfer events -- and so are biased
toward non-transferring configurations. A nearest-host assignment is
defined in every frame, including the shared-proton ones.

Transport is decomposed into

* **vehicular** motion -- the host atom currently carrying the defect
  diffusing bodily, and
* **structural** (Grotthuss) motion -- the identity jumping to a
  neighbouring host, ~2.5-2.8 A per hop in water,

so that ``MSD_total = MSD_veh + MSD_str + 2 C``, with ``C`` the cross
correlation between the two.

Raw transfers are dominated by rattling (A->B->A within tens of
femtoseconds), which produces no net transport. A persistence filter
collapses rattles and resolves pass-throughs (A->B->C via a short-lived
B) into committed transfers; :func:`scan_persistence` shows whether the
committed rate sits on a plateau with respect to that choice.

The same commitment filter also serves the defect-free question --
*every* transfer of a tracked atom between hosts, as in neutral water
where there is no defect to follow -- through :func:`host_exchange`.
One filter, two scopes: the two agree about what counts as a transfer,
and differ only in what they follow.

Note that ``persistence`` here is the chemical commitment time, and is
unrelated to the ``persistence`` of
:meth:`~chempiler.trajectory.ChempilerTrajectory.build`, which de-blips
perceived molecular connectivity. Nothing in this module reads
perception, so that one has no effect on anything here.

Typical usage::

    track = defect_track(traj.frames, persistence=40)        # OH- in water
    res   = defect_diffusion(track, dt=5e-3)                 # dt in ps
    hops  = defect_hops(track, dt=5e-3)
    D_inf = yeh_hummer(res["D_m2_s"], 10.76, 300.0, 0.85e-3)

    scan  = scan_persistence(track, [1, 5, 10, 20, 40, 80], dt=5e-3)
    sel   = select_persistence(scan)      # and quote sel["rate_spread"]

    ex    = host_exchange(traj.frames, persistence=40)       # every proton

References
----------
Tuckerman, Marx & Parrinello, *Nature* **417**, 925 (2002) -- OH-
transport mechanism.
Chen et al., *Nat. Chem.* **10**, 413 (2018) -- OH- vs H3O+ diffusion and
correlated transfer.
Shao et al., *Phys. Chem. Chem. Phys.* **22**, 10426 (2020) --
Hungarian-algorithm tracking of OH-.
Yeh & Hummer, *J. Phys. Chem. B* **108**, 15873 (2004) -- finite-size
correction of diffusion coefficients.
"""

import warnings
from collections import Counter
from dataclasses import dataclass, field

import numpy as np
from ase.geometry import find_mic
from scipy.optimize import linear_sum_assignment

from .msd import _windowed_msd, diffusive_window

# Boltzmann constant in J/K, for the Yeh-Hummer correction.
_KB = 1.380649e-23
# Yeh & Hummer 2004, the self-term of the periodic Oseen tensor for a
# cubic lattice.
YEH_HUMMER_XI = 2.837297

# A host-atom displacement larger than this between consecutive frames
# means the saved-frame interval is too coarse for minimum-image
# unwrapping to be trustworthy.
_MAX_STEP_WARN = 1.0


# ---------------------------------------------------------------------------
# geometry helpers
# ---------------------------------------------------------------------------

def _symbol_set(spec, what):
    """Normalise an element-symbol spec to a tuple of symbols."""
    if isinstance(spec, str):
        return (spec,)
    try:
        out = tuple(str(s) for s in spec)
    except TypeError:
        raise ValueError(
            f"{what} must be an element symbol or a sequence of them, got {spec!r}."
        ) from None
    if not out:
        raise ValueError(f"{what} must name at least one element.")
    return out


def _indices_of(frame, symbols):
    """Atom indices whose element is in *symbols*, as an int array."""
    syms = np.asarray(frame.symbols)
    return np.flatnonzero(np.isin(syms, list(symbols))).astype(np.int64)


def _mic(vectors, cell, pbc):
    """Minimum-image vectors and lengths, for any cell (ASE find_mic)."""
    v = np.asarray(vectors, dtype=float).reshape(-1, 3)
    if len(v) == 0:
        return v, np.zeros(0)
    return find_mic(v, cell, pbc=pbc)


def _pair_distances(a_pos, b_pos, cell, pbc, chunk=1 << 18):
    """Minimum-image distance matrix between two position sets.

    Uses the fractional-rounding convention -- subtract the nearest
    lattice vector -- which is what
    :mod:`~chempiler.msd` already uses, and is exact for the short,
    near-neighbour distances this is used for (nearest-host assignment,
    an H-bond distance screen, a nearest-candidate cost matrix). It is
    far cheaper than ASE's ``find_mic``, which falls back to a lattice
    search whenever any vector is longer than half the cell width and so
    dominates the cost of a per-frame all-pairs matrix. Vectors whose
    exact value matters -- jump vectors, displacements, g(r) distances --
    go through :func:`_mic` instead.

    Returns an ``(len(a_pos), len(b_pos))`` array. Rows are processed in
    chunks so memory stays bounded for large systems.
    """
    a_pos = np.asarray(a_pos, dtype=float).reshape(-1, 3)
    b_pos = np.asarray(b_pos, dtype=float).reshape(-1, 3)
    n_a, n_b = len(a_pos), len(b_pos)
    out = np.empty((n_a, n_b))
    if n_a == 0 or n_b == 0:
        return out

    cell = np.asarray(cell, dtype=float)
    periodic = np.asarray(pbc).any() and abs(np.linalg.det(cell)) > 0.0
    inv = np.linalg.inv(cell) if periodic else None

    step = max(1, chunk // max(n_b, 1))
    for start in range(0, n_a, step):
        block = a_pos[start:start + step]
        d = b_pos[None, :, :] - block[:, None, :]
        if periodic:
            flat = d.reshape(-1, 3)
            flat -= np.round(flat @ inv) @ cell
            d = flat.reshape(len(block), n_b, 3)
        out[start:start + step] = np.linalg.norm(d, axis=2)
    return out


# ---------------------------------------------------------------------------
# per-frame identity
# ---------------------------------------------------------------------------

@dataclass
class DefectIdentity:
    """Which host atom carries each defect, in every frame.

    Returned by :func:`defect_identity`. Arrays are always 2-D in
    ``(n_frames, n_defects)`` even for a single defect, so that the
    multi-defect case needs no special handling downstream; use
    ``identity.host_index[:, 0]`` for the single-defect series.

    Attributes
    ----------
    host_index : numpy.ndarray of shape (n_frames, n_defects), int
        Atom index of the host carrying each defect, per frame (the
        "O*" of a hydroxide analysis). Unfiltered -- see
        :func:`defect_track` for the persistence-filtered series.
    own : numpy.ndarray of shape (n_frames, n_defects, k_max), int
        Atom indices of the tracked atoms assigned to that host,
        right-padded with -1. ``k_max`` is the largest number any
        defect carries in any frame.
    anomalous : numpy.ndarray of shape (n_frames,), bool
        Frames where the number of candidates did not equal the number
        of defects, or where a tracked atom could not be assigned.
    anomaly_log : list of dict
        One entry per anomaly, with keys ``frame``, ``kind`` and
        ``atoms``. Kinds: ``"no_candidate"``, ``"extra_candidates"``,
        ``"odd_coordination"``, ``"unassigned_tracked"``.
    charges : numpy.ndarray of shape (n_defects,), int
        Coordination deviation of each defect slot: -1 for hydroxide in
        water, +1 for hydronium.
    reference : dict
        Normal (modal) coordination number per host element symbol.
    host, tracked : tuple of str
        The element symbols used.

    Notes
    -----
    Identity is purely geometric: a host carrying one fewer tracked atom
    than normal is a defect whatever its actual charge. A neutral
    hydroxyl radical (as in ``tests/39_water_OH_rad.traj``) is therefore
    found by exactly the same rule as hydroxide. The module never needs,
    and never infers, a formal charge.
    """

    host_index: np.ndarray
    own: np.ndarray
    anomalous: np.ndarray
    anomaly_log: list
    charges: np.ndarray
    reference: dict
    host: tuple
    tracked: tuple

    @property
    def n_frames(self):
        return self.host_index.shape[0]

    @property
    def n_defects(self):
        return self.host_index.shape[1]

    @property
    def raw(self):
        """Alias for :attr:`host_index` (the raw, unfiltered identity)."""
        return self.host_index

    @property
    def anomalous_fraction(self):
        """Fraction of frames flagged anomalous."""
        return float(self.anomalous.mean()) if self.n_frames else 0.0

    def own_of(self, t, d=0):
        """Tracked atoms carried by defect *d* in frame *t*, unpadded."""
        row = self.own[t, d]
        return row[row >= 0]

    def save(self, path, param_key=""):
        """Write this identity to a compressed ``.npz`` file.

        *param_key* is stored alongside and checked by :meth:`load`, so a
        cache made with different parameters is not silently reused.
        """
        return _save_identity(self, path, param_key)

    @staticmethod
    def load(path):
        """Read a file written by :meth:`save`.

        Returns
        -------
        identity : DefectIdentity
        param_key : str
        """
        return _load_identity(path)


def _as_identity(obj, what="identity"):
    """A :class:`DefectIdentity` from either an identity or a track.

    Every analysis that needs the per-frame identity accepts the
    :class:`DefectTrack` it came from as well, so a caller who already
    built a track does not have to reach into ``track.identity``.
    """
    if isinstance(obj, DefectTrack):
        return obj.identity
    if isinstance(obj, DefectIdentity):
        return obj
    raise TypeError(
        f"{what} must be a DefectIdentity or a DefectTrack, got "
        f"{type(obj).__name__}."
    )


def _identity_key(identity, identity_kwargs):
    """Cache-key fragments describing which defect is being followed.

    From the supplied identity when there is one -- it already fixes the
    choice -- and otherwise from the keyword arguments that will be passed
    to :func:`defect_identity`, defaults included, so that an explicit
    ``charge=-1`` and the default produce the same key.
    """
    if identity is not None:
        ident = _as_identity(identity)
        return {
            "host": list(ident.host),
            "tracked": list(ident.tracked),
            "charge": [int(c) for c in ident.charges],
            "reference": {str(k): int(v) for k, v in ident.reference.items()},
            "n_defects": int(ident.n_defects),
        }
    kw = dict(identity_kwargs)
    ref = kw.get("reference")
    return {
        "host": kw.get("host", "O"),
        "tracked": kw.get("tracked", "H"),
        "charge": kw.get("charge", -1),
        "reference": (dict(ref) if isinstance(ref, dict) else ref),
        "n_defects": kw.get("n_defects", 1),
        "cutoff": kw.get("cutoff"),
        "sample": int(kw.get("sample", 20)),
    }


def _reference_coordination(frames, host_idx, trk_idx, host_syms, cutoff, sample):
    """Modal number of tracked atoms per host, for each host element."""
    n = len(frames)
    picks = np.unique(np.linspace(0, n - 1, min(sample, n)).astype(int))
    seen = {s: Counter() for s in set(host_syms)}
    for t in picks:
        frame = frames[int(t)]
        counts, _, _ = _assign_frame(frame, host_idx, trk_idx, cutoff)
        for s, c in zip(host_syms, counts):
            seen[s][int(c)] += 1
    ref = {}
    for s, counter in seen.items():
        if not counter:
            raise ValueError(f"No {s} hosts found to infer a reference coordination from.")
        # Most common count; ties broken toward the larger coordination so a
        # system that is half defective does not pick the defect as normal.
        top = max(counter.values())
        ref[s] = max(c for c, v in counter.items() if v == top)
    return ref


def _assign_frame(frame, host_idx, trk_idx, cutoff):
    """Assign every tracked atom to its nearest host in one frame.

    Returns
    -------
    counts : numpy.ndarray of shape (n_host,), int
        Tracked atoms assigned to each host (positions in *host_idx*).
    nearest : numpy.ndarray of shape (n_tracked,), int
        Host position each tracked atom is assigned to, -1 if unassigned.
    hpos : numpy.ndarray of shape (n_host, 3)
        Host positions in this frame (wrapped, as stored).
    """
    pos = frame.atoms.get_positions()
    cell = frame.atoms.get_cell()
    pbc = frame.atoms.pbc
    hpos = pos[host_idx]
    n_host = len(host_idx)

    if len(trk_idx) == 0:
        return np.zeros(n_host, dtype=np.int64), np.zeros(0, dtype=np.int64), hpos

    d = _pair_distances(pos[trk_idx], hpos, cell, pbc)
    nearest = d.argmin(axis=1)
    if cutoff is not None:
        too_far = d[np.arange(len(trk_idx)), nearest] > cutoff
        nearest = np.where(too_far, -1, nearest)
    counts = np.bincount(nearest[nearest >= 0], minlength=n_host).astype(np.int64)
    return counts, nearest.astype(np.int64), hpos


def _match_slots(prev, cand, hpos, cell, pbc):
    """Carry defect slots from one frame to the next.

    A slot whose previous host is still a candidate keeps it. The
    remaining slots are matched to the remaining candidates by minimum-cost
    bipartite assignment on minimum-image host-host distance (Hungarian
    algorithm, as in :func:`~chempiler.segmentation.stitch_identity_tracks`
    and in Shao et al. 2020). A slot with no candidate left keeps its
    previous host.
    """
    out = list(prev)
    cand_set = set(int(c) for c in cand)
    taken = {p for p in out if p in cand_set}
    # sorted, so the assignment does not depend on set iteration order
    free = sorted(c for c in cand_set if c not in taken)
    need = [i for i, p in enumerate(out) if p not in cand_set]

    if need and free:
        a = hpos[[out[i] for i in need]]
        b = hpos[free]
        cost = _pair_distances(a, b, cell, pbc)
        rows, cols = linear_sum_assignment(cost)
        for r, c in zip(rows, cols):
            out[need[r]] = free[c]
    return out


def defect_identity(frames, host="O", tracked="H", reference=None, charge=-1,
                    n_defects=1, cutoff=None, sample=20, verbose=True,
                    cache_file=None):
    """Locate a coordination defect in every frame, from geometry alone.

    Every *tracked* atom is assigned to its nearest *host* atom under the
    minimum-image convention. A host carrying ``reference + charge``
    tracked atoms is a candidate defect, where ``reference`` is the normal
    (modal) coordination of that host element. For water
    (``host="O", tracked="H"``) the reference is 2, so ``charge=-1``
    finds hydroxide and ``charge=+1`` finds hydronium.

    The assignment uses no molecular perception, so the defect is located
    in every frame -- including the shared-proton frames in which
    distance-based perception merges the defect into a larger molecule and
    its formula disappears. See the module docstring.

    Parameters
    ----------
    frames : list of Frame
    host : str or sequence of str
        Element symbol(s) of the host lattice/solvent atoms (``"O"`` for
        water). A sequence allows mixed hosts, e.g. ``("O", "N")``; the
        reference coordination is then inferred per element.
    tracked : str or sequence of str
        Element symbol(s) of the mobile species (``"H"`` for protons,
        ``"Li"`` for a lithium conductor).
    reference : int or dict, optional
        Normal coordination number of a host. An int applies to every
        host element, a dict gives one per element symbol. Inferred from
        the trajectory when None (default), as the most common count over
        *sample* frames.
    charge : int, tuple of int, or None
        Coordination deviation that defines the defect: -1 for one
        tracked atom missing (hydroxide, amide), +1 for one extra
        (hydronium, ammonium). A tuple follows several defect types at
        once, e.g. ``(-1, +1)``. None follows every deviation present in
        the first frame.
    n_defects : int, dict, or None
        Number of defects expected *per charge value*. A dict gives one
        count per charge. None counts them in the first frame. Default 1.
    cutoff : float, optional
        Maximum host-tracked distance in Ångström. A tracked atom further
        than this from every host is left unassigned and logged. None
        (default) always assigns to the nearest host.
    sample : int
        Number of frames sampled when inferring *reference* (default 20).
    verbose : bool
        Print a one-line summary (default True).
    cache_file : str or Path, optional
        Compressed ``.npz`` cache, as elsewhere in the suite: written on
        a miss, read on a hit. Every call parameter and the number of
        frames are stored and checked on load, so a cache from a
        different call or trajectory raises rather than being reused.
        Worth setting -- this assigns every tracked atom in every frame.

    Returns
    -------
    DefectIdentity

    Raises
    ------
    ValueError
        If the first frame does not contain exactly the expected number of
        candidates for some charge (the candidates are listed), or if no
        host or tracked atoms are present.

    Warns
    -----
    UserWarning
        When more than 1% of frames are anomalous -- the defect
        definition, the ``cutoff``, or the saved-frame interval should
        then be reconsidered before the result is used.

    Examples
    --------
    >>> ident = defect_identity(traj.frames)                    # OH- in water
    >>> ident = defect_identity(traj.frames, charge=+1)         # H3O+ in water
    >>> ident = defect_identity(traj.frames, host="N", charge=+1)   # NH4+
    >>> ident = defect_identity(traj.frames, charge=(-1, +1), n_defects=1)
    """
    if len(frames) == 0:
        raise ValueError("frames is empty.")

    if cache_file is not None:
        from .core.diskcache import cached_result, param_key
        key = param_key(n_frames=len(frames), **_identity_key(
            None, dict(host=host, tracked=tracked, reference=reference,
                       charge=charge, n_defects=n_defects, cutoff=cutoff,
                       sample=sample)))
        return cached_result(
            cache_file, key, 'defect_identity', 'defect-identity',
            lambda: defect_identity(frames, host=host, tracked=tracked,
                                    reference=reference, charge=charge,
                                    n_defects=n_defects, cutoff=cutoff,
                                    sample=sample, verbose=verbose),
            DefectIdentity.load,
            lambda result, path, param_key="": result.save(path, param_key),
        )

    host = _symbol_set(host, "host")
    tracked = _symbol_set(tracked, "tracked")

    host_idx = _indices_of(frames[0], host)
    trk_idx = _indices_of(frames[0], tracked)
    if len(host_idx) == 0:
        raise ValueError(f"No atoms of host element(s) {host} in the trajectory.")
    if len(trk_idx) == 0:
        raise ValueError(f"No atoms of tracked element(s) {tracked} in the trajectory.")

    host_syms = [frames[0].symbols[i] for i in host_idx]

    if reference is None:
        reference = _reference_coordination(frames, host_idx, trk_idx,
                                            host_syms, cutoff, sample)
    elif isinstance(reference, (int, np.integer)):
        reference = {s: int(reference) for s in set(host_syms)}
    else:
        reference = {str(k): int(v) for k, v in dict(reference).items()}
        missing = set(host_syms) - set(reference)
        if missing:
            raise ValueError(f"reference is missing host element(s) {sorted(missing)}.")
    ref_vec = np.array([reference[s] for s in host_syms], dtype=np.int64)

    # --- first frame fixes the defect slots -------------------------------
    counts0, nearest0, hpos0 = _assign_frame(frames[0], host_idx, trk_idx, cutoff)
    dev0 = counts0 - ref_vec

    if charge is None:
        charges_req = tuple(sorted(int(q) for q in np.unique(dev0) if q != 0))
        if not charges_req:
            raise ValueError(
                "charge=None but the first frame has no host with an anomalous "
                f"coordination (reference={reference}). Nothing to track."
            )
    elif isinstance(charge, (int, np.integer)):
        charges_req = (int(charge),)
    else:
        charges_req = tuple(sorted(int(q) for q in charge))
    if 0 in charges_req:
        raise ValueError("charge=0 is not a defect; it is the reference coordination.")

    if n_defects is None:
        want = {q: int((dev0 == q).sum()) for q in charges_req}
    elif isinstance(n_defects, (int, np.integer)):
        want = {q: int(n_defects) for q in charges_req}
    else:
        want = {int(k): int(v) for k, v in dict(n_defects).items()}
        missing = set(charges_req) - set(want)
        if missing:
            raise ValueError(f"n_defects is missing charge(s) {sorted(missing)}.")

    slots, slot_charges = [], []
    for q in charges_req:
        cand = np.flatnonzero(dev0 == q)
        if want[q] < 1:
            raise ValueError(f"n_defects for charge {q:+d} must be at least 1.")
        if len(cand) != want[q]:
            listed = ", ".join(
                f"atom {int(host_idx[c])} ({host_syms[c]}, {int(counts0[c])} {'/'.join(tracked)})"
                for c in cand
            ) or "none"
            raise ValueError(
                f"Frame 0 has {len(cand)} candidate(s) of charge {q:+d} but "
                f"n_defects={want[q]} was expected. Candidates: {listed}. "
                f"Reference coordination: {reference}. Pass n_defects=, "
                f"reference=, or a cutoff= to disambiguate, or start from a "
                f"different frame."
            )
        slots.extend(int(c) for c in cand)
        slot_charges.extend([q] * len(cand))

    slot_charges = np.array(slot_charges, dtype=np.int64)
    n_slots = len(slots)
    expected_dev = {0, *charges_req}

    # --- walk the trajectory ----------------------------------------------
    n = len(frames)
    host_series = np.empty((n, n_slots), dtype=np.int64)
    own_series = []
    anomalous = np.zeros(n, dtype=bool)
    anomaly_log = []

    counts, nearest, hpos = counts0, nearest0, hpos0
    for t in range(n):
        frame = frames[t]
        if t > 0:
            counts, nearest, hpos = _assign_frame(frame, host_idx, trk_idx, cutoff)
        dev = counts - ref_vec

        if t > 0:
            cell = frame.atoms.get_cell()
            pbc = frame.atoms.pbc
            start = 0
            for q in charges_req:
                k = want[q]
                cand = np.flatnonzero(dev == q)
                if len(cand) != k:
                    anomalous[t] = True
                    anomaly_log.append({
                        "frame": t,
                        "kind": "no_candidate" if len(cand) == 0 else "extra_candidates",
                        "atoms": [int(host_idx[c]) for c in cand],
                        "charge": q,
                    })
                slots[start:start + k] = _match_slots(
                    slots[start:start + k], cand, hpos, cell, pbc)
                start += k

        odd = np.flatnonzero(~np.isin(dev, list(expected_dev)))
        if len(odd):
            anomalous[t] = True
            anomaly_log.append({
                "frame": t, "kind": "odd_coordination",
                "atoms": [int(host_idx[c]) for c in odd],
                "deviation": [int(dev[c]) for c in odd],
            })
        free = np.flatnonzero(nearest < 0)
        if len(free):
            anomalous[t] = True
            anomaly_log.append({
                "frame": t, "kind": "unassigned_tracked",
                "atoms": [int(trk_idx[i]) for i in free],
            })

        host_series[t] = host_idx[slots]
        own_series.append([trk_idx[nearest == s].tolist() for s in slots])

    k_max = max((len(o) for row in own_series for o in row), default=0)
    own = np.full((n, n_slots, max(k_max, 1)), -1, dtype=np.int64)
    for t, row in enumerate(own_series):
        for d, members in enumerate(row):
            own[t, d, :len(members)] = members

    ident = DefectIdentity(
        host_index=host_series, own=own, anomalous=anomalous,
        anomaly_log=anomaly_log, charges=slot_charges, reference=reference,
        host=host, tracked=tracked,
    )

    frac = ident.anomalous_fraction
    if verbose:
        print(f"[Chempiler] defect identity: {n_slots} defect(s) "
              f"{'/'.join(f'{q:+d}' for q in charges_req)} on {'/'.join(host)} "
              f"(reference {reference}), {frac * 100:.2f}% anomalous frames")
    if frac > 0.01:
        warnings.warn(
            f"{frac * 100:.1f}% of frames are anomalous: the number of "
            f"candidate defects differed from the expected "
            f"{n_slots}, a host had an unexpected coordination, or a tracked "
            f"atom was unassigned. The identity in those frames falls back to "
            f"the previous host. Check 'reference', 'charge', 'cutoff' and the "
            f"saved-frame interval before using this result.",
            UserWarning, stacklevel=2,
        )
    return ident


# ---------------------------------------------------------------------------
# persistence filter
# ---------------------------------------------------------------------------

def _dwells(series):
    """Maximal runs of a constant identity, as mutable dwell records.

    Each record carries the hops of the transfer that *entered* it:
    ``via`` is the tuple of intermediate hosts passed through and
    ``hops`` the raw frame index of each elementary hop, so
    ``len(hops) == len(via) + 1`` for every dwell but the first.
    """
    series = np.asarray(series)
    out = []
    start = 0
    for t in range(1, len(series) + 1):
        if t == len(series) or series[t] != series[start]:
            out.append({"host": int(series[start]), "start": start, "end": t,
                        "via": (), "hops": (start,) if start else ()})
            start = t
    return out


def commit_identity(series, persistence):
    """Collapse rattling and pass-throughs into committed transfers.

    The raw identity series is cut into dwells. While any interior dwell
    is shorter than *persistence* frames, the shortest such dwell *k* is
    resolved:

    * **rattle** -- the dwells on either side are on the same host
      (A->B->A), so all three merge into one dwell on A and the two raw
      transfers are discarded;
    * **pass-through** -- they are on different hosts (A->B->C), so dwell
      *k* is deleted, its first ``n // 2`` frames go to A and the rest to
      C, and the committed transfer A->C records B as an intermediate.

    Because every step removes at least one dwell, the procedure
    terminates. The first and last dwells are exempt: a short dwell at
    either end has no neighbour on one side to judge it against.

    Parameters
    ----------
    series : array-like of int
        Raw identity, one host atom index per frame.
    persistence : int
        Minimum committed dwell length in frames.

    Returns
    -------
    committed : numpy.ndarray of shape (n_frames,), int
        Filtered identity.
    transfers : list of dict
        One per committed transfer, with keys ``frame`` (the boundary),
        ``from_host``, ``to_host``, ``via`` (tuple of intermediate hosts,
        empty when direct) and ``hops`` (raw frame of each elementary
        hop).
    log : dict
        ``n_raw``, ``n_rattles``, ``n_pass_through``, ``n_committed``.

    Notes
    -----
    A persistence filter of this kind is the standard way to separate
    productive proton transfers from barrierless rattling (Tuckerman,
    Marx & Parrinello, *Nature* **417**, 925, 2002). The committed rate
    depends on the choice, so check it against
    :func:`scan_persistence`.
    """
    persistence = int(persistence)
    if persistence < 1:
        raise ValueError(f"persistence must be at least 1 frame, got {persistence}.")
    if len(np.asarray(series)) == 0:
        raise ValueError("series is empty.")

    dwells = _dwells(series)
    n_raw = len(dwells) - 1
    n_rattles = 0
    n_pass = 0

    while True:
        short = [k for k in range(1, len(dwells) - 1)
                 if dwells[k]["end"] - dwells[k]["start"] < persistence]
        if not short:
            break
        k = min(short, key=lambda i: dwells[i]["end"] - dwells[i]["start"])
        prev, cur, nxt = dwells[k - 1], dwells[k], dwells[k + 1]

        if prev["host"] == nxt["host"]:
            # A -> B -> A: no net transport, drop both raw hops.
            prev["end"] = nxt["end"]
            del dwells[k:k + 2]
            n_rattles += 1
        else:
            # A -> B -> C with B too short to be committed: B becomes an
            # intermediate of a single committed transfer A -> C.
            split = cur["start"] + (cur["end"] - cur["start"]) // 2
            prev["end"] = split
            nxt["start"] = split
            nxt["via"] = cur["via"] + (cur["host"],) + nxt["via"]
            nxt["hops"] = cur["hops"] + nxt["hops"]
            del dwells[k]
            n_pass += 1

    committed = np.empty(len(series), dtype=np.int64)
    for d in dwells:
        committed[d["start"]:d["end"]] = d["host"]

    transfers = [
        {"frame": d["start"], "from_host": dwells[i - 1]["host"],
         "to_host": d["host"], "via": d["via"], "hops": d["hops"]}
        for i, d in enumerate(dwells) if i > 0
    ]
    log = {"n_raw": n_raw, "n_rattles": n_rattles,
           "n_pass_through": n_pass, "n_committed": len(transfers)}
    return committed, transfers, log


def _resolve_persistence(persistence, tau_commit, dt):
    """Turn a persistence in frames or a commit time into frames."""
    if persistence is not None and tau_commit is not None:
        raise ValueError("Give either persistence (frames) or tau_commit, not both.")
    if persistence is not None:
        return int(persistence)
    if tau_commit is None:
        raise ValueError(
            "A commitment criterion is required: pass persistence (in frames) "
            "or tau_commit together with dt. There is no safe default -- the "
            "right value depends on the saved-frame interval. In liquid water "
            "~0.2 ps is a reasonable starting point; confirm with "
            "scan_persistence() that the committed rate is on a plateau."
        )
    if dt is None:
        raise ValueError("tau_commit requires dt (time per frame, same units).")
    return max(1, int(round(float(tau_commit) / float(dt))))


# ---------------------------------------------------------------------------
# continuous defect trajectory
# ---------------------------------------------------------------------------

@dataclass
class DefectTrack:
    """Continuous, unwrapped defect position decomposed into its two parts.

    Returned by :func:`defect_track`. Position arrays are
    ``(n_frames, n_defects, 3)`` in Ångström.

    Attributes
    ----------
    identity : DefectIdentity
        The raw, per-frame identity this track was filtered from.
    committed : numpy.ndarray of shape (n_frames, n_defects), int
        Persistence-filtered host atom index.
    x : numpy.ndarray of shape (n_frames, n_defects, 3)
        Unwrapped defect position, ``x[0] + x_veh + x_str``.
    x_veh, x_str : numpy.ndarray of shape (n_frames, n_defects, 3)
        Cumulative vehicular and structural displacement, both zero in
        frame 0.
    persistence : int
        Commitment threshold used, in frames.
    transfers : list of list of dict
        Committed transfers per defect, from :func:`commit_identity`.
    filter_log : dict
        Totals over all defects: ``n_raw``, ``n_rattles``,
        ``n_pass_through``, ``n_committed``, plus ``per_defect``.
    max_host_step : float
        Largest minimum-image displacement of any host atom between
        consecutive frames, in Å. A value approaching half the cell
        width means the saved-frame interval is too coarse to unwrap.

    Notes
    -----
    Increments are assigned frame by frame: between two frames on the
    same host the defect inherits that host's own minimum-image
    displacement (vehicular), and at a committed transfer it takes the
    jump vector between the two hosts evaluated in the frame(s) of the
    elementary hop(s) (structural). A transfer frame therefore
    contributes no vehicular term, which is the convention of this
    module.
    """

    identity: DefectIdentity
    committed: np.ndarray
    x: np.ndarray
    x_veh: np.ndarray
    x_str: np.ndarray
    persistence: int
    transfers: list
    filter_log: dict
    max_host_step: float = 0.0

    @property
    def n_frames(self):
        return self.x.shape[0]

    @property
    def n_defects(self):
        return self.x.shape[1]

    def tracks(self, which="total"):
        """Per-defect position arrays as a list, for the MSD estimators.

        Parameters
        ----------
        which : {"total", "vehicular", "structural"}
        """
        arr = {"total": self.x, "vehicular": self.x_veh,
               "structural": self.x_str}[which]
        return [np.ascontiguousarray(arr[:, d, :]) for d in range(self.n_defects)]

    def save(self, path, param_key=""):
        """Write this track to a compressed ``.npz`` file.

        *param_key* is stored alongside and checked by :meth:`load`, so a
        cache made with different parameters is not silently reused.
        """
        return _save_track(self, path, param_key)

    @staticmethod
    def load(path):
        """Read a file written by :meth:`save`.

        Returns
        -------
        track : DefectTrack
        param_key : str
        """
        return _load_track(path)


def defect_track(frames, persistence=None, tau_commit=None, dt=None,
                 identity=None, verbose=True, cache_file=None,
                 **identity_kwargs):
    """Build the continuous defect trajectory and its vehicular/structural split.

    Parameters
    ----------
    frames : list of Frame
    persistence : int, optional
        Minimum committed dwell length in frames. This is the *chemical
        commitment time* -- how long the defect must sit on a host for the
        transfer to count. It is unrelated to the ``persistence`` of
        :meth:`ChempilerTrajectory.build`, which de-blips the perceived
        molecular connectivity and has no effect here: the identity this
        filter runs on comes from nearest-host assignment, not perception.
    tau_commit : float, optional
        The same threshold as a time; requires *dt*. Converted with
        ``round(tau_commit / dt)``.
    dt : float, optional
        Time per frame, used only to interpret *tau_commit*.
    identity : DefectIdentity or DefectTrack, optional
        A previously computed identity, to avoid recomputing it. When
        None, :func:`defect_identity` is called with
        *identity_kwargs*. Passing a track reuses its identity, which is
        how a persistence scan avoids repeating the per-frame assignment.
    verbose : bool
        Print a one-line summary (default True).
    cache_file : str or Path, optional
        Compressed ``.npz`` cache, as elsewhere in the suite: written on
        a miss, read on a hit. The identity parameters, *persistence* and
        the number of frames are stored and checked on load, so a cache
        from a different call or trajectory raises rather than being
        reused. The identity travels inside the file, so a cache hit
        needs no second call.
    **identity_kwargs
        Passed to :func:`defect_identity` (``host``, ``tracked``,
        ``charge``, ``reference``, ``n_defects``, ``cutoff``).

    Returns
    -------
    DefectTrack

    Raises
    ------
    ValueError
        If neither *persistence* nor *tau_commit* is given, if
        *tau_commit* is given without *dt*, or if *cache_file* exists but
        was written for a different call.

    Warns
    -----
    UserWarning
        When a host atom moves more than 1 Å between consecutive frames:
        minimum-image unwrapping then cannot be trusted and the saved
        trajectory needs a finer frame interval.

    Examples
    --------
    >>> track = defect_track(traj.frames, persistence=40)
    >>> track = defect_track(traj.frames, tau_commit=0.2, dt=5e-3)   # ps
    >>> track = defect_track(traj.frames, persistence=40, charge=+1)  # H3O+
    >>> track = defect_track(traj.frames, persistence=40,
    ...                      cache_file="defect_track.npz")
    """
    persistence = _resolve_persistence(persistence, tau_commit, dt)

    if cache_file is not None:
        from .core.diskcache import cached_result, param_key
        key = param_key(persistence=int(persistence), n_frames=len(frames),
                        **_identity_key(identity, identity_kwargs))
        return cached_result(
            cache_file, key, 'defect_track', 'defect-track',
            lambda: defect_track(frames, persistence=persistence,
                                 identity=identity, verbose=verbose,
                                 **identity_kwargs),
            DefectTrack.load,
            lambda result, path, param_key="": result.save(path, param_key),
        )

    if identity is None:
        identity = defect_identity(frames, verbose=verbose, **identity_kwargs)
    elif identity_kwargs:
        raise ValueError(
            "identity= and identity keyword arguments are mutually exclusive; "
            "the supplied identity already fixes them."
        )
    else:
        identity = _as_identity(identity)
    if identity.n_frames != len(frames):
        raise ValueError(
            f"identity covers {identity.n_frames} frames but {len(frames)} were "
            f"passed."
        )

    n, n_def = identity.n_frames, identity.n_defects
    host_idx = _indices_of(frames[0], identity.host)
    # atom index -> position in host_idx
    where = np.full(int(host_idx.max()) + 1, -1, dtype=np.int64)
    where[host_idx] = np.arange(len(host_idx))

    committed = np.empty((n, n_def), dtype=np.int64)
    transfers, logs = [], []
    for d in range(n_def):
        c, tr, log = commit_identity(identity.host_index[:, d], persistence)
        committed[:, d] = c
        transfers.append(tr)
        logs.append(log)

    # Every (frame, host_a, host_b) jump vector the committed transfers need.
    needed = {}
    for d in range(n_def):
        for tr in transfers[d]:
            chain = (tr["from_host"], *tr["via"], tr["to_host"])
            for step, t_hop in enumerate(tr["hops"]):
                needed.setdefault(int(t_hop), set()).add(
                    (int(chain[step]), int(chain[step + 1])))

    veh_inc = np.zeros((n, n_def, 3))
    jump = {}
    max_step = 0.0
    prev_hpos = None

    for t in range(n):
        frame = frames[t]
        cell = frame.atoms.get_cell()
        pbc = frame.atoms.pbc
        hpos = frame.atoms.get_positions()[host_idx]

        if prev_hpos is not None:
            dmic, dlen = _mic(hpos - prev_hpos, cell, pbc)
            max_step = max(max_step, float(dlen.max()) if len(dlen) else 0.0)
            same = committed[t] == committed[t - 1]
            if same.any():
                rows = where[committed[t][same]]
                veh_inc[t, same] = dmic[rows]

        if t in needed:
            pairs = sorted(needed[t])
            a = hpos[where[[p[0] for p in pairs]]]
            b = hpos[where[[p[1] for p in pairs]]]
            vec, _ = _mic(b - a, cell, pbc)
            for pair, v in zip(pairs, vec):
                jump[(t, *pair)] = v

        prev_hpos = hpos

    str_inc = np.zeros((n, n_def, 3))
    for d in range(n_def):
        for tr in transfers[d]:
            chain = (tr["from_host"], *tr["via"], tr["to_host"])
            total = np.zeros(3)
            for step, t_hop in enumerate(tr["hops"]):
                total += jump[(int(t_hop), int(chain[step]), int(chain[step + 1]))]
            str_inc[tr["frame"], d] = total

    x_veh = np.cumsum(veh_inc, axis=0)
    x_str = np.cumsum(str_inc, axis=0)
    origin = frames[0].atoms.get_positions()[identity.host_index[0]]
    x = origin[None, :, :] + x_veh + x_str

    filter_log = {
        k: int(sum(l[k] for l in logs))
        for k in ("n_raw", "n_rattles", "n_pass_through", "n_committed")
    }
    filter_log["per_defect"] = logs

    track = DefectTrack(
        identity=identity, committed=committed, x=x, x_veh=x_veh, x_str=x_str,
        persistence=persistence, transfers=transfers, filter_log=filter_log,
        max_host_step=max_step,
    )

    if verbose:
        print(f"[Chempiler] defect track: {filter_log['n_raw']} raw transfer(s) "
              f"-> {filter_log['n_committed']} committed "
              f"({filter_log['n_rattles']} rattle(s), "
              f"{filter_log['n_pass_through']} pass-through(s)) "
              f"at persistence={persistence} frame(s)")
    if max_step > _MAX_STEP_WARN:
        warnings.warn(
            f"A host atom moves up to {max_step:.2f} Å between consecutive "
            f"frames, more than {_MAX_STEP_WARN:g} Å. Minimum-image unwrapping "
            f"assumes a displacement well below half the cell width, so the "
            f"defect trajectory may contain spurious jumps. Save frames more "
            f"often.",
            UserWarning, stacklevel=2,
        )
    return track


# ---------------------------------------------------------------------------
# MSD and diffusion
# ---------------------------------------------------------------------------

def _cross_msd(tracks_a, tracks_b, max_lag):
    """Windowed cross correlation ``<da . db>`` of two matched track lists."""
    s = np.zeros(max_lag)
    c = np.zeros(max_lag, dtype=np.int64)
    for a, b in zip(tracks_a, tracks_b):
        T = len(a)
        for lag in range(1, min(max_lag, T - 1) + 1):
            da = a[lag:] - a[:T - lag]
            db = b[lag:] - b[:T - lag]
            s[lag - 1] += float((da * db).sum())
            c[lag - 1] += T - lag
    with np.errstate(invalid="ignore"):
        return np.where(c > 0, s / np.maximum(c, 1), np.nan), c


def defect_msd(track, max_lag=None, block_size=None, n_blocks=None, dt=None):
    """MSD of the defect, split into vehicular and structural parts.

    All time origins are used, as in :func:`chempiler.msd.msd`. Because
    ``x = x(0) + x_veh + x_str``, the three curves satisfy
    ``total = vehicular + structural + 2 * cross`` exactly at every lag.

    Parameters
    ----------
    track : DefectTrack
    max_lag : int, optional
        Maximum lag in frames. Defaults to half the trajectory length.
    block_size : int, optional
        Block size in frames for per-lag standard errors. Mutually
        exclusive with *n_blocks*.
    n_blocks : int, optional
        Number of equal blocks instead of a block size.
    dt : float, optional
        Time per frame; when given, ``lags`` is returned in those units.

    Returns
    -------
    dict with keys
        ``lags``, ``total``, ``vehicular``, ``structural``, ``cross``
        (all length ``max_lag``, MSDs in Å²), ``n_samples``, and, with
        blocking, ``total_err``, ``vehicular_err``, ``structural_err``
        and ``block_size``.

        ``n_samples`` counts *overlapping* origin windows (``T - lag``
        per track) and is therefore not a count of independent samples;
        with blocking it becomes the number of contributing blocks
        instead, following :func:`chempiler.msd._windowed_msd`.

    Notes
    -----
    The blocked errors come from :func:`chempiler.msd._windowed_msd`,
    which takes the spread of per-block MSD curves. That treats blocks as
    independent without testing it; for a plateau-tested error use
    :func:`chempiler.core.statistics.blocked_stderr` on the per-origin
    squared displacements.
    """
    if block_size is not None and n_blocks is not None:
        raise ValueError("Specify only one of block_size or n_blocks, not both.")

    n = track.n_frames
    if max_lag is None:
        max_lag = max(1, n // 2)
    max_lag = int(max_lag)

    bs = None
    if block_size is not None:
        bs = int(block_size)
    elif n_blocks is not None:
        bs = max(1, n // int(n_blocks))

    out = {}
    for name in ("total", "vehicular", "structural"):
        tracks = track.tracks(name)
        if bs is None:
            vals, counts = _windowed_msd(tracks, max_lag)
        else:
            vals, counts, err = _windowed_msd(tracks, max_lag, block_size=bs)
            out[f"{name}_err"] = err
        out[name] = vals
        if name == "total":
            out["n_samples"] = counts

    cross, _ = _cross_msd(track.tracks("vehicular"), track.tracks("structural"),
                          max_lag)
    out["cross"] = cross
    out["lags"] = np.arange(1, max_lag + 1, dtype=float) * (dt if dt else 1.0)
    if bs is not None:
        out["block_size"] = bs
    return out


def defect_van_hove(track, lags=(1, 10, 50, 200), rmax=None, dr=0.1,
                    kde=False, kde_bandwidth=None, dt=None):
    """Self Van Hove function of the defect, split like :func:`defect_msd`.

    The displacement distribution behind :func:`defect_msd`: for each lag,
    the radial probability p(r, τ) = 4πr² G_s(r, τ) of the total,
    vehicular and structural displacement of the defect, with all time
    origins used. The structural part is a sum of committed host-to-host
    jumps, so for OH⁻ it shows peaks near multiples of the O–O distance
    (~2.5–2.8 Å) at short lags. The jumps of a molecule-level
    :func:`chempiler.vanhove.van_hove` with ``stitch=True`` only
    approximate this.

    Parameters
    ----------
    track : DefectTrack
    lags : iterable of int
        Lag times in frames.
    rmax : float, optional
        Maximum displacement in Å. Defaults to 1.1 × the 99th percentile of
        the displacements at the largest lag, the largest over the three
        parts, so that all three share one r grid.
    dr : float
        Bin width in Å.
    kde, kde_bandwidth
        Gaussian smoothing, as in :func:`chempiler.vanhove.van_hove`.
    dt : float, optional
        Time per frame; when given, ``lags`` is returned in those units.

    Returns
    -------
    dict with keys
        ``r`` (bin centres, Å), ``lags``, ``total``, ``vehicular``,
        ``structural`` (each of shape ``(len(lags), len(r))``, normalised so
        ∫ p dr = 1), ``total_peak``, ``vehicular_peak``, ``structural_peak``
        (peak position per lag, Å; NaN with no samples) and ``n_samples``
        (overlapping origin windows per lag, as in :func:`defect_msd`).

    Notes
    -----
    Unlike the MSD there is no exact decomposition: the distribution of
    ``|Δx_veh + Δx_str|`` is not a combination of the two separate
    distributions. A structural row that is mostly at r = 0 means few
    committed transfers fall inside that lag.

    The returned arrays plot directly with
    :func:`chempiler.vanhove.van_hove_heatmap`, e.g.
    ``van_hove_heatmap(res["r"], res["structural"], res["lags"])``.
    """
    from .vanhove import _auto_rmax, _peak_positions, _radial_histograms

    lags = [int(lag) for lag in lags]
    if not lags or min(lags) < 1:
        raise ValueError("lags must be positive integers (frames).")
    if max(lags) >= track.n_frames:
        raise ValueError(f"Largest lag {max(lags)} needs more than "
                         f"{track.n_frames} frames.")

    parts = ("total", "vehicular", "structural")
    tracks = {name: track.tracks(name) for name in parts}
    if rmax is None:
        rmax = _auto_rmax(list(tracks.values()), max(lags))

    out = {}
    for name in parts:
        r, p, n = _radial_histograms(tracks[name], lags, rmax=rmax, dr=dr,
                                     kde=kde, kde_bandwidth=kde_bandwidth)
        out[name] = p
        out[f"{name}_peak"] = _peak_positions(r, p, n)
        if name == "total":
            out["n_samples"] = n
    out["r"] = r
    out["lags"] = np.asarray(lags, dtype=float) * (dt if dt else 1.0)
    return out


_TIME_SECONDS = {"s": 1.0, "ms": 1e-3, "us": 1e-6, "ns": 1e-9,
                 "ps": 1e-12, "fs": 1e-15}


def _fit_slope(lags, msd):
    """Least-squares slope and intercept of MSD against lag."""
    good = np.isfinite(lags) & np.isfinite(msd)
    if good.sum() < 2:
        return np.nan, np.nan
    slope, intercept = np.polyfit(lags[good], msd[good], 1)
    return float(slope), float(intercept)


def _loglog_slope(lags, msd):
    """Log-log slope alpha of MSD against lag (1 for Fickian diffusion)."""
    good = (lags > 0) & (msd > 0) & np.isfinite(msd)
    if good.sum() < 2:
        return np.nan
    return float(np.polyfit(np.log(lags[good]), np.log(msd[good]), 1)[0])


def _host_tracks(frames, host_symbols):
    """Unwrapped trajectory of every host atom, as a list of (n_frames, 3)."""
    host_idx = _indices_of(frames[0], host_symbols)
    n = len(frames)
    unwrapped = np.empty((n, len(host_idx), 3))
    prev = frames[0].atoms.get_positions()[host_idx]
    unwrapped[0] = prev
    for t in range(1, n):
        frame = frames[t]
        pos = frame.atoms.get_positions()[host_idx]
        d, _ = _mic(pos - prev, frame.atoms.get_cell(), frame.atoms.pbc)
        unwrapped[t] = unwrapped[t - 1] + d
        prev = pos
    return [np.ascontiguousarray(unwrapped[:, i, :]) for i in range(len(host_idx))]


def _mean_box_length(frames):
    """Time-averaged cube-root cell volume, and whether every cell is cubic."""
    lengths, cubic = [], True
    for frame in frames:
        cell = np.asarray(frame.atoms.get_cell())
        volume = abs(np.linalg.det(cell))
        if volume == 0.0:
            return None, True
        lengths.append(volume ** (1.0 / 3.0))
        diag = np.diag(cell)
        if not (np.allclose(cell, np.diag(diag), atol=1e-8)
                and np.allclose(diag, diag[0], rtol=1e-6)):
            cubic = False
    return float(np.mean(lengths)), cubic


def yeh_hummer(D, box_length, temperature, viscosity):
    """Finite-size correction of a diffusion coefficient from a periodic box.

    Hydrodynamic self-interaction with the periodic images makes a
    diffusion coefficient computed under PBC too small by a term that
    scales as 1/L (Yeh & Hummer, *J. Phys. Chem. B* **108**, 15873,
    2004):

    ``D_inf = D_PBC + k_B T xi / (6 pi eta L)``,  ``xi = 2.837297``

    for a cubic box of edge *L*. The correction is not a refinement in a
    small box: for ``L = 10.8 Å`` water at 300 K it is about
    ``0.7e-9 m²/s``, roughly 30% of the experimental self-diffusion
    coefficient of water.

    Parameters
    ----------
    D : float or array-like
        Diffusion coefficient under PBC, **in m²/s**.
    box_length : float
        Cubic cell edge **in Ångström** (use the time-averaged
        ``V**(1/3)`` for NPT).
    temperature : float
        Temperature in K.
    viscosity : float
        Shear viscosity **in Pa·s**. This must be the viscosity of the
        *simulated* liquid, not the experimental one, or the correction
        inherits the force field's error. Water at 300 K is about
        ``0.85e-3 Pa·s``.

    Returns
    -------
    float or numpy.ndarray
        Corrected D in m²/s, same shape as *D*.

    Notes
    -----
    ``xi`` is the cubic-lattice value; a non-cubic box has a different
    coefficient, so this is approximate for one. For a *charged* defect
    in a neutralising background there are electrostatic finite-size
    effects on top of this leading hydrodynamic term.

    Examples
    --------
    >>> yeh_hummer(1.5e-9, 10.76, 300.0, 0.85e-3)      # doctest: +SKIP
    2.18e-09
    """
    if box_length <= 0:
        raise ValueError(f"box_length must be positive, got {box_length}.")
    if viscosity <= 0:
        raise ValueError(f"viscosity must be positive, got {viscosity}.")
    if temperature <= 0:
        raise ValueError(f"temperature must be positive, got {temperature}.")
    L = float(box_length) * 1e-10
    delta = _KB * float(temperature) * YEH_HUMMER_XI / (6.0 * np.pi * float(viscosity) * L)
    return np.asarray(D, dtype=float) + delta if np.ndim(D) else float(D) + delta


def defect_diffusion(track, fit_window=None, n_blocks=5, dt=None, dt_unit="ps",
                     host_reference=False, frames=None, dimensionality=3,
                     max_lag=None, verbose=True):
    """Diffusion coefficient of the defect from the slope of its MSD.

    ``D = slope / (2 d)`` with *d* the dimensionality (3 by default, so
    ``slope / 6``) -- the Einstein relation in the form used by TRAVIS
    (Brehm, Thomas, Gehrke & Kirchner, *J. Chem. Phys.* **152**, 164105,
    2020, Sec. IV.A).

    Parameters
    ----------
    track : DefectTrack
    fit_window : tuple of (float, float), optional
        ``(start, end)`` of the fit range, in frames, or in the units of
        *dt* when *dt* is given. Chosen with
        :func:`chempiler.msd.diffusive_window` when None.
    n_blocks : int
        Number of contiguous blocks the trajectory is cut into to get an
        uncertainty on D: D is fitted separately in each block over the
        same window and the mean ± standard error reported (default 5).
        Set to 0 or 1 to skip.
    dt : float, optional
        Time per frame. Without it, D is in Å²/frame and no SI value is
        reported.
    dt_unit : {"ps", "fs", "ns", "us", "ms", "s"}
        Unit *dt* is expressed in, used for the SI conversion
        (default "ps"; 1 Å²/ps = 1e-8 m²/s = 10 x 1e-9 m²/s).
    host_reference : bool
        Also compute the self-diffusion coefficient of the host atoms
        over the same window, for comparison in the same run. Requires
        *frames*.
    frames : list of Frame, optional
        Needed for *host_reference*, and used to report the
        time-averaged box length for :func:`yeh_hummer`.
    dimensionality : int
        *d* in the Einstein relation (default 3).
    max_lag : int, optional
        Maximum lag of the MSD used for the fit. Defaults to half the
        trajectory.
    verbose : bool
        Print a summary line (default True).

    Returns
    -------
    dict with keys
        ``D`` and ``D_err`` in Å²/frame (or Å²/*dt*-unit with *dt*),
        ``D_m2_s``, ``D_err_m2_s``, ``D_1e9_m2_s`` (None without *dt*),
        ``slope``, ``intercept``, ``alpha`` (log-log slope over the
        window), ``fit_window``, ``n_blocks``, ``block_D``, ``msd``
        (the full :func:`defect_msd` result), ``box_length`` and
        ``cubic`` (with *frames*), and ``host_D`` / ``host_D_m2_s``
        (with *host_reference*).

    Warns
    -----
    UserWarning
        When the log-log slope over the fit window differs from 1 by
        more than 0.1 (the window is then not Fickian), or when the
        window extends beyond a tenth of a block (the per-block D values
        are then not independent of one another).
    """
    res = defect_msd(track, max_lag=max_lag, dt=dt)
    lags, msd_vals = res["lags"], res["total"]
    scale = float(dt) if dt else 1.0

    if fit_window is None:
        mask, onset, alpha_auto, r2 = diffusive_window(lags, msd_vals)
        sel = np.flatnonzero(mask)
        window = (float(lags[sel[0]]), float(lags[sel[-1]]))
    else:
        lo, hi = (float(v) for v in fit_window)
        if hi <= lo:
            raise ValueError(f"fit_window must satisfy start < end, got {fit_window}.")
        mask = (lags >= lo) & (lags <= hi)
        if mask.sum() < 2:
            raise ValueError(
                f"fit_window {fit_window} contains {int(mask.sum())} lag(s); at "
                f"least 2 are needed. Lags run to {lags[-1]:g}."
            )
        window = (lo, hi)

    slope, intercept = _fit_slope(lags[mask], msd_vals[mask])
    alpha = _loglog_slope(lags[mask], msd_vals[mask])
    denom = 2.0 * int(dimensionality)
    D = slope / denom

    # --- uncertainty from independent blocks ------------------------------
    block_D = []
    n_blocks = int(n_blocks or 0)
    if n_blocks > 1:
        n = track.n_frames
        block_len = n // n_blocks
        win_end_frames = window[1] / scale
        if block_len < 4 or win_end_frames >= block_len:
            warnings.warn(
                f"No uncertainty on D: the fit window reaches lag "
                f"{win_end_frames:.0f} frames, which does not fit inside a "
                f"block of {block_len} frames ({n_blocks} blocks of "
                f"{track.n_frames} frames). D_err is NaN. Use fewer blocks, a "
                f"shorter fit window, or a longer trajectory.",
                UserWarning, stacklevel=2,
            )
        else:
            for b in range(n_blocks):
                sl = slice(b * block_len, (b + 1) * block_len)
                tracks = [t[sl] for t in track.tracks("total")]
                bl = max(2, int(min(block_len - 1, np.ceil(win_end_frames))))
                vals, _ = _windowed_msd(tracks, bl)
                blags = np.arange(1, bl + 1, dtype=float) * scale
                bmask = (blags >= window[0]) & (blags <= window[1])
                if bmask.sum() >= 2:
                    s, _ = _fit_slope(blags[bmask], vals[bmask])
                    if np.isfinite(s):
                        block_D.append(s / denom)
            if win_end_frames > block_len / 10.0:
                warnings.warn(
                    f"The fit window reaches lag {win_end_frames:.0f} frames, "
                    f"more than a tenth of a block ({block_len} frames). The "
                    f"per-block D values share most of their origins, so "
                    f"D_err is optimistic. Use a longer trajectory or fewer, "
                    f"larger blocks.",
                    UserWarning, stacklevel=2,
                )
    block_D = np.asarray(block_D, dtype=float)
    D_err = (float(block_D.std(ddof=1) / np.sqrt(len(block_D)))
             if len(block_D) > 1 else np.nan)

    if np.isfinite(alpha) and abs(alpha - 1.0) > 0.1:
        warnings.warn(
            f"The MSD is not Fickian over the fit window: its log-log slope is "
            f"alpha = {alpha:.2f}, not 1 (sub-diffusive below 1, super-diffusive "
            f"above). D from a linear fit is not a self-diffusion coefficient "
            f"here. Fit at longer lags, or run longer.",
            UserWarning, stacklevel=2,
        )

    out = {
        "D": D, "D_err": D_err, "slope": slope, "intercept": intercept,
        "alpha": alpha, "fit_window": window, "n_blocks": len(block_D),
        "block_D": block_D, "msd": res, "dimensionality": int(dimensionality),
    }

    if dt:
        if dt_unit not in _TIME_SECONDS:
            raise ValueError(
                f"dt_unit must be one of {sorted(_TIME_SECONDS)}, got {dt_unit!r}.")
        factor = 1e-20 / _TIME_SECONDS[dt_unit]
        out["D_m2_s"] = D * factor
        out["D_err_m2_s"] = D_err * factor
        out["D_1e9_m2_s"] = D * factor * 1e9
    else:
        out["D_m2_s"] = out["D_err_m2_s"] = out["D_1e9_m2_s"] = None

    if frames is not None:
        L, cubic = _mean_box_length(frames)
        out["box_length"], out["cubic"] = L, cubic
        if host_reference:
            tracks = _host_tracks(frames, track.identity.host)
            bl = int(min(len(frames) // 2, max(2, np.ceil(window[1] / scale))))
            vals, _ = _windowed_msd(tracks, bl)
            hlags = np.arange(1, bl + 1, dtype=float) * scale
            hmask = (hlags >= window[0]) & (hlags <= window[1])
            hs, _ = _fit_slope(hlags[hmask], vals[hmask])
            out["host_D"] = hs / denom
            out["host_D_m2_s"] = (hs / denom) * 1e-20 / _TIME_SECONDS[dt_unit] if dt else None
            out["host_msd"] = vals
    elif host_reference:
        raise ValueError("host_reference=True requires frames=.")

    if verbose:
        unit = f"Å²/{dt_unit}" if dt else "Å²/frame"
        line = (f"[Chempiler] defect D = {D:.4g} ± "
                f"{D_err if np.isfinite(D_err) else float('nan'):.2g} {unit}")
        if dt:
            line += f" = {out['D_1e9_m2_s']:.3g} x 1e-9 m²/s"
        line += f"  (alpha = {alpha:.2f}, fit {window[0]:g}-{window[1]:g})"
        print(line)
    return out


# ---------------------------------------------------------------------------
# hop statistics
# ---------------------------------------------------------------------------

@dataclass
class DefectHops:
    """Committed-transfer statistics of a defect track.

    Returned by :func:`defect_hops`. Per-transfer arrays are flat over
    all defects, with :attr:`defect` saying which slot each belongs to.

    Attributes
    ----------
    n_raw, n_committed, n_rattles, n_pass_through : int
        Totals over all defects. ``n_raw`` counts every change of the
        unfiltered identity; the rest are the outcome of the persistence
        filter.
    defect : numpy.ndarray of int
        Defect slot of each committed transfer.
    committed_frames : numpy.ndarray of int
        Frame of each committed transfer (the dwell boundary).
    from_host, to_host : numpy.ndarray of int
        Host atom index before and after each committed transfer.
    via_host : list of tuple
        Intermediate hosts of each committed transfer; empty for a direct
        hop, one or more entries for a pass-through.
    jump_lengths : numpy.ndarray of float
        ``|J|`` of each committed transfer in Å -- the structural
        displacement it contributed, so a pass-through gives the length
        of the *net* vector, not the sum of its legs.
    dwell_times : numpy.ndarray of float
        Length of each committed dwell, in frames or in the units of
        *dt*. Includes the first and last dwell, which are censored by
        the start and end of the trajectory.
    rate : float
        Committed transfers per defect per unit time (per frame without
        *dt*).
    multi_hop_groups : numpy.ndarray of int
        Group id per committed transfer: consecutive transfers of the
        same defect separated by less than *concerted_window* frames
        share an id, which exposes correlated multi-hop bursts.
    back_transfer_fraction : float
        Fraction of committed transfers i->j whose next committed
        transfer for the same defect is j->i. A high value means the
        persistence filter is still admitting rattling.

    Notes
    -----
    ``from_host``/``to_host``/``via_host`` are the generalised names of
    the ``from_o``/``to_o``/``via_o`` of a hydroxide-specific analysis:
    the host need not be oxygen.
    """

    n_raw: int
    n_committed: int
    n_rattles: int
    n_pass_through: int
    defect: np.ndarray
    committed_frames: np.ndarray
    from_host: np.ndarray
    to_host: np.ndarray
    via_host: list
    jump_lengths: np.ndarray
    dwell_times: np.ndarray
    rate: float
    multi_hop_groups: np.ndarray
    back_transfer_fraction: float
    concerted_window: int = 0

    def summary(self):
        """One-line human-readable summary."""
        return (f"{self.n_raw} raw -> {self.n_committed} committed "
                f"({self.n_rattles} rattles, {self.n_pass_through} "
                f"pass-throughs), rate {self.rate:.4g}/defect/time, "
                f"mean jump {np.mean(self.jump_lengths) if len(self.jump_lengths) else float('nan'):.2f} Å, "
                f"back-transfers {self.back_transfer_fraction * 100:.0f}%")


def defect_hops(track, concerted_window=None, dt=None):
    """Committed hopping statistics of a defect track.

    Parameters
    ----------
    track : DefectTrack
    concerted_window : int, optional
        Maximum separation in frames for two consecutive committed
        transfers of the same defect to count as one concerted burst.
        Defaults to the track's ``persistence``.
    dt : float, optional
        Time per frame. Dwell times and the rate are in these units when
        given, otherwise in frames.

    Returns
    -------
    DefectHops

    Examples
    --------
    >>> hops = defect_hops(track, dt=5e-3)
    >>> print(hops.summary())
    >>> hops.jump_lengths.mean()      # ~2.5 Å for Grotthuss in water
    """
    if concerted_window is None:
        concerted_window = track.persistence
    concerted_window = int(concerted_window)
    scale = float(dt) if dt else 1.0

    # Structural increment at each frame = the jump vector applied there.
    str_inc = np.diff(track.x_str, axis=0, prepend=track.x_str[:1])

    defect, frames_, from_h, to_h, via, jumps, groups = [], [], [], [], [], [], []
    dwells, backs, n_pairs = [], 0, 0
    gid = 0

    for d in range(track.n_defects):
        trs = track.transfers[d]
        prev_frame = None
        for i, tr in enumerate(trs):
            t = int(tr["frame"])
            defect.append(d)
            frames_.append(t)
            from_h.append(int(tr["from_host"]))
            to_h.append(int(tr["to_host"]))
            via.append(tuple(int(v) for v in tr["via"]))
            jumps.append(float(np.linalg.norm(str_inc[t, d])))
            if prev_frame is None or (t - prev_frame) >= concerted_window:
                gid += 1
            groups.append(gid)
            prev_frame = t
            if i + 1 < len(trs):
                n_pairs += 1
                if (trs[i + 1]["from_host"] == tr["to_host"]
                        and trs[i + 1]["to_host"] == tr["from_host"]):
                    backs += 1
        # committed dwell lengths, including the two censored end dwells
        bounds = [0] + [int(tr["frame"]) for tr in trs] + [track.n_frames]
        dwells.extend(np.diff(bounds) * scale)

    log = track.filter_log
    total_time = track.n_frames * scale
    rate = (log["n_committed"] / (track.n_defects * total_time)
            if total_time > 0 else float("nan"))

    return DefectHops(
        n_raw=log["n_raw"], n_committed=log["n_committed"],
        n_rattles=log["n_rattles"], n_pass_through=log["n_pass_through"],
        defect=np.array(defect, dtype=int),
        committed_frames=np.array(frames_, dtype=int),
        from_host=np.array(from_h, dtype=int),
        to_host=np.array(to_h, dtype=int),
        via_host=via,
        jump_lengths=np.array(jumps, dtype=float),
        dwell_times=np.array(dwells, dtype=float),
        rate=float(rate),
        multi_hop_groups=np.array(groups, dtype=int),
        back_transfer_fraction=(backs / n_pairs) if n_pairs else float("nan"),
        concerted_window=concerted_window,
    )


# ---------------------------------------------------------------------------
# host exchange: the same filter, applied to every tracked atom
# ---------------------------------------------------------------------------

@dataclass
class HostExchange:
    """Committed host-to-host transfers of every tracked atom.

    Returned by :func:`host_exchange`. Per-transfer arrays are flat over
    all tracked atoms, with :attr:`atom` saying which one each belongs to.

    This is the defect-free counterpart of :class:`DefectHops`: the same
    commitment filter (:func:`commit_identity`), applied to every tracked
    atom's nearest-host series rather than to one defect's identity. Use
    it when there is no defect to follow -- proton exchange in neutral
    water -- or when the total transfer count matters rather than the
    transport of one charge.

    Attributes
    ----------
    atom_index : numpy.ndarray of int
        Atom index of each tracked atom, in column order of
        :attr:`committed`.
    committed : numpy.ndarray of shape (n_frames, n_tracked), int
        Persistence-filtered host atom index carrying each tracked atom.
    n_raw, n_committed, n_rattles, n_pass_through : int
        Totals over all tracked atoms.
    atom : numpy.ndarray of int
        Tracked atom index of each committed transfer.
    committed_frames : numpy.ndarray of int
        Frame of each committed transfer (the dwell boundary).
    from_host, to_host : numpy.ndarray of int
        Host atom index before and after each committed transfer.
    via_host : list of tuple
        Intermediate hosts; empty for a direct hop.
    jump_lengths : numpy.ndarray of float
        Minimum-image donor-acceptor distance at the transfer frame, in
        Å. The tell for a real transfer: about one host-host distance
        (~2.5-2.8 Å for O-O in water). A distribution piled up near zero
        means the series is being cut by something other than chemistry.
    dwell_times : numpy.ndarray of float
        Committed dwell durations, in frames or in the units of *dt*.
        Includes the censored first and last dwell of each atom.
    rate : float
        Committed transfers per tracked atom per unit time.
    back_transfer_fraction : float
        Fraction of committed transfers i->j whose successor for the same
        atom is j->i.
    persistence : int
        Commitment threshold used, in frames.
    """

    atom_index: np.ndarray
    committed: np.ndarray
    n_raw: int
    n_committed: int
    n_rattles: int
    n_pass_through: int
    atom: np.ndarray
    committed_frames: np.ndarray
    from_host: np.ndarray
    to_host: np.ndarray
    via_host: list
    jump_lengths: np.ndarray
    dwell_times: np.ndarray
    rate: float
    back_transfer_fraction: float
    persistence: int

    @property
    def n_frames(self):
        return self.committed.shape[0]

    @property
    def n_tracked(self):
        return self.committed.shape[1]

    def summary(self):
        """One-line human-readable summary."""
        jump = (np.mean(self.jump_lengths) if len(self.jump_lengths)
                else float("nan"))
        return (f"{self.n_raw} raw -> {self.n_committed} committed "
                f"({self.n_rattles} rattles, {self.n_pass_through} "
                f"pass-throughs) over {self.n_tracked} tracked atom(s), "
                f"rate {self.rate:.4g}/atom/time, mean jump {jump:.2f} Å, "
                f"back-transfers {self.back_transfer_fraction * 100:.0f}%")

    def save(self, path, param_key=""):
        """Write to a compressed ``.npz`` file."""
        return _save_exchange(self, path, param_key)

    @staticmethod
    def load(path):
        """Read a file written by :meth:`save`. Returns (result, key)."""
        return _load_exchange(path)


def host_exchange(frames, tracked="H", host="O", persistence=None,
                  tau_commit=None, dt=None, cutoff=None, verbose=True,
                  cache_file=None):
    """Committed host-to-host transfers of every tracked atom.

    Each tracked atom is assigned to its nearest host in every frame --
    the same geometric assignment :func:`defect_identity` uses, with no
    molecular perception -- and the resulting series is passed through
    :func:`commit_identity`, the same rattle and pass-through filter that
    :func:`defect_track` applies to a defect.

    Use this when there is no defect to follow (proton exchange in
    neutral water), or when what matters is the total number of transfers
    rather than the transport of one charge. To follow a single defect's
    identity, and to split its motion into vehicular and structural
    parts, use :func:`defect_track` instead.

    Parameters
    ----------
    frames : list of Frame
    tracked : str or sequence of str
        Element symbol(s) of the mobile species (``"H"`` for protons,
        ``"Li"`` for a lithium conductor).
    host : str or sequence of str
        Element symbol(s) of the host atoms (``"O"`` for water).
    persistence : int, optional
        Minimum committed dwell length in frames. Unrelated to the
        ``persistence`` of :meth:`ChempilerTrajectory.build`, which
        de-blips perceived connectivity and has no effect here.
    tau_commit : float, optional
        The same threshold as a time; requires *dt*.
    dt : float, optional
        Time per frame. Dwell times and the rate are in these units when
        given, otherwise in frames.
    cutoff : float, optional
        Maximum host-tracked distance in Å. A tracked atom further than
        this from every host is unassigned, and unassigned is treated as
        a state of its own, so a transfer in and out of it is counted.
        None (default) always assigns to the nearest host.
    verbose : bool
        Print a one-line summary (default True).
    cache_file : str or Path, optional
        Compressed ``.npz`` cache, as elsewhere in the suite. Every call
        parameter and the number of frames are stored and checked on
        load. Worth setting -- the assignment runs on every tracked atom
        in every frame.

    Returns
    -------
    HostExchange

    Raises
    ------
    ValueError
        If neither *persistence* nor *tau_commit* is given, if
        *tau_commit* is given without *dt*, if no host or tracked atoms
        are present, or if *cache_file* was written for a different call.

    Examples
    --------
    >>> ex = host_exchange(traj.frames, persistence=40)
    >>> print(ex.summary())
    >>> ex.jump_lengths.mean()        # ~2.5 Å for a real O-O transfer

    See Also
    --------
    defect_track : follow one defect, with the vehicular/structural split.
    commit_identity : the filter both share.
    """
    persistence = _resolve_persistence(persistence, tau_commit, dt)

    if cache_file is not None:
        from .core.diskcache import cached_result, param_key
        key = param_key(tracked=_symbol_set(tracked, "tracked"),
                        host=_symbol_set(host, "host"),
                        persistence=int(persistence),
                        cutoff=None if cutoff is None else float(cutoff),
                        n_frames=len(frames))
        return cached_result(
            cache_file, key, 'host_exchange', 'host-exchange',
            lambda: host_exchange(frames, tracked=tracked, host=host,
                                  persistence=persistence, cutoff=cutoff,
                                  verbose=verbose),
            HostExchange.load,
            lambda result, path, param_key="": result.save(path, param_key),
        )

    if len(frames) == 0:
        raise ValueError("frames is empty.")

    host_syms = _symbol_set(host, "host")
    trk_syms = _symbol_set(tracked, "tracked")
    host_idx = _indices_of(frames[0], host_syms)
    trk_idx = _indices_of(frames[0], trk_syms)
    if len(host_idx) == 0:
        raise ValueError(f"No atoms of host element(s) {host_syms} present.")
    if len(trk_idx) == 0:
        raise ValueError(f"No atoms of tracked element(s) {trk_syms} present.")

    n, n_trk = len(frames), len(trk_idx)
    series = np.empty((n, n_trk), dtype=np.int64)
    for t, frame in enumerate(frames):
        _, nearest, _ = _assign_frame(frame, host_idx, trk_idx, cutoff)
        # -1 (beyond cutoff) is kept as a state of its own
        series[t] = np.where(nearest >= 0, host_idx[np.maximum(nearest, 0)], -1)

    scale = float(dt) if dt else 1.0
    committed = np.empty_like(series)
    atoms_, frames_, from_h, to_h, via, dwells = [], [], [], [], [], []
    totals = {"n_raw": 0, "n_rattles": 0, "n_pass_through": 0,
              "n_committed": 0}
    backs = n_pairs = 0

    for j in range(n_trk):
        c, transfers, log = commit_identity(series[:, j], persistence)
        committed[:, j] = c
        for k in totals:
            totals[k] += log[k]
        for i, tr in enumerate(transfers):
            atoms_.append(int(trk_idx[j]))
            frames_.append(int(tr["frame"]))
            from_h.append(int(tr["from_host"]))
            to_h.append(int(tr["to_host"]))
            via.append(tuple(int(v) for v in tr["via"]))
            if i + 1 < len(transfers):
                n_pairs += 1
                if (transfers[i + 1]["from_host"] == tr["to_host"]
                        and transfers[i + 1]["to_host"] == tr["from_host"]):
                    backs += 1
        bounds = [0] + [int(tr["frame"]) for tr in transfers] + [n]
        dwells.extend(np.diff(bounds) * scale)

    jumps = _hop_distances(frames, frames_, from_h, to_h)

    total_time = n * scale
    rate = (totals["n_committed"] / (n_trk * total_time)
            if total_time > 0 else float("nan"))

    result = HostExchange(
        atom_index=np.asarray(trk_idx, dtype=int),
        committed=committed,
        n_raw=totals["n_raw"], n_committed=totals["n_committed"],
        n_rattles=totals["n_rattles"],
        n_pass_through=totals["n_pass_through"],
        atom=np.array(atoms_, dtype=int),
        committed_frames=np.array(frames_, dtype=int),
        from_host=np.array(from_h, dtype=int),
        to_host=np.array(to_h, dtype=int),
        via_host=via,
        jump_lengths=jumps,
        dwell_times=np.array(dwells, dtype=float),
        rate=float(rate),
        back_transfer_fraction=(backs / n_pairs) if n_pairs else float("nan"),
        persistence=int(persistence),
    )
    if verbose:
        print(f"[Chempiler] host exchange: {result.summary()}")
    return result


def _hop_distances(frames, hop_frames, from_host, to_host):
    """Minimum-image donor-acceptor distance at each transfer frame."""
    if not len(hop_frames):
        return np.zeros(0, dtype=float)
    out = np.empty(len(hop_frames), dtype=float)
    for i, (t, a, b) in enumerate(zip(hop_frames, from_host, to_host)):
        if a < 0 or b < 0:            # to or from "unassigned"
            out[i] = float("nan")
            continue
        frame = frames[int(t)]
        pos = frame.atoms.get_positions()
        out[i] = _pair_distances(pos[int(a)][None], pos[int(b)][None],
                                 frame.atoms.get_cell(), frame.atoms.pbc)[0, 0]
    return out


def hop_species_distances(frames, hops, formula="HO", reference="tracked"):
    """Distance from each committed transfer to the nearest molecule of a formula.

    For every committed transfer, if *formula* is present in that frame,
    the distance from the transfer site to the nearest molecule of that
    formula is recorded. Transfers in frames where the species is absent
    are skipped and counted separately -- that gap is informative in
    itself, since the frames a reactive formula goes missing from are
    usually the transfer events (see the module docstring).

    Parameters
    ----------
    frames : list of Frame
    hops : HostExchange or DefectHops
        From :func:`host_exchange` or :func:`defect_hops`.
    formula : str
        Formula of the target species, e.g. ``"HO"``.
    reference : {"tracked", "from", "to"}
        Position used as the transfer site: the hopping atom (default,
        and only available for a :class:`HostExchange`), the donor host,
        or the acceptor host.

    Returns
    -------
    dict with keys
        ``distances`` (one per measured transfer, Å), ``mean`` (NaN when
        nothing was measured), ``n_measured`` and ``n_hops_total``.

    Raises
    ------
    ValueError
        If *reference* is not one of the three, or is ``"tracked"`` for a
        :class:`DefectHops`, which follows a defect rather than an atom.

    Examples
    --------
    >>> ex = host_exchange(traj.frames, persistence=40)
    >>> d = hop_species_distances(traj.frames, ex, formula="HO")
    >>> print(f"{d['n_measured']}/{d['n_hops_total']} measured, "
    ...       f"mean {d['mean']:.2f} Å")
    """
    if reference not in ("tracked", "from", "to"):
        raise ValueError(
            f"reference must be 'tracked', 'from' or 'to', got {reference!r}.")
    if reference == "tracked" and not hasattr(hops, "atom"):
        raise ValueError(
            "reference='tracked' needs a HostExchange; a DefectHops follows a "
            "defect, not an atom. Use 'from' or 'to'.")

    site = {"tracked": getattr(hops, "atom", None),
            "from": hops.from_host, "to": hops.to_host}[reference]

    distances = []
    for t, a in zip(hops.committed_frames, site):
        if int(a) < 0:
            continue
        frame = frames[int(t)]
        mol_ids = frame.formula_to_mols.get(formula)
        if not mol_ids:
            continue
        ref_pos = frame.atoms.get_positions()[int(a)]
        diffs = np.array([frame.coms[m] for m in mol_ids]) - ref_pos
        if frame.atoms.get_pbc().any():
            cell = np.asarray(frame.atoms.get_cell())
            diffs -= np.round(diffs @ np.linalg.inv(cell)) @ cell
        distances.append(float(np.linalg.norm(diffs, axis=1).min()))

    distances = np.array(distances, dtype=float)
    return {
        "distances": distances,
        "mean": float(distances.mean()) if len(distances) else float("nan"),
        "n_measured": len(distances),
        "n_hops_total": int(len(hops.committed_frames)),
    }


def _save_exchange(result, path, param_key=""):
    """Write a HostExchange to a compressed .npz file."""
    import json

    meta = {
        "via_host": [list(v) for v in result.via_host],
        "n_raw": result.n_raw, "n_committed": result.n_committed,
        "n_rattles": result.n_rattles,
        "n_pass_through": result.n_pass_through,
        "rate": result.rate,
        "back_transfer_fraction": result.back_transfer_fraction,
        "persistence": result.persistence,
    }
    np.savez_compressed(
        path, param_key=np.array(param_key), meta=np.array(json.dumps(meta)),
        atom_index=result.atom_index, committed=result.committed,
        atom=result.atom, committed_frames=result.committed_frames,
        from_host=result.from_host, to_host=result.to_host,
        jump_lengths=result.jump_lengths, dwell_times=result.dwell_times,
    )


def _load_exchange(path):
    """Read a file written by :func:`_save_exchange`."""
    import json

    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
        result = HostExchange(
            atom_index=z["atom_index"], committed=z["committed"],
            n_raw=meta["n_raw"], n_committed=meta["n_committed"],
            n_rattles=meta["n_rattles"],
            n_pass_through=meta["n_pass_through"],
            atom=z["atom"], committed_frames=z["committed_frames"],
            from_host=z["from_host"], to_host=z["to_host"],
            via_host=[tuple(v) for v in meta["via_host"]],
            jump_lengths=z["jump_lengths"], dwell_times=z["dwell_times"],
            rate=meta["rate"],
            back_transfer_fraction=meta["back_transfer_fraction"],
            persistence=meta["persistence"],
        )
        return result, str(z["param_key"])


def _dwell_diagnostics(transfers, n_frames, persistence):
    """Exponentiality diagnostics of the committed dwell times.

    Only the *interior* dwells are used: the first and last are censored
    by the start and end of the trajectory. Every committed dwell is at
    least *persistence* frames long by construction, so the memoryless
    comparison is made on the **excess** ``dwell - persistence``, whose
    coefficient of variation is 1 for a Poisson process. Testing the raw
    dwell instead would push CV below 1 purely by the shift.

    Returns ``(cv, ks_p, n)`` with NaN where there are too few interior
    dwells to say anything.
    """
    if len(transfers) < 2:
        return float("nan"), float("nan"), 0
    bounds = [0] + [int(tr["frame"]) for tr in transfers] + [int(n_frames)]
    interior = np.diff(bounds)[1:-1].astype(float)
    if len(interior) < 2:
        return float("nan"), float("nan"), len(interior)

    excess = interior - float(persistence)
    mean = excess.mean()
    if mean <= 0:
        return float("nan"), float("nan"), len(excess)
    cv = float(excess.std(ddof=1) / mean)

    ks_p = float("nan")
    if len(excess) >= 8:
        try:
            from scipy.stats import kstest
            ks_p = float(kstest(excess, "expon", args=(0.0, mean)).pvalue)
        except Exception:
            ks_p = float("nan")
    return cv, ks_p, len(excess)


def _back_transfer_fraction(transfers):
    """Fraction of committed transfers i->j whose successor is j->i."""
    if len(transfers) < 2:
        return float("nan")
    back = 0
    for a, b in zip(transfers[:-1], transfers[1:]):
        if b["from_host"] == a["to_host"] and b["to_host"] == a["from_host"]:
            back += 1
    return float(back / (len(transfers) - 1))


def scan_persistence(identity, values, dt=None, frames=None, diffusion=False):
    """Commitment diagnostics as a function of the persistence threshold.

    The committed rate falls steeply while the threshold is still
    removing rattling and then flattens once only productive transfers
    survive. A result quoted from a threshold on that plateau does not
    depend on the exact choice; one taken from the steep part does.

    Alongside the rate this returns three diagnostics that each have a
    target known *a priori*, so the threshold can be chosen without
    tuning anything (see :func:`select_persistence`):

    ``back_transfer``
        Fraction of committed transfers immediately reversed. While the
        filter is still admitting rattling this sits near 1; once only
        productive transfers survive it falls towards the value expected
        if successive hops were uncorrelated, roughly one over the number
        of host neighbours the defect has.
    ``dwell_cv``
        Coefficient of variation of the excess dwell time. A memoryless
        (Poisson) hopping process gives 1.
    ``dwell_ks_p``
        Kolmogorov-Smirnov p-value of the same excess dwells against an
        exponential.

    Parameters
    ----------
    identity : DefectIdentity, DefectTrack, or array-like
        An identity object, the track it was filtered into, or a raw
        identity series (1-D for one defect, or ``(n_frames, n_defects)``).
    values : iterable of int
        Persistence thresholds to try, in frames.
    dt : float, optional
        Time per frame; rates and dwell times are per unit time when
        given, else per frame.
    frames : list of Frame, optional
        Required only for *diffusion*.
    diffusion : bool
        Also fit the structural diffusion coefficient at each threshold
        (default False). Much the most expensive column -- each value
        needs its own unwrapping and MSD -- but the strongest argument,
        because D_str is an observable and must not depend on the filter.
        Requires *frames*.

    Returns
    -------
    dict with keys
        ``persistence``, ``n_committed``, ``n_rattles``,
        ``n_pass_through``, ``rate`` (per defect per unit time),
        ``back_transfer``, ``dwell_cv``, ``dwell_ks_p``, ``n_dwells``,
        and with *diffusion* also ``D_str``. Each is an array over
        *values*.

    Notes
    -----
    ``dwell_ks_p`` estimates the exponential scale from the same sample
    it tests, so the p-value is anti-conservative -- Lilliefors'
    correction is not applied. Read it as an indicator next to
    ``dwell_cv``, not as a formal test. It is NaN below 8 interior
    dwells.

    Examples
    --------
    >>> scan = scan_persistence(track, [1, 5, 10, 20, 40, 80], dt=5e-3)
    >>> for p, r, cv in zip(scan["persistence"], scan["rate"], scan["dwell_cv"]):
    ...     print(p, r, cv)
    """
    if isinstance(identity, (DefectIdentity, DefectTrack)):
        ident_obj = _as_identity(identity)
        series = ident_obj.host_index
    else:
        ident_obj = None
        series = np.asarray(identity)
        if series.ndim == 1:
            series = series[:, None]
    n_frames, n_def = series.shape
    scale = float(dt) if dt else 1.0

    if diffusion:
        if frames is None:
            raise ValueError("diffusion=True requires frames.")
        if ident_obj is None:
            raise ValueError(
                "diffusion=True requires a DefectIdentity or DefectTrack, "
                "not a bare identity series.")
        if len(frames) != n_frames:
            raise ValueError(
                f"identity covers {n_frames} frames but {len(frames)} were "
                f"passed.")

    vals = [int(v) for v in values]
    out = {k: [] for k in ("n_committed", "n_rattles", "n_pass_through",
                           "rate", "back_transfer", "dwell_cv", "dwell_ks_p",
                           "n_dwells")}
    if diffusion:
        out["D_str"] = []

    for p in vals:
        tot = {"n_committed": 0, "n_rattles": 0, "n_pass_through": 0}
        cvs, kss, bts, n_dw = [], [], [], 0
        for d in range(n_def):
            _, transfers, log = commit_identity(series[:, d], p)
            for k in tot:
                tot[k] += log[k]
            cv, ks_p, n = _dwell_diagnostics(transfers, n_frames, p)
            cvs.append(cv)
            kss.append(ks_p)
            bts.append(_back_transfer_fraction(transfers))
            n_dw += n
        for k, v in tot.items():
            out[k].append(v)
        out["rate"].append(tot["n_committed"] / (n_def * n_frames * scale))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            out["back_transfer"].append(float(np.nanmean(bts)))
            out["dwell_cv"].append(float(np.nanmean(cvs)))
            out["dwell_ks_p"].append(float(np.nanmean(kss)))
        out["n_dwells"].append(n_dw)

        if diffusion:
            track = defect_track(frames, persistence=p, identity=ident_obj,
                                 verbose=False)
            msd = defect_msd(track, dt=dt)
            lo = max(1, len(msd["lags"]) // 10)
            slope, _ = _fit_slope(msd["lags"][lo:], msd["structural"][lo:])
            out["D_str"].append(float(slope) / 6.0)

    return {"persistence": np.array(vals, dtype=int),
            **{k: np.array(v, dtype=float) for k, v in out.items()}}


def select_persistence(scan, criteria=("rate", "dwell_cv", "dwell_ks_p"),
                       slope_tol=0.5, cv_tol=0.25, ks_alpha=0.05,
                       max_spread=1.5, back_transfer_target=None,
                       verbose=True):
    """Pick a commitment threshold from a scan, and say how much it matters.

    Finds the longest run of consecutive scanned thresholds over which
    *every* requested criterion holds, and returns the smallest value in
    that run -- the least filtering that is already on the plateau.

    The number worth quoting is not the chosen threshold but
    ``rate_spread``: how much the committed rate varies across the whole
    plateau. That is the systematic uncertainty the choice carries, and
    reporting it is what makes the choice defensible.

    Criteria
    --------
    ``rate``
        Local log-log slope ``|d ln rate / d ln p|`` at or below
        *slope_tol*. On the steep rattling-removal branch this is well
        above 1.
    ``dwell_cv``
        ``|CV - 1|`` at or below *cv_tol*: the excess dwell times are
        close to memoryless.
    ``dwell_ks_p``
        KS p-value at or above *ks_alpha*: the excess dwells are not
        distinguishable from exponential. See the note in
        :func:`scan_persistence` -- this p-value is anti-conservative.
    ``back_transfer``
        With *back_transfer_target*, at or below twice it -- one-sided,
        because only an *excess* of reversals indicates residual
        rattling. Without a target, the same log-log slope test as
        ``rate``.
    ``D_str``
        The same slope test, on the structural diffusion coefficient.
        Only available when the scan was run with ``diffusion=True``.

    Parameters
    ----------
    scan : dict
        From :func:`scan_persistence`.
    criteria : sequence of str
        Which of the above to require. All must hold simultaneously.
    slope_tol, cv_tol, ks_alpha : float
        Tolerances, as described above. They are returned in the result
        so that a quoted number can state them.
    max_spread : float
        Largest factor by which the committed rate may vary across the
        chosen window (default 1.5). The per-step slope test alone does
        not bound the end-to-end variation -- a rate falling as
        ``p**-0.4`` passes it at every step and still moves several-fold
        -- so the longest window that also satisfies this is preferred.
        When no window does, the longest one is returned with a
        ``UserWarning``: the plateau is not resolved, and the result
        should say so rather than quote the threshold as converged.
    back_transfer_target : float, optional
        Expected uncorrelated back-transfer fraction, roughly one over
        the number of host neighbours -- e.g. ``1 / (acc + don).mean()``
        from :func:`defect_hbonds`.
    verbose : bool
        Print a one-line summary (default True).

    Returns
    -------
    dict with keys
        ``persistence`` (the choice), ``window`` (first and last
        threshold of the plateau), ``indices``, ``rate``,
        ``rate_spread`` (max/min over the window), ``rate_range``,
        ``passed`` (boolean array per scanned value), ``verdicts``
        (per-criterion boolean arrays), ``converged`` (whether
        ``rate_spread`` is within *max_spread*) and ``tolerances``.

    Raises
    ------
    ValueError
        If a requested criterion is not in *scan*, or if no run of
        consecutive values satisfies every criterion -- widen *values*
        or loosen the tolerances, and say which in the write-up.

    Examples
    --------
    >>> scan = scan_persistence(track, [1, 2, 5, 10, 20, 40, 80, 160], dt=5e-3)
    >>> sel = select_persistence(scan)
    >>> track = defect_track(traj.frames, persistence=sel["persistence"],
    ...                      identity=track.identity)
    """
    p = np.asarray(scan["persistence"], dtype=float)
    n = len(p)
    if n < 2:
        raise ValueError("A scan of at least two values is needed.")

    def _slope_ok(y):
        """|d ln y / d ln p| <= slope_tol, by the step reaching each point.

        The first scanned value has nothing to its left to compare
        against, so it never passes a slope test.
        """
        with np.errstate(invalid="ignore", divide="ignore"):
            ly, lp = np.log(np.asarray(y, dtype=float)), np.log(p)
            s = np.abs(np.diff(ly) / np.diff(lp))
        ok = np.zeros(n, dtype=bool)
        ok[1:] = np.isfinite(s) & (s <= slope_tol)
        return ok

    verdicts = {}
    for name in criteria:
        if name not in scan:
            raise ValueError(
                f"criterion {name!r} is not in the scan; run "
                f"scan_persistence with the column it needs (available: "
                f"{sorted(k for k in scan if k != 'persistence')}).")
        y = np.asarray(scan[name], dtype=float)
        if name == "dwell_cv":
            verdicts[name] = np.abs(y - 1.0) <= cv_tol
        elif name == "dwell_ks_p":
            verdicts[name] = y >= ks_alpha
        elif name == "back_transfer" and back_transfer_target is not None:
            # One-sided on purpose. Rattling *inflates* the reversal
            # fraction, so only an excess is evidence that the filter is
            # still admitting it. A value below the uncorrelated baseline
            # means successive hops are processive, which is a result, not
            # a failure of the threshold.
            verdicts[name] = y <= 2.0 * float(back_transfer_target)
        else:
            verdicts[name] = _slope_ok(y)
        verdicts[name] = verdicts[name] & np.isfinite(y)

    passed = np.ones(n, dtype=bool)
    for v in verdicts.values():
        passed &= v

    # Runs of consecutive passing values. The local slope test alone is not
    # enough: a rate falling as p^-0.4 passes it at every step and still
    # changes several-fold end to end, which is not a plateau. Prefer the
    # longest run whose rate also stays within max_spread, and only fall back
    # on the longest run overall -- with a warning -- when none qualifies.
    rate_all = np.asarray(scan["rate"], dtype=float)

    def _spread(a, b):
        r = rate_all[a:b]
        r = r[np.isfinite(r) & (r > 0)]
        return float(r.max() / r.min()) if len(r) else float("inf")

    runs, start = [], None
    for i in range(n + 1):
        if i < n and passed[i]:
            start = i if start is None else start
        elif start is not None:
            runs.append((start, i))
            start = None

    tight = [(a, b) for a, b in runs if _spread(a, b) <= max_spread]
    if tight:
        best_start, best_len = max(
            ((a, b - a) for a, b in tight), key=lambda t: t[1])
    elif runs:
        best_start, best_len = max(
            ((a, b - a) for a, b in runs), key=lambda t: t[1])
        warnings.warn(
            f"No window keeps the committed rate within a factor "
            f"{max_spread:g}: the best run varies by "
            f"{_spread(best_start, best_start + best_len):.2f}. The threshold "
            f"returned is the least-bad choice, not a converged one -- widen "
            f"`values`, or report the spread as a systematic uncertainty and "
            f"say the plateau is not resolved.",
            UserWarning, stacklevel=2,
        )
    else:
        best_start, best_len = -1, 0

    if best_len == 0:
        raise ValueError(
            "No threshold satisfies every criterion: "
            + ", ".join(f"{k} passes at {list(p[v].astype(int))}"
                        for k, v in verdicts.items())
            + ". Widen `values`, drop a criterion, or loosen the tolerances."
        )

    idx = slice(best_start, best_start + best_len)
    chosen = int(p[best_start])
    rates = np.asarray(scan["rate"], dtype=float)[idx]
    finite = rates[np.isfinite(rates)]
    spread = (float(finite.max() / finite.min())
              if len(finite) and finite.min() > 0 else float("nan"))

    result = {
        "persistence": chosen,
        "window": (int(p[best_start]), int(p[best_start + best_len - 1])),
        "indices": (best_start, best_start + best_len),
        "rate": float(np.asarray(scan["rate"], dtype=float)[best_start]),
        "rate_spread": spread,
        "rate_range": (float(finite.min()), float(finite.max()))
        if len(finite) else (float("nan"), float("nan")),
        "passed": passed,
        "verdicts": verdicts,
        "tolerances": {"slope_tol": slope_tol, "cv_tol": cv_tol,
                       "ks_alpha": ks_alpha, "max_spread": max_spread,
                       "back_transfer_target": back_transfer_target},
    }
    result["converged"] = bool(np.isfinite(spread) and spread <= max_spread)
    if verbose:
        state = "plateau" if result["converged"] else "UNRESOLVED plateau"
        print(f"[Chempiler] persistence={chosen} frame(s) "
              f"({state} {result['window'][0]}-{result['window'][1]}, "
              f"{best_len} value(s)); rate varies by a factor "
              f"{spread:.2f} across it")
    return result


# ---------------------------------------------------------------------------
# solvation structure around the defect
# ---------------------------------------------------------------------------

def defect_hbonds(frames, identity, r_HA=None, angle_min=None, mode=None,
                  verbose=True, cache_file=None):
    """H-bonds accepted and donated by the defect, per frame.

    Same choice of criteria as :func:`chempiler.hbond.hbonds_at`, through
    the same *mode* argument, but ownership of the tracked atoms comes from
    the nearest-host assignment of :func:`defect_identity`, **not** from
    molecular perception. That is the point of this function: when a
    proton is shared and perception merges the defect with its partner
    into one molecule, ``hbonds_at(frames, {"HO": "O"})`` treats the
    partner's H as intramolecular and does not count it, and contributes
    no sample at all in frames where the formula is absent. Those frames
    are exactly the transfer events, so excluding them biases the
    statistics toward non-transferring configurations. Here every frame
    contributes one sample per defect.

    Parameters
    ----------
    frames : list of Frame
    identity : DefectIdentity or DefectTrack
        From :func:`defect_identity`, over the same frames, or the track
        it was filtered into.
    r_HA : float, optional
        Maximum tracked-atom...acceptor distance in Å, overriding *mode*.
    angle_min : float, optional
        Minimum donor-H...acceptor angle in degrees (vertex at H, 180 =
        linear), overriding *mode*.
    mode : str or HBondCriterion, optional
        H-bond definition, defaulting to
        :data:`chempiler.hbond.DEFAULT_HBOND_MODE` (``'dha'``). See the
        :mod:`chempiler.hbond` module docstring for the available modes and
        the peer-reviewed papers they come from. The cutoff-based modes are
        only well defined where ``g_AH(r)`` has a first minimum to put the
        cutoff in; a weakly bound or radical defect has none, and its count
        then tracks the cutoff rather than the structure. Use a topological
        mode (``'henchman'``, ``'hammerich'``, ``'smith'``) there, and for
        any comparison across defect species that has to rest on one
        definition.
    verbose : bool
        Print a summary line (default True).
    cache_file : str or Path, optional
        JSON cache, as elsewhere in the suite: written on a miss, read on
        a hit. *r_HA*, *angle_min* and the number of frames are stored and
        checked on load, so a cache from a different call or trajectory
        raises rather than being reused. Worth setting -- this loops over
        every frame in Python.

    Returns
    -------
    HBondCounts
        As :func:`chempiler.hbond.hbonds_at`, so ``.distribution()``,
        ``.per_frame()``, ``.acf()``, ``.save()`` and ``.load()`` all
        work unchanged. ``center`` is the defect's host atom index.

    Raises
    ------
    ValueError
        If *cache_file* exists but was written for a different call.

    Examples
    --------
    >>> counts = defect_hbonds(traj.frames, track)
    >>> counts.distribution()          # P(n_accepted, n_donated)
    >>> acc, don = counts.per_frame()  # time series, no NaN gaps
    >>> defect_hbonds(traj.frames, track, mode="henchman")  # no cutoffs
    """
    from .hbond import HBondCounts, _frame_bonds, hbond_criterion

    identity = _as_identity(identity)
    criterion = hbond_criterion(mode, r_HA=r_HA, angle_min=angle_min)

    if cache_file is not None:
        from .core.diskcache import cached_result, param_key
        key = param_key(criterion=criterion.name, **criterion.parameters,
                        n_frames=len(frames), host=list(identity.host),
                        tracked=list(identity.tracked),
                        n_defects=int(identity.n_defects))
        return cached_result(
            cache_file, key, 'defect_hbonds', 'defect-H-bond',
            lambda: defect_hbonds(frames, identity, r_HA=r_HA,
                                  angle_min=angle_min, mode=mode,
                                  verbose=verbose),
            HBondCounts.load,
            lambda result, path, param_key="": result.save(path, param_key),
        )

    if identity.n_frames != len(frames):
        raise ValueError(
            f"identity covers {identity.n_frames} frames but {len(frames)} "
            f"were passed.")

    host_idx = _indices_of(frames[0], identity.host)
    trk_idx = _indices_of(frames[0], identity.tracked)

    frame_ids, centres, n_acc, n_don, bond_sets = [], [], [], [], []

    for t, frame in enumerate(frames):
        # Ownership of the tracked atoms is the identity's, not
        # perception's: nearest-host assignment everywhere, overridden by
        # the identity itself for the atoms it has already claimed. The
        # same labelling then serves as the "molecule" of each atom, so
        # nothing below reads frame.atom_to_mol.
        _, nearest, _ = _assign_frame(frame, host_idx, trk_idx, None)
        donor_of = np.full(len(frame.symbols), -1, dtype=int)
        donor_of[trk_idx] = np.where(nearest >= 0,
                                     host_idx[np.maximum(nearest, 0)], -1)
        for d in range(identity.n_defects):
            own = identity.own_of(t, d)
            if len(own):
                donor_of[own] = int(identity.host_index[t, d])

        mol_of = np.arange(len(frame.symbols))
        claimed = donor_of >= 0
        mol_of[claimed] = donor_of[claimed]

        bonds = _frame_bonds(frame, criterion, donor_of=donor_of,
                             acceptors=host_idx, mol_of=mol_of)

        frame_bonds = set()
        for d in range(identity.n_defects):
            star = int(identity.host_index[t, d])
            accepted = {b for b in bonds if b[2] == star}
            donated = {b for b in bonds if b[0] == star}
            frame_ids.append(t)
            centres.append(star)
            n_acc.append(len(accepted))
            n_don.append(len(donated))
            frame_bonds |= accepted | donated
        bond_sets.append(frozenset(frame_bonds))

    counts = HBondCounts(
        frame=np.array(frame_ids, dtype=int),
        center=np.array(centres, dtype=int),
        accepted=np.array(n_acc, dtype=int),
        donated=np.array(n_don, dtype=int),
        bonds=bond_sets,
        criterion=criterion,
    )
    if verbose:
        print(f"[Chempiler] defect H-bonds ({criterion.name}): "
              f"{len(frame_ids)} sample(s) over {len(frames)} frame(s), mean "
              f"accepted {counts.accepted.mean():.2f}, donated "
              f"{counts.donated.mean():.2f}")
    return counts


def defect_contacts(frames, identity, r_max=2.5):
    """Distance-only count of foreign tracked atoms near the defect.

    No angular criterion, so this is directly comparable with the
    integral of :func:`defect_rdf` out to *r_max* and makes a useful
    check on the angular cut in :func:`defect_hbonds`.

    Parameters
    ----------
    frames : list of Frame
    identity : DefectIdentity or DefectTrack
        From :func:`defect_identity`, or the track it was filtered into.
    r_max : float
        Cutoff in Å (default 2.5, matching ``r_HA``).

    Returns
    -------
    numpy.ndarray of shape (n_frames, n_defects), int
        Tracked atoms within *r_max* of the defect host that the defect
        does not own.
    """
    identity = _as_identity(identity)
    host_idx = _indices_of(frames[0], identity.host)
    trk_idx = _indices_of(frames[0], identity.tracked)
    out = np.zeros((len(frames), identity.n_defects), dtype=int)

    for t, frame in enumerate(frames):
        pos = frame.atoms.get_positions()
        cell = frame.atoms.get_cell()
        pbc = frame.atoms.pbc
        for d in range(identity.n_defects):
            star = int(identity.host_index[t, d])
            own = set(int(a) for a in identity.own_of(t, d))
            foreign = trk_idx[~np.isin(trk_idx, list(own))] if own else trk_idx
            if not len(foreign):
                continue
            r = _pair_distances(pos[star][None], pos[foreign], cell, pbc)[0]
            out[t, d] = int((r < r_max).sum())
    return out


def conditional_coordination(counts, hops, pre_hop_window, which="accepted"):
    """Coordination distribution before a hop, against the unconditional one.

    If the defect must shed or gain a coordination partner before the
    identity can transfer, the distribution in the frames leading up to a
    committed transfer differs from the distribution over all frames.
    Comparing the two is the standard way to show that (e.g. Tuckerman,
    Marx & Parrinello, *Nature* **417**, 925, 2002, for the
    hyper-coordinated resting state of OH-).

    Parameters
    ----------
    counts : HBondCounts
        From :func:`defect_hbonds`.
    hops : DefectHops
        From :func:`defect_hops`, over the same track.
    pre_hop_window : int
        Number of frames before each committed transfer to pool.
    which : {"accepted", "donated"}
        Which count to analyse.

    Returns
    -------
    dict with keys
        ``values`` (the coordination numbers), ``conditional`` and
        ``unconditional`` (probabilities over ``values``, each summing to
        1), ``conditional_mean``, ``unconditional_mean``, ``n_pre`` (how
        many samples the conditional distribution rests on) and
        ``window``.
    """
    if pre_hop_window < 1:
        raise ValueError(f"pre_hop_window must be at least 1, got {pre_hop_window}.")
    series = getattr(counts, which)
    pre = np.zeros(len(series), dtype=bool)
    for t in hops.committed_frames:
        pre |= (counts.frame >= int(t) - int(pre_hop_window)) & (counts.frame < int(t))

    hi = int(series.max()) if len(series) else 0
    values = np.arange(hi + 1)
    uncond = np.bincount(series, minlength=hi + 1).astype(float)
    cond = np.bincount(series[pre], minlength=hi + 1).astype(float)
    return {
        "values": values,
        "conditional": cond / cond.sum() if cond.sum() else cond,
        "unconditional": uncond / uncond.sum() if uncond.sum() else uncond,
        "conditional_mean": float(series[pre].mean()) if pre.any() else float("nan"),
        "unconditional_mean": float(series.mean()) if len(series) else float("nan"),
        "n_pre": int(pre.sum()),
        "window": int(pre_hop_window),
    }


def defect_rdf(frames, identity, target="O", r_max=6.0, dr=0.02, exclude_own=True):
    """Radial distribution function around the defect host.

    One reference point per frame per defect -- the host atom carrying
    the defect -- so unlike ``rdf(center={"HO": "O"}, ...)`` every frame
    contributes, including the shared-proton frames in which the defect's
    molecular formula does not exist. The host itself and (by default)
    the tracked atoms it owns are excluded from the targets.

    Normalisation follows :func:`chempiler.rdf.rdf`: a ratio of sums over
    frames, with each frame's own target density, so a fluctuating cell
    or a changing number of eligible targets is handled correctly.
    Distances use the fractional-rounding minimum image, which is exact
    everywhere this function is valid -- it warns past half the cell
    width, which is also where rounding would stop being exact.

    Parameters
    ----------
    frames : list of Frame
    identity : DefectIdentity or DefectTrack
        From :func:`defect_identity`, or the track it was filtered into.
    target : str, sequence of str, or None
        Element symbol(s) to count around the defect. None counts every
        atom.
    r_max : float
        Maximum distance in Å (default 6.0). Values beyond half the
        smallest cell width warn, as in :func:`chempiler.rdf.rdf`.
    dr : float
        Bin width in Å (default 0.02).
    exclude_own : bool
        Exclude the tracked atoms the defect owns (default True). With
        ``target="H"`` and ``exclude_own=False`` the covalent O-H peak of
        the defect itself appears at ~0.97 Å.

    Returns
    -------
    r : numpy.ndarray
        Bin centres in Å.
    g : numpy.ndarray
        g(r).
    n : numpy.ndarray
        Running coordination number n(r).

    Warns
    -----
    UserWarning
        When *r_max* exceeds half the smallest perpendicular cell width,
        beyond which the minimum-image convention misses pairs.
    """
    from .rdf import _min_half_width

    identity = _as_identity(identity)
    if identity.n_frames != len(frames):
        raise ValueError(
            f"identity covers {identity.n_frames} frames but {len(frames)} "
            f"were passed.")

    half = _min_half_width(frames)
    if half is not None and r_max > half:
        warnings.warn(
            f"r_max = {r_max:.3f} Å exceeds half the smallest cell width "
            f"({half:.3f} Å over all frames). Pairs beyond that are missed by "
            f"the minimum-image convention, so g(r) and n(r) are too low there.",
            UserWarning, stacklevel=2,
        )

    edges = np.arange(0.0, r_max + dr, dr)
    r = 0.5 * (edges[:-1] + edges[1:])
    shell = 4.0 * np.pi * r ** 2 * dr

    if target is None:
        tgt_all = np.arange(len(frames[0].symbols), dtype=np.int64)
    else:
        tgt_all = _indices_of(frames[0], _symbol_set(target, "target"))

    hist = np.zeros(len(r))
    norm = 0.0
    rho_sum, n_contrib = 0.0, 0

    for t, frame in enumerate(frames):
        pos = frame.atoms.get_positions()
        cell = frame.atoms.get_cell()
        pbc = frame.atoms.pbc
        volume = abs(np.linalg.det(np.asarray(cell)))
        if volume == 0.0:
            continue
        for d in range(identity.n_defects):
            star = int(identity.host_index[t, d])
            drop = {star}
            if exclude_own:
                drop |= set(int(a) for a in identity.own_of(t, d))
            tgt = tgt_all[~np.isin(tgt_all, list(drop))]
            if not len(tgt):
                continue
            rho = len(tgt) / volume
            dist = _pair_distances(pos[star][None], pos[tgt], cell, pbc)[0]
            hist += np.histogram(dist, bins=edges)[0]
            norm += rho
            rho_sum += rho
            n_contrib += 1

    g = np.zeros(len(r)) if norm == 0.0 else hist / (norm * shell)
    rho_avg = rho_sum / n_contrib if n_contrib else 0.0
    n = rho_avg * np.cumsum(g * shell)
    return r, g, n


# ---------------------------------------------------------------------------
# serialisation
# ---------------------------------------------------------------------------

def _save_identity(ident, path, param_key=""):
    """Write a DefectIdentity to a compressed .npz file."""
    import json

    meta = {
        "anomaly_log": ident.anomaly_log,
        "reference": ident.reference,
        "host": list(ident.host),
        "tracked": list(ident.tracked),
    }
    np.savez_compressed(
        path,
        param_key=np.array(param_key),
        meta=np.array(json.dumps(meta)),
        host_index=ident.host_index, own=ident.own,
        anomalous=ident.anomalous, charges=ident.charges,
    )


def _load_identity(path):
    """Read a file written by :func:`_save_identity`. Returns (identity, key)."""
    import json

    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
        ident = DefectIdentity(
            host_index=z["host_index"], own=z["own"], anomalous=z["anomalous"],
            anomaly_log=meta["anomaly_log"],
            charges=z["charges"],
            reference={k: int(v) for k, v in meta["reference"].items()},
            host=tuple(meta["host"]), tracked=tuple(meta["tracked"]),
        )
        return ident, str(z["param_key"])


def _save_track(track, path, param_key=""):
    """Write a DefectTrack to a compressed .npz file."""
    import json

    ident = track.identity
    meta = {
        "anomaly_log": ident.anomaly_log,
        "reference": ident.reference,
        "host": list(ident.host),
        "tracked": list(ident.tracked),
        "filter_log": {k: v for k, v in track.filter_log.items()},
        "transfers": [[{"frame": int(t["frame"]),
                        "from_host": int(t["from_host"]),
                        "to_host": int(t["to_host"]),
                        "via": [int(v) for v in t["via"]],
                        "hops": [int(h) for h in t["hops"]]}
                       for t in per] for per in track.transfers],
    }
    np.savez_compressed(
        path,
        param_key=np.array(param_key),
        meta=np.array(json.dumps(meta)),
        host_index=ident.host_index, own=ident.own,
        anomalous=ident.anomalous, charges=ident.charges,
        committed=track.committed, x=track.x, x_veh=track.x_veh, x_str=track.x_str,
        persistence=np.array(track.persistence),
        max_host_step=np.array(track.max_host_step),
    )


def _load_track(path):
    """Read a file written by :func:`_save_track`. Returns (track, param_key)."""
    import json

    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
        ident = DefectIdentity(
            host_index=z["host_index"], own=z["own"], anomalous=z["anomalous"],
            anomaly_log=meta["anomaly_log"],
            charges=z["charges"],
            reference={k: int(v) for k, v in meta["reference"].items()},
            host=tuple(meta["host"]), tracked=tuple(meta["tracked"]),
        )
        transfers = [[{"frame": t["frame"], "from_host": t["from_host"],
                       "to_host": t["to_host"], "via": tuple(t["via"]),
                       "hops": tuple(t["hops"])} for t in per]
                     for per in meta["transfers"]]
        track = DefectTrack(
            identity=ident, committed=z["committed"], x=z["x"],
            x_veh=z["x_veh"], x_str=z["x_str"],
            persistence=int(z["persistence"]), transfers=transfers,
            filter_log=meta["filter_log"], max_host_step=float(z["max_host_step"]),
        )
        return track, str(z["param_key"])


# ---------------------------------------------------------------------------
# proton-transfer coordinate
# ---------------------------------------------------------------------------

def transfer_coordinate(frames, tracked="H", host="O", reference=None,
                        charge=-1, cache_file=None):
    """Tuckerman's asymmetric stretch coordinate for every tracked atom.

    For each tracked atom -- a proton -- and the two host atoms nearest to
    it,

    ``delta = d(H, O_donor) - d(H, O_acceptor)``

    with the donor the nearer host, the one it is covalently bound to. So
    ``delta <= 0`` by construction: a large magnitude is a proton localised
    on its donor, and ``delta = 0`` is the proton shared equally between
    two hosts, the transition state of a transfer (Marx, Tuckerman, Hutter
    & Parrinello, *Nature* **397**, 601, 1999; Tuckerman, Marx &
    Parrinello, *Nature* **417**, 925, 2002).

    Pass *reference* for the signed coordinate those papers plot. The
    reference host then takes the donor's place whether or not it is the
    nearer one, so ``delta < 0`` while the proton is on the reference and
    ``delta > 0`` once it has crossed to the other host.

    Parameters
    ----------
    frames : list of Frame
    tracked : str or dict
        What transfers. An element symbol (``"H"``) takes every atom of
        that element; a selector dict (``{"H2O": "H"}``) takes only those
        inside molecules of that formula, resolved frame by frame, which
        is how to measure a defect against the solvent's protons rather
        than its own.
    host : str or dict
        What it transfers between, same forms (default ``"O"``, every
        oxygen). At least two must be present.
    reference : dict, ``"defect"``, or array-like of int, optional
        The host to measure from in each frame, which makes the sign of
        *delta* meaningful.

        - A selector dict (``{"HO": "O"}``) resolves per frame, so the
          reference is that molecule's host wherever perception finds it.
          Frames in which it does not exist, or in which no tracked atom
          survives the selector, give NaN.
        - ``"defect"`` uses :func:`defect_identity`, which is defined in
          every frame, shared-proton frames included, and is located only
          when the cache misses.
        - An array of ``n_frames`` host indices is used as given and
          enters the cache key as a digest.

        Without a reference the nearer host is used and *delta* is never
        positive.
    charge : int
        Passed to :func:`defect_identity` for ``reference="defect"``:
        ``-1`` for hydroxide (the default), ``+1`` for hydronium.
    cache_file : str or Path, optional
        Cache file, **ending in .npz**. One value per frame per tracked
        atom is far too much for the JSON caches the smaller analyses use,
        so this is a compressed .npz, as :func:`defect_track` writes. The
        call parameters and the number of frames are stored and checked on
        load, as everywhere else in chempiler.

    Returns
    -------
    delta : numpy.ndarray of shape (n_frames, n_tracked)
        The coordinate in Å: ``<= 0`` without *reference*, signed with it,
        NaN where a selector left nothing to measure. Columns are every
        atom of the tracked element, in atom-index order, so a column
        follows one atom through the trajectory even as the selector takes
        it in and out.
    donor, acceptor : numpy.ndarray of shape (n_frames, n_tracked), int
        Atom indices of the two hosts the coordinate is measured between,
        ``-1`` where *delta* is NaN. Without *reference* they are the two
        nearest, nearest first; with it, *donor* is the reference.

    Raises
    ------
    ValueError
        If fewer than two host atoms or no tracked atoms are present, or
        if a reference array has the wrong length or names a non-host.

    Notes
    -----
    A selector dict rests on molecular perception, which is exactly what
    dissolves in the frames of interest: when a proton is genuinely shared
    the distance-based formula is neither water nor hydroxide, so those
    frames come back NaN. ``reference="defect"`` has no such gap, being
    geometry alone. Which to use depends on whether the near-transition
    frames are the signal or the noise.

    Examples
    --------
    >>> delta, donor, acceptor = transfer_coordinate(traj.frames)  # doctest: +SKIP
    >>> shared = np.abs(delta).min(axis=1)   # most shared proton per frame

    >>> delta, _, _ = transfer_coordinate(            # doctest: +SKIP
    ...     traj.frames, tracked={"H2O": "H"}, reference={"HO": "O"})
    >>> acceptance = np.nanmin(np.abs(delta), axis=1)
    """
    if not len(frames):
        raise ValueError("frames is empty.")

    from .selectors import resolve

    def _element(spec, what):
        """The element a selector ultimately picks out."""
        if isinstance(spec, dict):
            element = next(iter(spec.values()))
            if element is None:
                raise ValueError(
                    f"{what} selector {spec!r} must name an element, as "
                    f"{{'H2O': 'H'}} does."
                )
            return element
        return _symbol_set(spec, what)[0]

    tracked_el = _element(tracked, "tracked")
    host_el = _element(host, "host")
    tracked_sel = isinstance(tracked, dict)
    host_sel = isinstance(host, dict)

    from_defect = isinstance(reference, str)
    if from_defect and reference != "defect":
        raise ValueError(
            f'reference must be "defect", a selector dict or an array of '
            f'host indices, got {reference!r}.'
        )
    ref_sel = reference if isinstance(reference, dict) else None
    ref = (None if reference is None or from_defect or ref_sel is not None
           else np.asarray(reference, dtype=np.int64))

    def _compute():
        # inside, so a cache hit never touches the frames: len(frames) is
        # answered without loading them, frames[0] would not be
        trk_idx = _indices_of(frames[0], (tracked_el,))
        host_idx = _indices_of(frames[0], (host_el,))
        if len(trk_idx) == 0:
            raise ValueError(f"no {tracked_el!r} atoms in the trajectory.")
        if len(host_idx) < 2:
            raise ValueError(
                f"{len(host_idx)} {host_el!r} atom(s) in the trajectory; the "
                f"coordinate is a difference between two hosts, so it needs "
                f"at least two."
            )

        n_t, n_h = len(frames), len(trk_idx)
        delta = np.full((n_t, n_h), np.nan)
        donor = np.full((n_t, n_h), -1, dtype=np.int32)
        acceptor = np.full((n_t, n_h), -1, dtype=np.int32)
        column_of = {int(a): i for i, a in enumerate(trk_idx)}

        ref_ = ref
        if from_defect:
            identity = defect_identity(frames, host=host_el, tracked=tracked_el,
                                       charge=charge, verbose=False)
            ref_ = identity.host_index[:, 0].astype(np.int64)
        if ref_ is not None and len(ref_) != n_t:
            raise ValueError(
                f"reference has {len(ref_)} entries for {n_t} frames."
            )

        for t, frame in enumerate(frames):
            # the selectors are resolved per frame: which H belongs to a
            # water changes the moment a proton moves
            rows_idx = resolve(frame, tracked) if tracked_sel else trk_idx
            hosts = resolve(frame, host) if host_sel else host_idx
            if len(rows_idx) == 0 or len(hosts) < 2:
                continue

            if ref_sel is not None:
                found = resolve(frame, ref_sel)
                if len(found) == 0:
                    continue          # no such molecule in this frame
                this_ref = int(found[0])
            elif ref_ is not None:
                this_ref = int(ref_[t])
            else:
                this_ref = None

            pos = frame.atoms.get_positions()
            d = _pair_distances(pos[rows_idx], pos[hosts],
                                frame.atoms.get_cell(), frame.atoms.pbc)
            rows = np.arange(len(rows_idx))

            if this_ref is None:
                near = np.argpartition(d, 1, axis=1)[:, :2]
                # argpartition does not order the two, so sort that pair
                swap = d[rows, near[:, 0]] > d[rows, near[:, 1]]
                near[swap] = near[swap][:, ::-1]
                first, second = near[:, 0], near[:, 1]
            else:
                where = np.flatnonzero(hosts == this_ref)
                if not len(where):
                    raise ValueError(
                        f"reference {this_ref} is not a {host_el!r} atom "
                        f"selected in frame {t}."
                    )
                first = np.full(len(rows_idx), int(where[0]))
                masked = d.copy()
                masked[:, first[0]] = np.inf      # the nearest of the others
                second = masked.argmin(axis=1)

            cols = [column_of[int(a)] for a in rows_idx]
            delta[t, cols] = d[rows, first] - d[rows, second]
            donor[t, cols] = hosts[first]
            acceptor[t, cols] = hosts[second]
        return delta, donor, acceptor

    if cache_file is None:
        return _compute()

    from .core.diskcache import cached_result, param_key

    # the reference changes every value, so it has to be in the key; a
    # digest keeps the key short for a per-frame array
    import hashlib

    def _key_of(spec):
        """Selector as a stable key fragment; a plain symbol stays itself."""
        return spec if isinstance(spec, str) else repr(spec)

    key = param_key(
        tracked=_key_of(tracked), host=_key_of(host), n_frames=len(frames),
        reference=("defect" if from_defect else
                   _key_of(ref_sel) if ref_sel is not None else
                   None if ref is None else
                   hashlib.sha1(np.ascontiguousarray(ref).tobytes()).hexdigest()[:16]),
        charge=charge if from_defect else None,
    )
    return cached_result(cache_file, key, 'transfer_coordinate',
                         'transfer-coordinate', _compute,
                         _load_delta, _save_delta)


def _save_delta(result, path, param_key=""):
    """Write a transfer_coordinate result to a compressed .npz file."""
    delta, donor, acceptor = result
    np.savez_compressed(path, param_key=np.array(param_key), delta=delta,
                        donor=donor, acceptor=acceptor)


def _load_delta(path):
    """Read back what :func:`_save_delta` wrote."""
    with np.load(path, allow_pickle=False) as z:
        return (z["delta"], z["donor"], z["acceptor"]), str(z["param_key"])
