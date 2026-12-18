"""Hemibond detection for a hydroxyl defect in water.

A hemibond -- a two-centre three-electron O∴O bond -- is not a hydrogen
bond and is not found by :mod:`chempiler.hbond`. Where an H-bond is a
D-H...A triplet, a hemibond is a direct overlap between the singly
occupied orbital of a radical oxygen and a lone pair of its neighbour, so
no hydrogen lies between the two oxygens at all. The criterion is
accordingly a set of bounds on the *relative orientation* of the two
molecules rather than on any H...A contact.

Three intermolecular parameters define the OH·H2O geometry, after
Chipman, *J. Phys. Chem. A* **115**, 1161 (2011), with the symmetry
condition added:

``R``
    The O*...O_w distance, between the radical oxygen and the water's.
``alpha``
    At O*, between the radical's own O*-H bond and the O*->O_w axis.
    0 degrees means the radical aims its hydrogen straight at the water,
    which is a donated H-bond, not a hemibond; about 90 degrees puts the
    O-O axis along the singly occupied orbital, which is the hemibond
    signature.
``beta``
    The angle between the water's **molecular mirror plane** -- the one
    through both hydrogens and the oxygen -- and the O*...O_w axis.
    0 degrees means the axis lies in that plane; 90 degrees means it lies
    along the plane's normal. Like any line-to-plane angle it is bounded
    to [0, 90] by construction, so a bound of ``(0, 90)`` imposes nothing.
``gamma``
    The angle between the water's **perpendicular mirror plane** -- the
    one through the C2 axis and the two lone pairs, at right angles to
    the molecular plane -- and the same axis. 0 degrees puts the axis in
    the plane the lone pairs occupy, which is equivalent to its making
    equal angles with the two O-H bonds. Also bounded to [0, 90].

Together with the sign of its projection on the bisector these two fix
the axis in the water's frame, since the bisector, the molecular-plane
normal and the perpendicular-plane normal are an orthonormal triple.
Where the three reference geometries fall:

==========================================  ========  =========
geometry                                    beta      gamma
==========================================  ========  =========
water donates an H-bond to O*               0 deg     ~50 deg
axis along one lone pair (ideal hemibond)   ~55 deg   0 deg
axis bifurcated between both lone pairs     0 deg     0 deg
==========================================  ========  =========

So *gamma* is what rejects a hydrogen bond, and *beta* separates
single-lone-pair donation from the bifurcated geometry.

For reference, :func:`hemibond_geometry` also returns three directional
angles at O_w that earlier versions bounded directly -- ``beta_oh`` (to
the nearer O-H bond), ``beta_bisector`` (to the HOH bisector) and
``beta_lonepair`` (``180 - beta_bisector``). They are diagnostics now,
not part of any criterion.

Choosing the bounds
-------------------
``R`` alone is a shell cut, not a hemibond cut -- in liquid water the
first shell sits near 2.8 A whatever the bonding. ``alpha`` mostly
removes the donated H-bond. **The discriminating bound is ``gamma``.**
Measure a uniformly oriented rigid water to get the baseline any real
enrichment has to beat, rather than assuming one.

Validate a choice against a system that *cannot* hemibond -- hydroxide in
water has no unpaired electron, so whatever the criterion finds there is
its false-positive rate. :data:`HEMIBOND_CRITERIA` ships one named
criterion, ``'chipman'``; pass a :class:`HemibondCriterion` of your own
for anything else, and state which one a number came from.

Not implemented, and why: the hemibond is ultimately an electronic
feature -- the population of the three-electron sigma orbital, or the
spin density shared between the two oxygens -- and a machine-learned
potential exposes neither. A geometric proxy is all that a trajectory
alone can give, and it should be reported as such.
"""
from dataclasses import dataclass

import numpy as np

DEG = 180.0 / np.pi

#: Shortest projection, as a fraction of a unit vector, whose azimuth is
#: still meaningful. Below it the projected angle is numerical noise and
#: the geometry routine returns NaN instead.
_MIN_PROJECTION = 1e-3

#: Directional angles at O_w that :func:`hemibond_geometry` reports as
#: diagnostics. They are not bounded by any criterion.
DIAGNOSTIC_ANGLES = ("beta_oh", "beta_bisector", "beta_lonepair")


# ---------------------------------------------------------------------------
# criterion
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class HemibondCriterion:
    """One named hemibond definition.

    Attributes
    ----------
    name : str
        The ``mode`` string that selects it.
    reference : str
        Citation of the geometry it follows.
    summary : str
        The criterion in words. Derived from the bounds on construction,
        never stored independently of them: a hand-written summary goes
        stale the moment an override changes a bound, and a caption that
        contradicts its own numbers is worse than none.
    R_max : float
        Upper bound on the O*...O_w distance, in Angstrom.
    alpha_range : tuple of float
        Inclusive bounds on *alpha*, in degrees.
    beta_min : float
        Both hydrogens must satisfy ``|beta_i| >= beta_min``, i.e. point
        away from O*. 90 degrees is the natural floor: ``|beta| > 90`` is
        exactly ``u . a < 0``. Note this is the same condition as
        ``|gamma| > 90``, since both azimuths share that projection.
    beta_sum_max : float
        Bound on ``|wrap(beta1 + beta2)|``. 0 means the two hydrogens
        straddle the axis symmetrically inside P1. 180 imposes nothing.
    gamma_diff_max : float
        Bound on ``|wrap(gamma1 - gamma2)|``, the same symmetry read in
        P2. 180 imposes nothing.
    """

    name: str
    reference: str
    summary: str = ""          # replaced by _summary() in __post_init__
    R_max: float = 3.0
    alpha_range: tuple = (45.0, 125.0)
    beta_min: float = 90.0
    beta_sum_max: float = 180.0
    gamma_diff_max: float = 180.0

    def __post_init__(self):
        object.__setattr__(self, "summary", self._summary())
        a, b = self.alpha_range
        if not (0.0 <= a <= b <= 180.0):
            raise ValueError(
                f"alpha_range must be an increasing pair inside [0, 180]; "
                f"got {self.alpha_range!r}.")
        for field in ("beta_min", "beta_sum_max", "gamma_diff_max"):
            v = getattr(self, field)
            if not (0.0 <= v <= 180.0):
                raise ValueError(
                    f"{field} must lie in [0, 180]; got {v!r}.")

    def _summary(self):
        """The bounds in words, built from the bounds themselves."""
        out = (f"R < {self.R_max:.1f} A, {self.alpha_range[0]:.0f} < alpha "
               f"< {self.alpha_range[1]:.0f} deg, both |beta| >= "
               f"{self.beta_min:.0f} deg")
        sym = []
        if self.beta_sum_max < 180.0:
            sym.append(f"|beta1 + beta2| <= {self.beta_sum_max:.0f} deg")
        if self.gamma_diff_max < 180.0:
            sym.append(f"|gamma1 - gamma2| <= {self.gamma_diff_max:.0f} deg")
        return out + (", " + " and ".join(sym) if sym
                      else ", no symmetry bound")

    def mask(self, R, alpha, beta1, beta2, gamma1, gamma2):
        """Boolean array: which candidate pairs pass.

        Arguments are arrays of the same shape -- the O*...O_w distance
        in Angstrom, *alpha*, and the four projected azimuths in degrees.
        A NaN fails, so a water that does not carry two hydrogens, or one
        whose frame is degenerate, is never counted.
        """
        with np.errstate(invalid="ignore"):
            ok = ((R <= self.R_max)
                  & (alpha >= self.alpha_range[0])
                  & (alpha <= self.alpha_range[1])
                  & (np.abs(beta1) >= self.beta_min)
                  & (np.abs(beta2) >= self.beta_min))
            if self.beta_sum_max < 180.0:
                ok = ok & (np.abs(wrap_degrees(beta1 + beta2))
                           <= self.beta_sum_max)
            if self.gamma_diff_max < 180.0:
                ok = ok & (np.abs(wrap_degrees(gamma1 - gamma2))
                           <= self.gamma_diff_max)
        return ok

    @property
    def parameters(self):
        """The numeric bounds, as a dict, for a cache key or a caption."""
        return {"R_max": float(self.R_max),
                "alpha_range": tuple(map(float, self.alpha_range)),
                "beta_min": float(self.beta_min),
                "beta_sum_max": float(self.beta_sum_max),
                "gamma_diff_max": float(self.gamma_diff_max)}

    def describe(self):
        """One-line description with the citation, for a figure or a log."""
        return (f"{self.name}: {self.summary} [{self.reference}]; "
                f"beta_i and gamma_i are the azimuths of O_w-H_i projected "
                f"onto the O*-H*-O_w plane and onto the perpendicular plane "
                f"through both oxygens, measured from the O-O axis")


HEMIBOND_CRITERIA = {
    "chipman": HemibondCriterion(
        name="chipman",
        reference="geometry of Chipman, J. Phys. Chem. A 115, 1161 (2011)",
        R_max=3.0, alpha_range=(45.0, 125.0), beta_min=90.0,
        beta_sum_max=180.0, gamma_diff_max=180.0,
    ),
}

#: The criterion :func:`defect_hemibonds` uses when none is given.
DEFAULT_HEMIBOND_MODE = "chipman"


def hemibond_criterion(mode=None, **overrides):
    """Resolve *mode* to a :class:`HemibondCriterion`.

    Parameters
    ----------
    mode : str or HemibondCriterion, optional
        A key of :data:`HEMIBOND_CRITERIA` (case and ``-``/``_``
        insensitive) or a criterion object, which is returned unchanged
        unless *overrides* are given. Defaults to
        :data:`DEFAULT_HEMIBOND_MODE`.
    **overrides
        Any field of :class:`HemibondCriterion` -- ``R_max``,
        ``alpha_range``, ``beta_min``, ``beta_sum_max``,
        ``gamma_diff_max``.
        Passing any returns a copy named ``"<mode>*"``, so a result
        carrying a modified criterion is distinguishable from the
        published one.

    Returns
    -------
    HemibondCriterion

    Raises
    ------
    ValueError
        If *mode* is not a known criterion, or an override names no field.

    Examples
    --------
    >>> hemibond_criterion().name
    'chipman'
    >>> hemibond_criterion(gamma_max=10.0).name
    'chipman*'
    """
    import dataclasses

    if isinstance(mode, HemibondCriterion):
        crit = mode
    else:
        key = (mode or DEFAULT_HEMIBOND_MODE).strip().lower().replace("_", "-")
        if key not in HEMIBOND_CRITERIA:
            raise ValueError(
                f"unknown hemibond mode {mode!r}; choose one of "
                f"{sorted(HEMIBOND_CRITERIA)} or pass a HemibondCriterion.")
        crit = HEMIBOND_CRITERIA[key]

    fields = {f.name for f in dataclasses.fields(HemibondCriterion)}
    unknown = set(overrides) - fields
    if unknown:
        raise ValueError(
            f"unknown criterion field(s) {sorted(unknown)}; "
            f"choose from {sorted(fields - {'name', 'reference', 'summary'})}.")

    changes = {k: v for k, v in overrides.items()
               if v is not None and v != getattr(crit, k)}
    if changes:
        changes.setdefault("name", crit.name + "*")
        crit = dataclasses.replace(crit, **changes)
    return crit


# ---------------------------------------------------------------------------
# per-frame geometry
# ---------------------------------------------------------------------------

def _mic(v, cell, pbc):
    """Minimum-image vectors by fractional rounding.

    Exact for any separation inside the cell's Wigner-Seitz region, which
    for the near-neighbour distances here is every pair that matters; it
    is used in place of :func:`ase.geometry.find_mic` because this runs
    once per frame per pair and find_mic dominates the cost.
    """
    if not np.any(pbc):
        return v
    c = np.asarray(cell)
    f = v @ np.linalg.inv(c)
    f -= np.round(f)
    return f @ c


def wrap_degrees(x):
    """Fold an angle in degrees into (-180, 180].

    The azimuths are atan2 results, so a sum or difference of two can run
    past a half turn and has to be folded back before its magnitude means
    anything: gamma1 = 170 and gamma2 = -170 differ by 20 degrees, not 340.
    """
    return (np.asarray(x) + 180.0) % 360.0 - 180.0


def _angle(u, w):
    """Angle in degrees between matched vector arrays (xyz on the last axis)."""
    nu = np.linalg.norm(u, axis=-1)
    nw = np.linalg.norm(w, axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        cos = (u * w).sum(-1) / (nu * nw)
    return np.arccos(np.clip(cos, -1.0, 1.0)) * DEG


def hemibond_geometry(pos, cell, pbc, o_star, h_star, o_idx, h_idx):
    """Every intermolecular parameter, for every (O*, water O) pair.

    Geometry only: no molecular perception, and ownership of the
    hydrogens is by nearest oxygen, so the parameters stay defined while
    a proton is shared.

    Parameters
    ----------
    pos : numpy.ndarray of shape (n_atoms, 3)
        Positions.
    cell, pbc :
        The frame's cell and periodicity.
    o_star : int
        The radical (or defect) oxygen.
    h_star : sequence of int
        The hydrogen(s) that oxygen carries; -1 padding is ignored, as
        :attr:`~chempiler.defect.DefectIdentity.own` supplies it.
    o_idx, h_idx : numpy.ndarray of int
        All oxygen and all hydrogen indices in the frame.

    Returns
    -------
    dict of numpy.ndarray
        Over the water oxygens, O* excluded, with keys ``'O_w'``,
        ``'R'``, ``'alpha'``, ``'beta_oh'``, ``'beta_bisector'``,
        ``'beta_lonepair'``, ``'gamma'`` and ``'dha'``. *beta* and
        *gamma* are the two mirror-plane angles; the three ``beta_*``
        entries are the directional diagnostics. ``'dha'`` is the
        O-H...O* angle at the hydrogen that sets ``beta_oh`` -- not a
        hemibond parameter, carried so a flagged pair can be checked
        against an ordinary H-bond criterion. Anything needing both
        hydrogens is NaN where the water does not carry exactly two.
    """
    pos = np.asarray(pos, dtype=float)
    o_idx = np.asarray(o_idx, dtype=int)
    h_idx = np.asarray(h_idx, dtype=int)

    # Every H to its nearest O, as defect_identity does.
    v = _mic(pos[h_idx][:, None, :] - pos[o_idx][None, :, :], cell, pbc)
    owner = o_idx[np.argmin(np.linalg.norm(v, axis=-1), axis=1)]

    water = o_idx[o_idx != o_star]
    R_vec = _mic(pos[water] - pos[o_star], cell, pbc)      # O* -> O_w
    R = np.linalg.norm(R_vec, axis=-1)

    # alpha, min over the defect's own H so a shared proton cannot inflate it.
    h_star = np.asarray([h for h in np.atleast_1d(h_star) if h >= 0], dtype=int)
    if h_star.size:
        oh_star = _mic(pos[h_star] - pos[o_star], cell, pbc)
        alpha = _angle(oh_star[:, None, :], R_vec[None, :, :]).min(axis=0)
    else:
        alpha = np.full(len(water), np.nan)

    n = len(water)
    beta1 = np.full(n, np.nan)
    beta2 = np.full(n, np.nan)
    gamma1 = np.full(n, np.nan)
    gamma2 = np.full(n, np.nan)
    beta_oh = np.full(n, np.nan)
    beta_bis = np.full(n, np.nan)
    dha = np.full(n, np.nan)

    for k, ow in enumerate(water):
        hs = h_idx[owner == ow]
        if hs.size == 0:
            continue
        oh = _mic(pos[hs] - pos[ow], cell, pbc)            # O_w -> its H
        to_star = -R_vec[k]                                # O_w -> O*
        ang = _angle(oh, to_star[None, :])
        j = int(np.argmin(ang))
        beta_oh[k] = ang[j]
        dha[k] = _angle(_mic(pos[ow] - pos[hs[j]], cell, pbc)[None, :],
                        _mic(pos[o_star] - pos[hs[j]], cell, pbc)[None, :])[0]
        if hs.size != 2:
            continue

        u = oh / np.linalg.norm(oh, axis=-1, keepdims=True)
        beta_bis[k] = _angle(u.sum(0)[None, :], to_star[None, :])[0]

        # Intermolecular frame: the axis a, the in-plane direction e1 that
        # carries the hydroxyl's own O-H, and the normal e2. P1 = (a, e1)
        # is the plane through O*, H* and O_w; P2 = (a, e2) is the plane
        # through both oxygens at right angles to it.
        a = to_star / np.linalg.norm(to_star)
        if not h_star.size:
            continue
        w = _mic(pos[h_star[0]] - pos[ow], cell, pbc)
        e1 = w - (w @ a) * a
        n1 = np.linalg.norm(e1)
        if n1 < _MIN_PROJECTION:      # O*, H* and O_w collinear: no plane
            continue
        e1 = e1 / n1
        e2 = np.cross(a, e1)

        # Each O-H projected onto the two planes, as an azimuth from the
        # O-O axis. Signed, so the side is kept: a bare magnitude cannot
        # tell the lone-pair face from the hydrogen face.
        x = u @ a
        y = u @ e1
        z = u @ e2
        b_i = np.where(np.hypot(x, y) < _MIN_PROJECTION, np.nan,
                       np.degrees(np.arctan2(y, x)))
        g_i = np.where(np.hypot(x, z) < _MIN_PROJECTION, np.nan,
                       np.degrees(np.arctan2(z, x)))

        # Label the two hydrogens by their in-plane angle rather than by
        # atom order, and fix the reflection freedom of P1 by sign, so the
        # same physical geometry always gives the same four numbers.
        order = np.argsort(b_i) if np.all(np.isfinite(b_i)) else np.array([0, 1])
        b_i, g_i = b_i[order], g_i[order]
        if np.isfinite(g_i).all() and (g_i.sum() < 0
                                       or (g_i.sum() == 0 and g_i[0] < 0)):
            g_i = -g_i
        beta1[k], beta2[k] = b_i[0], b_i[1]
        gamma1[k], gamma2[k] = g_i[0], g_i[1]

    return {"O_w": water, "R": R, "alpha": alpha,
            "beta1": beta1, "beta2": beta2,
            "gamma1": gamma1, "gamma2": gamma2,
            "beta_oh": beta_oh, "beta_bisector": beta_bis,
            "beta_lonepair": 180.0 - beta_bis, "dha": dha}


def hemibonds_in_frame(geom, criterion):
    """Boolean mask over the pairs in *geom* that meet *criterion*."""
    return criterion.mask(geom["R"], geom["alpha"], geom["beta1"],
                          geom["beta2"], geom["gamma1"], geom["gamma2"])


# ---------------------------------------------------------------------------
# counts over a trajectory
# ---------------------------------------------------------------------------

@dataclass
class HemibondCounts:
    """Hemibonds made by each defect in each frame.

    Returned by :func:`defect_hemibonds`. One entry per (frame, defect)
    sample, so a trajectory with several defects contributes several
    samples per frame.

    Attributes
    ----------
    frame : numpy.ndarray of int
        Frame index of each sample.
    center : numpy.ndarray of int
        The defect's host atom (O*) in that frame.
    count : numpy.ndarray of int
        Hemibonds that defect makes in that frame.
    candidates : numpy.ndarray of int
        Water oxygens within ``criterion.R_max`` of it, whatever their
        orientation. The denominator for "what fraction of the shell is
        hemibonded", and a check that a count of zero means the geometry
        failed rather than the shell being empty.
    pairs : list of frozenset
        Per frame, the ``(O*, O_w)`` index pairs that passed.
    criterion : HemibondCriterion or None
        The definition these counts were made with.
    """

    frame: np.ndarray
    center: np.ndarray
    count: np.ndarray
    candidates: np.ndarray
    pairs: list
    criterion: "HemibondCriterion" = None

    def per_frame(self):
        """Mean hemibonds per defect in each frame.

        Returns
        -------
        numpy.ndarray of shape (n_frames,)
            NaN in frames without a defect.
        """
        n = len(self.pairs)
        tally = np.bincount(self.frame, minlength=n).astype(float)
        with np.errstate(invalid="ignore", divide="ignore"):
            out = np.bincount(self.frame, weights=self.count, minlength=n) / tally
        out[tally == 0] = np.nan
        return out

    def distribution(self):
        """``P[n]`` over all samples; sums to 1."""
        if len(self.count) == 0:
            return np.zeros(1)
        P = np.bincount(self.count).astype(float)
        return P / P.sum()

    def fraction_of_shell(self):
        """Hemibonded share of the waters within ``R_max``, over all samples."""
        total = self.candidates.sum()
        return float(self.count.sum() / total) if total else 0.0

    def save(self, path, param_key=""):
        """Write to a JSON file; *param_key* is stored for checking on load."""
        import json
        import dataclasses
        crit = None
        if self.criterion is not None:
            crit = dataclasses.asdict(self.criterion)
            crit["alpha_range"] = list(crit["alpha_range"])
        payload = {
            "param_key": param_key,
            "frame": self.frame.tolist(),
            "center": self.center.tolist(),
            "count": self.count.tolist(),
            "candidates": self.candidates.tolist(),
            "pairs": [sorted(ps) for ps in self.pairs],
            "criterion": crit,
        }
        with open(path, "w") as f:
            json.dump(payload, f)

    @classmethod
    def load(cls, path):
        """Read a file written by :meth:`save`.

        Returns
        -------
        counts : HemibondCounts
        param_key : str
        """
        import json
        with open(path) as f:
            d = json.load(f)
        crit = d.get("criterion")
        if crit is not None:
            import dataclasses
            crit = dict(crit)
            fields = {f.name for f in dataclasses.fields(HemibondCriterion)}
            unknown, missing = set(crit) - fields, fields - set(crit)
            if unknown or missing:
                raise ValueError(
                    f"{path} stores a criterion this version cannot read: "
                    f"unexpected field(s) {sorted(unknown)}, missing "
                    f"{sorted(missing)}. It was written under a different "
                    f"definition of the hemibond geometry, so its numbers do "
                    f"not mean what the current one means. Delete the file "
                    f"and recompute.")
            for key in ("alpha_range",):
                crit[key] = tuple(crit[key])
            crit = HemibondCriterion(**crit)
        counts = cls(
            frame=np.array(d["frame"], dtype=int),
            center=np.array(d["center"], dtype=int),
            count=np.array(d["count"], dtype=int),
            candidates=np.array(d["candidates"], dtype=int),
            pairs=[frozenset(map(tuple, ps)) for ps in d["pairs"]],
            criterion=crit,
        )
        return counts, d["param_key"]


def defect_hemibonds(frames, identity, mode=None, verbose=True,
                     cache_file=None, **overrides):
    """Hemibonds made by the defect, per frame.

    Ownership of the hydrogens comes from the nearest-host assignment of
    :func:`~chempiler.defect.defect_identity`, as in
    :func:`~chempiler.defect.defect_hbonds`, so every frame contributes a
    sample even while a proton is being shared.

    Parameters
    ----------
    frames : list of Frame
    identity : DefectIdentity or DefectTrack
        From :func:`~chempiler.defect.defect_identity`, over the same
        frames, or the track it was filtered into.
    mode : str or HemibondCriterion, optional
        The definition, defaulting to :data:`DEFAULT_HEMIBOND_MODE`. See
        the module docstring for what the bounds mean and how to choose
        them.
    verbose : bool
        Print a summary line (default True).
    cache_file : str or Path, optional
        JSON cache, as elsewhere in the suite: written on a miss, read on
        a hit. The criterion and the number of frames are stored and
        checked on load, so a cache from a different call or trajectory
        raises rather than being reused. Worth setting -- this loops over
        every frame in Python.
    **overrides
        Passed to :func:`hemibond_criterion` to adjust *mode*, e.g.
        ``gamma_max=10.0``.

    Returns
    -------
    HemibondCounts

    Raises
    ------
    ValueError
        If *identity* does not cover *frames*, or *cache_file* exists but
        was written for a different call.

    Examples
    --------
    >>> counts = defect_hemibonds(traj.frames, identity)
    >>> counts.per_frame().mean()              # hemibonds per frame
    >>> counts.fraction_of_shell()             # share of the R_max shell
    >>> defect_hemibonds(traj.frames, identity, gamma_max=10.0)
    """
    from .defect import _as_identity

    identity = _as_identity(identity)
    criterion = hemibond_criterion(mode, **overrides)

    if cache_file is not None:
        from .core.diskcache import cached_result, param_key
        key = param_key(criterion=criterion.name, **criterion.parameters,
                        n_frames=len(frames), host=list(identity.host),
                        tracked=list(identity.tracked),
                        n_defects=int(identity.n_defects))
        return cached_result(
            cache_file, key, 'defect_hemibonds', 'hemibond',
            lambda: defect_hemibonds(frames, identity, mode=criterion,
                                     verbose=verbose),
            HemibondCounts.load,
            lambda result, path, param_key="": result.save(path, param_key),
        )

    if identity.n_frames != len(frames):
        raise ValueError(
            f"identity covers {identity.n_frames} frames but {len(frames)} "
            f"were passed.")

    syms = np.asarray(frames[0].symbols)
    o_idx = np.flatnonzero(syms == identity.host[0])
    h_idx = np.flatnonzero(syms == identity.tracked[0])

    frame_ids, centres, counts, cands, pair_sets = [], [], [], [], []
    for t, frame in enumerate(frames):
        pos = frame.atoms.get_positions()
        cell, pbc = frame.atoms.get_cell(), frame.atoms.pbc
        frame_pairs = set()
        for d in range(identity.n_defects):
            star = int(identity.host_index[t, d])
            geom = hemibond_geometry(pos, cell, pbc, star,
                                     identity.own[t, d], o_idx, h_idx)
            hit = hemibonds_in_frame(geom, criterion)
            frame_ids.append(t)
            centres.append(star)
            counts.append(int(hit.sum()))
            cands.append(int((geom["R"] <= criterion.R_max).sum()))
            frame_pairs |= {(star, int(o)) for o in geom["O_w"][hit]}
        pair_sets.append(frozenset(frame_pairs))

    out = HemibondCounts(
        frame=np.array(frame_ids, dtype=int),
        center=np.array(centres, dtype=int),
        count=np.array(counts, dtype=int),
        candidates=np.array(cands, dtype=int),
        pairs=pair_sets,
        criterion=criterion,
    )
    if verbose:
        print(f"[Chempiler] hemibonds ({criterion.name}): "
              f"{len(frame_ids)} sample(s) over {len(frames)} frame(s), mean "
              f"{out.count.mean():.3f} per defect, "
              f"{out.fraction_of_shell():.1%} of the "
              f"{criterion.R_max:.1f} A shell")
    return out


# ---------------------------------------------------------------------------
# the criterion resolved in R
# ---------------------------------------------------------------------------

@dataclass
class HemibondProfile:
    """The hemibond criterion with its ``R`` cut replaced by an ``R`` bin.

    Returned by :func:`hemibond_profile`. Every (defect, water) pair of
    every frame lands in the bin of its O*...O_w distance, and three
    counts are kept per bin:

    ``n_tot``
        every pair in the bin, whatever its orientation;
    ``n_away``
        those inside the *alpha* window with both ``|beta_i| >= beta_min``
        -- the water's hydrogens turned away from O*;
    ``n_sym``
        those also within the criterion's symmetry bounds, i.e. passing
        the full criterion bar its ``R_max``.

    ``n_away / n_tot`` and ``n_sym / n_tot`` are then the probability of
    the hemibond orientation at that separation, to be read against the
    same probabilities for random orientation (:func:`isotropic_reference`).

    Attributes
    ----------
    edges : numpy.ndarray
        Bin edges in Angstrom; pairs outside ``[edges[0], edges[-1])`` are
        not counted.
    n_tot, n_away, n_sym : numpy.ndarray of int
        Counts per bin, ``len(edges) - 1`` each.
    n_frames : int
        Frames the counts were accumulated over.
    criterion : HemibondCriterion or None
        The definition whose orientation bounds were applied.
    """

    edges: np.ndarray
    n_tot: np.ndarray
    n_away: np.ndarray
    n_sym: np.ndarray
    n_frames: int
    criterion: "HemibondCriterion" = None

    @property
    def centres(self):
        """Bin centres in Angstrom."""
        return (self.edges[:-1] + self.edges[1:]) / 2

    def fractions(self, min_pairs=0):
        """``(n_away / n_tot, n_sym / n_tot)``, NaN where ``n_tot < min_pairs``.

        A ratio over a handful of pairs is noise, not a measurement; blank
        those bins rather than plot them. Bins with no pairs are NaN
        whatever *min_pairs* is.
        """
        tot = self.n_tot.astype(float)
        with np.errstate(invalid="ignore", divide="ignore"):
            away, sym = self.n_away / tot, self.n_sym / tot
        thin = (self.n_tot < max(int(min_pairs), 1))
        away[thin] = np.nan
        sym[thin] = np.nan
        return away, sym

    def save(self, path, param_key=""):
        """Write to a JSON file; *param_key* is stored for checking on load."""
        import json
        import dataclasses
        crit = None
        if self.criterion is not None:
            crit = dataclasses.asdict(self.criterion)
            crit["alpha_range"] = list(crit["alpha_range"])
        with open(path, "w") as f:
            json.dump({"param_key": param_key,
                       "edges": self.edges.tolist(),
                       "n_tot": self.n_tot.tolist(),
                       "n_away": self.n_away.tolist(),
                       "n_sym": self.n_sym.tolist(),
                       "n_frames": int(self.n_frames),
                       "criterion": crit}, f)

    @classmethod
    def load(cls, path):
        """Read a file written by :meth:`save`; returns ``(profile, param_key)``."""
        import json
        with open(path) as f:
            d = json.load(f)
        crit = d.get("criterion")
        if crit is not None:
            crit = dict(crit)
            crit["alpha_range"] = tuple(crit["alpha_range"])
            crit = HemibondCriterion(**crit)
        out = cls(edges=np.array(d["edges"], dtype=float),
                  n_tot=np.array(d["n_tot"], dtype=int),
                  n_away=np.array(d["n_away"], dtype=int),
                  n_sym=np.array(d["n_sym"], dtype=int),
                  n_frames=int(d["n_frames"]), criterion=crit)
        return out, d["param_key"]


def _profile_masks(criterion):
    """The two orientation-only criteria a profile counts with.

    ``R_max`` is lifted to infinity in both, so the bin is the only
    distance cut; the first also drops the symmetry bounds. Built with
    :func:`dataclasses.replace` so the masks are the criterion's own,
    never a second copy of its logic.
    """
    import dataclasses
    sym = dataclasses.replace(criterion, R_max=np.inf)
    away = dataclasses.replace(sym, beta_sum_max=180.0, gamma_diff_max=180.0)
    return away, sym


def hemibond_profile(frames, identity, edges, mode=None, verbose=True,
                     cache_file=None, **overrides):
    """The hemibond criterion resolved in the O*...O_w distance.

    :func:`defect_hemibonds` collapses the whole ``R < R_max`` shell into
    one count, which can hide two opposite effects -- an enrichment at
    short range and a depletion further out average to nothing. This
    keeps ``R`` instead: the criterion's orientation bounds are applied
    to every (defect, water) pair and the pairs are histogrammed in ``R``.
    See :class:`HemibondProfile` for the three counts.

    Parameters
    ----------
    frames : list of Frame
    identity : DefectIdentity or DefectTrack
        As for :func:`defect_hemibonds`.
    edges : array-like of float
        ``R`` bin edges in Angstrom, increasing.
    mode : str or HemibondCriterion, optional
        The definition whose orientation bounds are applied; its ``R_max``
        is ignored. Defaults to :data:`DEFAULT_HEMIBOND_MODE`.
    verbose : bool
        Print a summary line (default True).
    cache_file : str or Path, optional
        JSON cache, checked on load against the criterion, the edges, the
        number of frames and the identity's species. Worth setting: this
        loops over every frame in Python.
    **overrides
        Passed to :func:`hemibond_criterion`, e.g. ``beta_sum_max=30.0``.

    Returns
    -------
    HemibondProfile

    Examples
    --------
    >>> prof = hemibond_profile(traj.frames, ident, np.arange(2.0, 5.01, 0.05),
    ...                         beta_sum_max=30.0, gamma_diff_max=30.0)
    >>> away, sym = prof.fractions(min_pairs=100)
    """
    from .defect import _as_identity

    identity = _as_identity(identity)
    criterion = hemibond_criterion(mode, **overrides)
    edges = np.asarray(edges, dtype=float)
    if edges.ndim != 1 or edges.size < 2 or np.any(np.diff(edges) <= 0):
        raise ValueError("edges must be a 1-D increasing array of at least "
                         "two values.")

    if cache_file is not None:
        from .core.diskcache import cached_result, param_key
        key = param_key(criterion=criterion.name, **criterion.parameters,
                        edges=[float(e) for e in edges],
                        n_frames=len(frames), host=list(identity.host),
                        tracked=list(identity.tracked),
                        n_defects=int(identity.n_defects))
        return cached_result(
            cache_file, key, 'hemibond_profile', 'hemibond-profile',
            lambda: hemibond_profile(frames, identity, edges, mode=criterion,
                                     verbose=verbose),
            HemibondProfile.load,
            lambda result, path, param_key="": result.save(path, param_key),
        )

    if identity.n_frames != len(frames):
        raise ValueError(
            f"identity covers {identity.n_frames} frames but {len(frames)} "
            f"were passed.")

    away_crit, sym_crit = _profile_masks(criterion)
    syms = np.asarray(frames[0].symbols)
    o_idx = np.flatnonzero(syms == identity.host[0])
    h_idx = np.flatnonzero(syms == identity.tracked[0])

    nb = len(edges) - 1
    n_tot = np.zeros(nb, dtype=int)
    n_away = np.zeros(nb, dtype=int)
    n_sym = np.zeros(nb, dtype=int)
    for t, frame in enumerate(frames):
        pos = frame.atoms.get_positions()
        cell, pbc = frame.atoms.get_cell(), frame.atoms.pbc
        for d in range(identity.n_defects):
            geom = hemibond_geometry(pos, cell, pbc,
                                     int(identity.host_index[t, d]),
                                     identity.own[t, d], o_idx, h_idx)
            R = geom["R"]
            n_tot += np.histogram(R, edges)[0]
            n_away += np.histogram(R[hemibonds_in_frame(geom, away_crit)],
                                   edges)[0]
            n_sym += np.histogram(R[hemibonds_in_frame(geom, sym_crit)],
                                  edges)[0]

    out = HemibondProfile(edges=edges, n_tot=n_tot, n_away=n_away,
                          n_sym=n_sym, n_frames=len(frames),
                          criterion=criterion)
    if verbose:
        print(f"[Chempiler] hemibond profile ({criterion.name}): "
              f"{n_tot.sum()} pair(s) over {len(frames)} frame(s) in "
              f"{nb} bin(s), {edges[0]:.2f}-{edges[-1]:.2f} A")
    return out


def isotropic_reference(mode=None, n_samples=200_000, seed=0, R=3.0,
                        r_OH=0.97, r_OH_w=0.96, hoh=104.5, **overrides):
    """What the profile's two fractions are for random orientation.

    A rigid hydroxyl and a rigid water are placed *R* apart, each turned
    to a uniformly random orientation, and the criterion's two
    orientation-only masks (see :class:`HemibondProfile`) are applied to
    the pair with :func:`hemibond_geometry` itself, so the reference uses
    exactly the code path the measurement does. The orientation bounds
    do not involve *R*, and at any first-shell separation every hydrogen
    stays nearest its own oxygen, so the result does not depend on it.

    Parameters
    ----------
    mode, **overrides
        As for :func:`hemibond_profile`.
    n_samples : int
        Random configurations; the standard error of each fraction is
        about ``sqrt(p / n_samples)``.
    seed : int
        Seed for :func:`numpy.random.default_rng`, so the line is stable.
    R, r_OH, r_OH_w, hoh : float
        The separation and the two molecules' geometry (Angstrom, degrees).

    Returns
    -------
    (float, float)
        The random-orientation values of ``n_away / n_tot`` and
        ``n_sym / n_tot``.
    """
    criterion = hemibond_criterion(mode, **overrides)
    away_crit, sym_crit = _profile_masks(criterion)
    rng = np.random.default_rng(seed)

    def unit(n):
        v = rng.normal(size=(n, 3))
        return v / np.linalg.norm(v, axis=1, keepdims=True)

    def rotations(n):
        # Uniform random rotations from unit quaternions.
        q = rng.normal(size=(n, 4))
        q /= np.linalg.norm(q, axis=1, keepdims=True)
        w, x, y, z = q.T
        return np.stack([
            np.stack([1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w)], -1),
            np.stack([2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w)], -1),
            np.stack([2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)], -1),
        ], axis=1)

    half = np.radians(hoh) / 2
    body = r_OH_w * np.array([[np.sin(half), np.cos(half), 0.0],
                              [-np.sin(half), np.cos(half), 0.0]])
    d_star = unit(n_samples)
    rot = rotations(n_samples)
    o_idx, h_idx = np.array([0, 2]), np.array([1, 3, 4])
    o_w = np.array([R, 0.0, 0.0])
    cell, pbc = np.zeros((3, 3)), np.zeros(3, dtype=bool)

    n_away = n_sym = 0
    for k in range(n_samples):
        hw = o_w + body @ rot[k].T
        pos = np.vstack([np.zeros(3), r_OH * d_star[k], o_w, hw])
        geom = hemibond_geometry(pos, cell, pbc, 0, [1], o_idx, h_idx)
        n_away += int(hemibonds_in_frame(geom, away_crit)[0])
        n_sym += int(hemibonds_in_frame(geom, sym_crit)[0])
    return n_away / n_samples, n_sym / n_samples
