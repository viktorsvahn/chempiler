"""Hydrogen bond detection and intermittent autocorrelation.

An H-bond is a D-H...A triplet: a donor heavy atom D carrying the
hydrogen, and an acceptor heavy atom A. There is no unique way to decide
which triplets count, and the choice is not a detail -- published
definitions disagree by roughly 15% in the number of H-bonds per
molecule in ambient water, from 3.37 to 3.95, and the disagreement grows
with temperature (Prada-Gracia, Shevchuk & Rao, *J. Chem. Phys.* **139**,
084501 (2013)). The same work found that the optimal cutoff for a
geometric definition depends on both temperature and water model, so a
literature cutoff is not transferable without being re-derived.

Chempiler therefore takes the definition as an argument, ``mode``, rather
than hard-coding one, and records it in the returned object and in every
cache key. Report which mode a number came from.

Two geometric angles appear below, and they are **not** interchangeable:

``angle_min``
    The D-H...A angle, with its vertex at the **hydrogen**. 180 degrees is
    a linear bond, so the criterion is a lower bound. An atom triplet is
    read positionally -- donor, hydrogen, acceptor -- and this angle is
    the one that notation names.
``theta``
    The angle **at the donor D** between the covalent D-H bond and the
    D...A axis, bounded above by ``theta_max`` or by ``cone``. 0 degrees
    is a linear bond. Luzar & Chandler call it theta, Wernet et al. call
    it delta. It is deliberately *not* written as a triplet: ``H-D...A``
    would put H in the donor's slot and D in the hydrogen's, and imply
    that the hydrogen bond is D...A rather than H...A.

Available modes
---------------
Cutoff-based (``kind='geometric'``):

``'buch'``
    ``r(H...A) < 2.3 A``, no angle. The cutoff is the first minimum of
    the O-H radial distribution function.
    Buch, *J. Chem. Phys.* **96**, 3814 (1992).
``'dha'`` (default)
    ``r(H...A) < 2.5 A`` and ``D-H...A > 150 deg``. The convention most
    MD analysis packages use; it is not the definition of any one paper,
    so cite one of the others when a cited criterion is needed.
``'luzar-chandler'``
    ``r(D...A) < 3.5 A`` and ``theta < 30 deg``. The distance is the
    first minimum of the O-O radial distribution function; the angle is
    taken from experiment rather than from a minimum, because the angular
    distribution has no clear bimodal signature.
    Luzar & Chandler, *Phys. Rev. Lett.* **76**, 928 (1996).
``'wernet'``
    ``r(D...A) < 3.3 A - 0.00044 * (theta / deg)^2``. One coupled
    criterion -- a cone around the donating O-H -- rather than two
    independent ones, so a short bond may be more bent than a long one.
    Wernet et al., *Science* **304**, 995 (2004).
``'skinner'``
    ``r(D...A) < 3.30 A``, ``r(H...A) < 2.41 A`` and ``D-H...A > 130
    deg``. The most restrictive of the geometric set, and the geometric
    companion to that paper's primary definition, which is the occupancy
    of the acceptor's sigma*(OH) antibonding orbital (bonded above
    0.0085). The orbital criterion needs an electronic structure and is
    not implemented.
    Kumar, Schmidt & Skinner, *J. Chem. Phys.* **126**, 204107 (2007).
``'rode'``
    ``2.5 < r(D...A) < 3.5 A``, ``1.5 < r(H...A) < 2.5 A`` and
    ``D-H...A > 100 deg``. Deliberately generous; useful as an upper
    bound in a sensitivity test.
    Xenides, Randolf & Rode, *J. Mol. Liq.* **123**, 61 (2006).

Cutoff-free (``kind='topological'``) -- no parameters at all, so nothing
to tune and nothing that drifts with temperature or water model:

``'henchman'``
    Every H is bonded to its nearest acceptor. Where one pair of
    molecules is joined by more than one such bond, only the shortest
    counts.
    Henchman & Irudayam, *J. Phys. Chem. B* **114**, 16792 (2010).
``'hammerich'``
    Every H is bonded to its nearest acceptor, provided that H is also
    among that acceptor's two nearest foreign hydrogens. **This caps the
    accepted count at 2 by construction**, which is what the original
    intends for water (2 accepted + 2 donated = 4) but makes the mode
    unable to represent a hypercoordinated defect: hydroxide, which
    accepts about 4, comes out at exactly 2 in every frame. Do not use it
    for a defect.
    Hammerich & Buch, *J. Chem. Phys.* **128**, 111101 (2008).
``'smith'``
    Every H is bonded to its nearest acceptor, provided ``theta < 60
    deg``. Topological in the distance and geometric in the angle; it
    tracks ``'luzar-chandler'`` closely over 220-400 K.
    Smith et al., *Proc. Natl. Acad. Sci. USA* **102**, 14171 (2005).

Not implemented, and why: the energetic criterion (a pair interaction
energy below about -12.9 kJ/mol) and the orbital-occupancy criterion both
need quantities a machine-learned potential does not expose -- its energy
is not a sum of pair terms, and it has no orbitals. The unsupervised
alternative of Gasparotto & Ceriotti, *J. Chem. Phys.* **141**, 174110
(2014), which clusters the proton-sharing coordinates instead of cutting
them, is a better fit for that gap; the antisymmetric coordinate it needs
is :func:`chempiler.defect.transfer_coordinate`.

Choosing between them
---------------------
Where ``g_AH(r)`` has a clean first minimum, every geometric mode agrees
and the choice does not matter; derive the cutoff from that minimum for
the system in hand rather than taking it from a paper. Where there is no
minimum -- a weakly bound or radical acceptor, where the profile rises
monotonically into the bulk -- no cutoff-based mode can give a stable
number, and the count will track whatever cutoff was chosen. Use a
topological mode there, and for any comparison across species that must
rest on a single definition.
"""
from dataclasses import dataclass

import numpy as np
from ase.data import chemical_symbols
from ase.geometry import find_mic

from .selectors import resolve


# ---------------------------------------------------------------------------
# H-bond criteria
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class HBondCriterion:
    """One named H-bond definition, with the paper it comes from.

    Attributes
    ----------
    name : str
        The ``mode`` string that selects it.
    kind : str
        ``'geometric'`` (cutoff-based) or ``'topological'`` (cutoff-free).
    reference : str
        Full citation of the peer-reviewed paper defining it.
    summary : str
        The criterion in words.
    r_HA, r_DA : float or None
        Upper bounds on the H...A and D...A distances in Angstrom.
    r_HA_min, r_DA_min : float or None
        Lower bounds on the same, where the definition sets them.
    angle_min : float or None
        Lower bound on the D-H...A angle in degrees (vertex at H, 180 =
        linear).
    theta_max : float or None
        Upper bound on theta in degrees -- the angle at the donor between
        the D-H bond and the D...A axis (0 = linear).
    cone : tuple of float or None
        ``(r0, k)`` for the coupled bound ``r_DA < r0 - k * theta**2``,
        with theta in degrees as above.
    topology : str or None
        ``None`` for a pure cutoff criterion. ``'nearest'`` bonds each H
        to its nearest acceptor; ``'unique-pair'`` additionally keeps only
        the shortest bond between any one pair of molecules;
        ``'ranked'`` additionally requires the H to be among the
        acceptor's *max_rank* nearest hydrogens.
    max_rank : int or None
        The rank bound used by ``topology='ranked'``.
    """

    name: str
    kind: str
    reference: str
    summary: str
    r_HA: float = None
    r_DA: float = None
    r_HA_min: float = None
    r_DA_min: float = None
    angle_min: float = None
    theta_max: float = None
    cone: tuple = None
    topology: str = None
    max_rank: int = None

    def mask(self, r_HA, r_DA, dha, theta):
        """Boolean array: which candidate triplets pass the cutoffs.

        All four arguments are arrays of the same shape -- the H...A and
        D...A distances in Angstrom, the D-H...A angle (vertex at H) and
        theta (at the donor, between D-H and D...A) in degrees.
        Topological rules are applied separately, by :func:`_frame_bonds`;
        this method applies only the cutoffs, so a topological criterion
        with no angle bound returns all True.
        """
        ok = np.ones(np.shape(r_HA), dtype=bool)
        if self.r_HA is not None:
            ok &= r_HA < self.r_HA
        if self.r_HA_min is not None:
            ok &= r_HA > self.r_HA_min
        if self.r_DA is not None:
            ok &= r_DA < self.r_DA
        if self.r_DA_min is not None:
            ok &= r_DA > self.r_DA_min
        if self.angle_min is not None:
            ok &= dha > self.angle_min
        if self.theta_max is not None:
            ok &= theta < self.theta_max
        if self.cone is not None:
            r0, k = self.cone
            ok &= r_DA < r0 - k * theta ** 2
        return ok

    @property
    def parameters(self):
        """The numeric cutoffs, as a dict, for a cache key or a caption."""
        keys = ("r_HA", "r_DA", "r_HA_min", "r_DA_min", "angle_min",
                "theta_max", "cone", "topology", "max_rank")
        return {k: getattr(self, k) for k in keys
                if getattr(self, k) is not None}

    def describe(self):
        """One-line description with the citation, for a figure or a log.

        A criterion that bounds theta appends its definition, since the
        symbol alone does not say where the vertex sits.
        """
        out = f"{self.name} ({self.kind}): {self.summary} [{self.reference}]"
        if self.theta_max is not None or self.cone is not None:
            out += ("; theta = angle at the donor D between the D-H bond "
                    "and the D...A axis, 0 deg = linear")
        return out


HBOND_CRITERIA = {
    "buch": HBondCriterion(
        name="buch", kind="geometric",
        reference="Buch, J. Chem. Phys. 96, 3814 (1992)",
        summary="r(H...A) < 2.3 A",
        r_HA=2.3,
    ),
    "dha": HBondCriterion(
        name="dha", kind="geometric",
        reference="common MD convention; no single original paper",
        summary="r(H...A) < 2.5 A and D-H...A > 150 deg",
        r_HA=2.5, angle_min=150.0,
    ),
    "luzar-chandler": HBondCriterion(
        name="luzar-chandler", kind="geometric",
        reference="Luzar & Chandler, Phys. Rev. Lett. 76, 928 (1996)",
        summary="r(D...A) < 3.5 A and theta < 30 deg",
        r_DA=3.5, theta_max=30.0,
    ),
    "wernet": HBondCriterion(
        name="wernet", kind="geometric",
        reference="Wernet et al., Science 304, 995 (2004)",
        summary="r(D...A) < 3.3 A - 0.00044 * (theta / deg)^2",
        cone=(3.3, 0.00044),
    ),
    "skinner": HBondCriterion(
        name="skinner", kind="geometric",
        reference="Kumar, Schmidt & Skinner, J. Chem. Phys. 126, 204107 (2007)",
        summary=("r(D...A) < 3.30 A, r(H...A) < 2.41 A and "
                 "D-H...A > 130 deg"),
        r_DA=3.30, r_HA=2.41, angle_min=130.0,
    ),
    "rode": HBondCriterion(
        name="rode", kind="geometric",
        reference="Xenides, Randolf & Rode, J. Mol. Liq. 123, 61 (2006)",
        summary=("2.5 < r(D...A) < 3.5 A, 1.5 < r(H...A) < 2.5 A and "
                 "D-H...A > 100 deg"),
        r_DA=3.5, r_DA_min=2.5, r_HA=2.5, r_HA_min=1.5, angle_min=100.0,
    ),
    "henchman": HBondCriterion(
        name="henchman", kind="topological",
        reference="Henchman & Irudayam, J. Phys. Chem. B 114, 16792 (2010)",
        summary=("each H to its nearest acceptor, one bond per molecule "
                 "pair"),
        topology="unique-pair",
    ),
    "hammerich": HBondCriterion(
        name="hammerich", kind="topological",
        reference="Hammerich & Buch, J. Chem. Phys. 128, 111101 (2008)",
        summary=("each H to its nearest acceptor, if it is among that "
                 "acceptor's two nearest foreign H (caps accepted at 2)"),
        topology="ranked", max_rank=2,
    ),
    "smith": HBondCriterion(
        name="smith", kind="topological",
        reference="Smith et al., Proc. Natl. Acad. Sci. USA 102, 14171 (2005)",
        summary="each H to its nearest acceptor, if theta < 60 deg",
        topology="nearest", theta_max=60.0,
    ),
}

#: The mode :func:`hbonds_at` and
#: :func:`chempiler.defect.defect_hbonds` use when none is given, chosen
#: for backward compatibility rather than on the merits. State the mode
#: explicitly in a write-up.
DEFAULT_HBOND_MODE = "dha"

#: What :func:`hbond_count` and :func:`hbond_acf` use when neither *mode*
#: nor *r_HA* is given: Buch's distance-only criterion at the 2.4 A cutoff
#: those two functions have always used, rather than Buch's own 2.3 A.
#: It resolves to a criterion named ``'buch*'``, the ``*`` marking the
#: altered cutoff.
LEGACY_COUNT_R_HA = 2.4


def hbond_criterion(mode=None, r_HA=None, angle_min=None):
    """Resolve *mode* to an :class:`HBondCriterion`.

    Parameters
    ----------
    mode : str or HBondCriterion, optional
        A key of :data:`HBOND_CRITERIA` (case and ``-``/``_`` insensitive)
        or a criterion object, which is returned unchanged. Defaults to
        :data:`DEFAULT_HBOND_MODE`.
    r_HA, angle_min : float, optional
        Override the resolved criterion's H...A cutoff and D-H...A angle.
        Passing either returns a copy named ``"<mode>*"``, so a result
        carrying a modified criterion is distinguishable from the
        published one. ``angle_min=None`` cannot remove an angle bound;
        use a mode that has none.

    Returns
    -------
    HBondCriterion

    Raises
    ------
    ValueError
        If *mode* is not a known criterion.

    Examples
    --------
    >>> hbond_criterion("luzar-chandler").summary
    'r(D...A) < 3.5 A and theta < 30 deg'
    >>> hbond_criterion().name
    'dha'
    """
    import dataclasses

    if isinstance(mode, HBondCriterion):
        crit = mode
    else:
        key = (mode or DEFAULT_HBOND_MODE).strip().lower().replace("_", "-")
        if key not in HBOND_CRITERIA:
            raise ValueError(
                f"unknown H-bond mode {mode!r}; choose one of "
                f"{sorted(HBOND_CRITERIA)} or pass an HBondCriterion.")
        crit = HBOND_CRITERIA[key]

    changes = {}
    if r_HA is not None and r_HA != crit.r_HA:
        changes["r_HA"] = float(r_HA)
    if angle_min is not None and angle_min != crit.angle_min:
        changes["angle_min"] = float(angle_min)
    if changes:
        changes["name"] = crit.name + "*"
        crit = dataclasses.replace(crit, **changes)
    return crit


# ---------------------------------------------------------------------------
# per-frame geometry
# ---------------------------------------------------------------------------

def _count_criterion(mode, r_HA):
    """Resolve the criterion for :func:`hbond_count` / :func:`hbond_acf`.

    Their historical criterion is distance-only at 2.4 A, so that is what
    an unparameterised call must still get. But a bare *r_HA* default would
    silently bolt a 2.4 A cutoff onto whichever *mode* was asked for --
    turning a cutoff-free topological criterion into a cutoff-based one,
    and quietly rewriting the published distance of every geometric one.
    So the legacy cutoff is applied only when nothing else was asked for.
    """
    if mode is None and r_HA is None:
        return hbond_criterion("buch", r_HA=LEGACY_COUNT_R_HA)
    return hbond_criterion("buch" if mode is None else mode, r_HA=r_HA)


def _angles_between(u, v):
    """Angle in degrees between matched vector arrays (xyz on the last axis)."""
    nu = np.linalg.norm(u, axis=-1)
    nv = np.linalg.norm(v, axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        cos = (u * v).sum(axis=-1) / (nu * nv)
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


def _donor_map(frame):
    """Heavy atom each H is covalently bonded to; -1 for a free H.

    The donor is the nearest heavy atom in the H's perceived molecule, so
    this reads molecular perception. :func:`chempiler.defect.defect_hbonds`
    passes its own nearest-host assignment instead, which stays defined
    while a proton is shared.
    """
    syms = np.asarray(frame.symbols)
    pos = frame.atoms.get_positions()
    cell, pbc = frame.atoms.get_cell(), frame.atoms.pbc
    mol = np.asarray(frame.atom_to_mol)
    is_h = syms == "H"
    out = np.full(len(syms), -1, dtype=int)
    for h in np.flatnonzero(is_h):
        m = mol[h]
        heavy = [i for i in frame.molecules[m] if not is_h[i]] if m >= 0 else []
        if heavy:
            _, r = find_mic(pos[heavy] - pos[h], cell, pbc=pbc)
            out[h] = int(heavy[int(np.argmin(r))])
    return out


def _pair_geometry(pos, cell, pbc, h_idx, donor, a_idx):
    """``(r_HA, r_DA, dha, theta)`` for every (H, acceptor) pair.

    Each is an ``(len(h_idx), len(a_idx))`` array: the H...A and D...A
    distances in Angstrom, the D-H...A angle (vertex at H) and theta, the
    angle at the donor between the D-H bond and the D...A axis, in
    degrees.

    The D...A vector is formed as ``(A - H) - (D - H)`` from two
    minimum-image vectors rather than by a third minimum-image call. That
    is exact whenever the composite is itself shorter than half the cell,
    which holds for a covalent bond plus an H-bond in any cell big enough
    to simulate a liquid in.
    """
    nh, na = len(h_idx), len(a_idx)
    v_ha, r_ha = find_mic(
        (pos[a_idx][None, :, :] - pos[h_idx][:, None, :]).reshape(-1, 3),
        cell, pbc=pbc)
    v_ha = v_ha.reshape(nh, na, 3)
    r_ha = r_ha.reshape(nh, na)

    v_hd, _ = find_mic(pos[donor] - pos[h_idx], cell, pbc=pbc)
    v_hd = v_hd.reshape(nh, 3)

    v_da = v_ha - v_hd[:, None, :]
    r_da = np.linalg.norm(v_da, axis=2)

    dha = _angles_between(v_hd[:, None, :], v_ha)
    theta = _angles_between(-v_hd[:, None, :], v_da)
    return r_ha, r_da, dha, theta


def _frame_bonds(frame, criterion, donor_of=None, intramolecular=False,
                 acceptors=None, mol_of=None):
    """Every H-bond triplet ``(D, H, A)`` in one frame under *criterion*.

    Parameters
    ----------
    frame : Frame
    criterion : HBondCriterion
    donor_of : numpy.ndarray, optional
        Per-atom donor heavy atom for each H, as :func:`_donor_map`
        returns. Pass a nearest-host assignment to bypass perception.
    intramolecular : bool
        Count bonds within one molecule too (default False).
    acceptors : array-like of int, optional
        Restrict acceptors to these atoms (default: every heavy atom).
    mol_of : numpy.ndarray, optional
        Per-atom molecule label, used to exclude intramolecular bonds and
        to group the ``'henchman'`` rule. Defaults to the frame's perceived
        molecules; pass a labelling derived from *donor_of* to keep
        perception out of it entirely.

    Returns
    -------
    frozenset of (int, int, int)
    """
    syms = np.asarray(frame.symbols)
    pos = frame.atoms.get_positions()
    cell, pbc = frame.atoms.get_cell(), frame.atoms.pbc
    is_h = syms == "H"

    donor = _donor_map(frame) if donor_of is None else np.asarray(donor_of)
    h_idx = np.flatnonzero(is_h & (donor >= 0))
    a_idx = (np.flatnonzero(~is_h) if acceptors is None
             else np.asarray(acceptors, dtype=int))
    if len(h_idx) == 0 or len(a_idx) == 0:
        return frozenset()

    d_of_h = donor[h_idx]
    r_ha, r_da, dha, theta = _pair_geometry(pos, cell, pbc, h_idx, d_of_h,
                                            a_idx)

    # An H never bonds to its own donor, and (by default) not to anything
    # in its own molecule.
    valid = a_idx[None, :] != d_of_h[:, None]
    mol = (np.asarray(frame.atom_to_mol) if mol_of is None
           else np.asarray(mol_of))
    if not intramolecular:
        same = ((mol[a_idx][None, :] == mol[h_idx][:, None])
                & (mol[h_idx][:, None] >= 0))
        valid &= ~same

    passes = valid & criterion.mask(r_ha, r_da, dha, theta)

    if criterion.topology is not None:
        # Each H keeps only its nearest *valid* acceptor, then the extra
        # condition of the specific topological rule is applied.
        r_pick = np.where(valid, r_ha, np.inf)
        nearest = r_pick.argmin(axis=1)
        has_any = np.isfinite(r_pick[np.arange(len(h_idx)), nearest])
        keep = np.zeros_like(passes)
        rows = np.flatnonzero(has_any)
        keep[rows, nearest[rows]] = True
        passes = keep & passes

        if criterion.topology == "ranked":
            # The H must also be among the acceptor's max_rank nearest
            # hydrogens, counting only pairs that could bond at all.
            order = np.argsort(np.where(valid, r_ha, np.inf), axis=0)
            rank = np.empty_like(order)
            np.put_along_axis(
                rank, order,
                np.broadcast_to(np.arange(len(h_idx))[:, None], order.shape),
                axis=0)
            passes &= rank < int(criterion.max_rank)

    out = {(int(d_of_h[i]), int(h_idx[i]), int(a_idx[j]))
           for i, j in zip(*np.nonzero(passes))}

    if criterion.topology == "unique-pair":
        # One bond per pair of molecules: keep the shortest.
        pos_of_h = {int(h): i for i, h in enumerate(h_idx)}
        pos_of_a = {int(a): j for j, a in enumerate(a_idx)}
        best = {}
        for d, h, a in out:
            key = frozenset((int(mol[d]), int(mol[a])))
            r = r_ha[pos_of_h[h], pos_of_a[a]]
            if key not in best or r < best[key][0]:
                best[key] = (r, (d, h, a))
        out = {v[1] for v in best.values()}

    return frozenset(out)


def _hbonds_frame(frame, r_HA=None, mode=None):
    """Every O-H...O triplet in one frame, as a frozenset of (D, H, A).

    Kept for callers of the pre-``mode`` private API; resolves its
    criterion exactly as :func:`hbond_count` does.
    """
    crit = _count_criterion(mode, r_HA)
    return _frame_bonds(frame, crit, acceptors=np.flatnonzero(
        np.asarray(frame.symbols) == "O"))


def hbond_count(frames, r_HA=None, mode=None, cache_file=None):
    """Return number of H-bonds per frame.

    Parameters
    ----------
    frames : list of Frame
    r_HA : float, optional
        H···acceptor-O cutoff distance in Å, overriding the H···A cutoff
        of *mode*.
    mode : str or HBondCriterion, optional
        H-bond definition; see the module docstring for the available
        modes and their references. With neither *mode* nor *r_HA* given
        this is Buch's distance-only criterion at this function's
        historical 2.4 Å cutoff (:data:`LEGACY_COUNT_R_HA`), which is
        **not** the default of :func:`hbonds_at` or
        :func:`chempiler.defect.defect_hbonds`. Pass the same *mode* to
        all three when their numbers are to be compared.
    cache_file : str or Path, optional
        Path to a JSON file. If it exists, the series is loaded from it
        instead of recomputed; otherwise it is computed and saved there.
        *r_HA* and the number of frames are stored and checked on load, so a
        cache from a different cutoff or trajectory raises rather than being
        reused.

    Returns
    -------
    numpy.ndarray of int, shape (n_frames,)

    Raises
    ------
    ValueError
        If *cache_file* exists but was computed with different parameters.
    """
    if cache_file is not None:
        from .core.diskcache import cached_arrays, param_key

        crit = _count_criterion(mode, r_HA)
        key = param_key(n_frames=len(frames), criterion=crit.name,
                        **crit.parameters)
        return cached_arrays(
            cache_file, key, 'hbond_count', 'H-bond-count', ('count',),
            lambda: hbond_count(frames, r_HA=r_HA, mode=mode),
            dtypes={'count': int},
        )

    crit = _count_criterion(mode, r_HA)
    return np.array([len(_frame_bonds(f, crit, acceptors=np.flatnonzero(
        np.asarray(f.symbols) == 'O'))) for f in frames])


def hbond_acf(frames, r_HA=None, max_lag=200, mode=None, cache_file=None):
    """Intermittent H-bond autocorrelation function C(τ).

    C(τ) = ⟨b(0) b(τ)⟩ / ⟨b(0)⟩  averaged over all reference frames t.
    C(0) = 1 by definition; C(τ) → 0 as bonds break and reform.

    Parameters
    ----------
    frames : list of Frame
    r_HA : float, optional
        H···acceptor-O cutoff distance in Å, overriding the H···A cutoff
        of *mode*.
    max_lag : int
        Maximum lag in frames.
    mode : str or HBondCriterion, optional
        H-bond definition; see the module docstring. With neither *mode*
        nor *r_HA* given this is Buch's distance-only criterion at this
        function's historical 2.4 Å cutoff. A bond is identified by its ``(D, H, A)`` triplet,
        so the choice of mode changes which bonds exist to decorrelate
        and therefore changes C(τ) itself: the cutoff-based modes show
        sub-200 fs oscillations that the topological ones do not,
        because a bond at the cutoff flickers across it.
    cache_file : str or Path, optional
        Path to a JSON file. If it exists, C(τ) is loaded from it instead of
        recomputed; otherwise it is computed and saved there. *r_HA*,
        *max_lag* and the number of frames are stored and checked on load, so
        a cache from a different call or trajectory raises rather than being
        reused.

    Returns
    -------
    lags : numpy.ndarray
    C : numpy.ndarray

    Raises
    ------
    ValueError
        If *cache_file* exists but was computed with different parameters.
    """
    if cache_file is not None:
        from .core.diskcache import cached_arrays, param_key

        crit = _count_criterion(mode, r_HA)
        key = param_key(max_lag=int(max_lag), n_frames=len(frames),
                        criterion=crit.name, **crit.parameters)
        return cached_arrays(
            cache_file, key, 'hbond_acf', 'H-bond-ACF', ('lags', 'C'),
            lambda: hbond_acf(frames, r_HA=r_HA, max_lag=max_lag,
                              mode=mode),
            dtypes={'lags': int},
        )

    crit = _count_criterion(mode, r_HA)
    return _intermittent_acf(
        [_frame_bonds(f, crit, acceptors=np.flatnonzero(
            np.asarray(f.symbols) == 'O')) for f in frames], max_lag)


def _intermittent_acf(bond_sets, max_lag):
    """C(τ) = ⟨b(0) b(τ)⟩ / ⟨b(0)⟩ from one set of bond identities per frame."""
    universe = sorted(set().union(*bond_sets))
    if not universe:
        return np.arange(1, max_lag + 1), np.zeros(max_lag)

    idx = {b: i for i, b in enumerate(universe)}
    n, m = len(bond_sets), len(universe)

    B = np.zeros((n, m), dtype=np.float32)
    for t, bs in enumerate(bond_sets):
        for b in bs:
            B[t, idx[b]] = 1.0

    n_t = B.sum(axis=1)   # bonds per frame (n,)
    C = np.zeros(max_lag)

    for lag in range(1, max_lag + 1):
        overlap = (B[: n - lag] * B[lag:]).sum(axis=1)
        denom = n_t[: n - lag]
        valid = denom > 0
        if valid.any():
            C[lag - 1] = (overlap[valid] / denom[valid]).mean()

    return np.arange(1, max_lag + 1), C


# ---------------------------------------------------------------------------
# H-bonds of a chosen species, any partner
# ---------------------------------------------------------------------------

@dataclass
class HBondCounts:
    """H-bonds accepted and donated by each centre in each frame.

    Returned by :func:`hbonds_at`. One entry per (frame, centre) sample, so
    frames with several centres (e.g. several OH) contribute several
    samples and frames without one contribute none.

    Attributes
    ----------
    frame : numpy.ndarray of int
        Frame index (position in the *frames* passed in) of each sample.
    center : numpy.ndarray of int
        Centre atom index (atom selector) or lowest atom index of the
        centre molecule (formula) of each sample.
    accepted, donated : numpy.ndarray of int
        Number of H-bonds the centre accepts / donates in that frame.
    bonds : list of frozenset
        Per frame, every H-bond involving any centre, as
        ``(donor_heavy, H, acceptor)`` atom-index triplets.
    criterion : HBondCriterion or None
        The definition these counts were made with. Carried so that a
        number can state it, and round-tripped through :meth:`save`.
        ``None`` only for an object built by hand.
    """
    frame: np.ndarray
    center: np.ndarray
    accepted: np.ndarray
    donated: np.ndarray
    bonds: list
    criterion: "HBondCriterion" = None

    def distribution(self):
        """Joint probability ``P[n_accepted, n_donated]`` over all samples.

        Returns
        -------
        numpy.ndarray of shape (max accepted + 1, max donated + 1)
            Sums to 1 (all zeros when there are no samples).
        """
        if len(self.accepted) == 0:
            return np.zeros((1, 1))
        P = np.zeros((self.accepted.max() + 1, self.donated.max() + 1))
        np.add.at(P, (self.accepted, self.donated), 1.0)
        return P / P.sum()

    def per_frame(self):
        """Mean accepted and donated per centre in each frame.

        Time series for error analysis, e.g. with
        :func:`~chempiler.core.statistics.estimate_autocorrelation_time`
        and :func:`~chempiler.core.statistics.block_average`.

        Returns
        -------
        accepted, donated : numpy.ndarray of shape (n_frames,)
            NaN in frames without a centre.
        """
        n = len(self.bonds)
        count = np.bincount(self.frame, minlength=n).astype(float)
        with np.errstate(invalid="ignore", divide="ignore"):
            acc = np.bincount(self.frame, weights=self.accepted, minlength=n) / count
            don = np.bincount(self.frame, weights=self.donated, minlength=n) / count
        acc[count == 0] = np.nan
        don[count == 0] = np.nan
        return acc, don

    def acf(self, max_lag=200):
        """Intermittent autocorrelation C(τ) of this species' H-bonds.

        As :func:`hbond_acf`, but only over bonds involving a centre, and
        with the distance + angle criterion used to build this object. A
        bond is identified by its atom triplet, so a proton hop that moves
        the centre onto other atoms ends its bonds.

        Returns
        -------
        lags : numpy.ndarray
        C : numpy.ndarray
        """
        return _intermittent_acf(self.bonds, max_lag)

    def save(self, path, param_key=""):
        """Write to a JSON file; *param_key* is stored for checking on load.

        Each frame's bond set is stored as a sorted list of
        ``[donor_heavy, H, acceptor]`` triplets, and the
        :class:`HBondCriterion` alongside them.
        """
        import json
        import dataclasses
        payload = {
            "param_key": param_key,
            "frame": self.frame.tolist(),
            "center": self.center.tolist(),
            "accepted": self.accepted.tolist(),
            "donated": self.donated.tolist(),
            "bonds": [sorted(bs) for bs in self.bonds],
            "criterion": (dataclasses.asdict(self.criterion)
                          if self.criterion is not None else None),
        }
        with open(path, "w") as f:
            json.dump(payload, f)

    @classmethod
    def load(cls, path):
        """Read a file written by :meth:`save`.

        Returns
        -------
        counts : HBondCounts
        param_key : str
        """
        import json
        with open(path) as f:
            d = json.load(f)
        crit = d.get("criterion")
        if crit is not None:
            crit = dict(crit)
            if crit.get("cone") is not None:
                crit["cone"] = tuple(crit["cone"])
            crit = HBondCriterion(**crit)
        counts = cls(
            frame=np.array(d["frame"], dtype=int),
            center=np.array(d["center"], dtype=int),
            accepted=np.array(d["accepted"], dtype=int),
            donated=np.array(d["donated"], dtype=int),
            bonds=[frozenset(map(tuple, bs)) for bs in d["bonds"]],
            criterion=crit,
        )
        return counts, d["param_key"]


def _centres(frame, center):
    """``[(id, atom indices), ...]`` for each centre in *frame*."""
    if isinstance(center, str) and center not in chemical_symbols:
        return [(int(min(frame.molecules[m])), np.asarray(frame.molecules[m]))
                for m in frame.formula_to_mols.get(center, [])]
    return [(int(a), np.array([a])) for a in resolve(frame, center)]


def _frame_hbonds_at(frame, center, r_HA=None, angle_min=None,
                     criterion=None):
    """``(centre id, accepted bonds, donated bonds)`` per centre in one frame.

    The frame's whole bond set is built once under *criterion* and then
    split per centre, so every mode -- including the topological ones,
    whose rules are global and cannot be evaluated pair by pair -- gives
    the same bonds here as in :func:`hbond_count`.
    """
    if criterion is None:
        criterion = hbond_criterion(None, r_HA=r_HA, angle_min=angle_min)
    syms = np.asarray(frame.symbols)
    is_h = syms == "H"
    mol = np.asarray(frame.atom_to_mol)
    donor = _donor_map(frame)
    bonds = _frame_bonds(frame, criterion, donor_of=donor)

    out = []
    for cid, atoms in _centres(frame, center):
        members = set(int(a) for a in atoms)
        heavy_members = {a for a in members if not is_h[a]}
        # Own H: an H of the centre itself, or one whose donor is in it.
        own_h = {int(h) for h in np.flatnonzero(is_h)
                 if h in members or int(donor[h]) in members}
        cmol = mol[atoms[0]]
        accepted, donated = set(), set()
        for d, h, a in bonds:
            if a in heavy_members and h not in own_h and mol[h] != cmol:
                accepted.add((d, h, a))
            if h in own_h and a not in members and mol[a] != cmol:
                donated.add((d, h, a))
        out.append((cid, accepted, donated))
    return out


def hbonds_at(frames, center, r_HA=None, angle_min=None, mode=None):
    """H-bonds accepted and donated by a chosen atom or molecule, per frame.

    An H-bond is a D-H...A triplet, where D is the heavy atom H is
    covalently bonded to (the nearest heavy atom in its molecule). Which
    triplets count is set by *mode*; see the module docstring for the
    available definitions and their references. The partner can be any
    atom outside the centre's molecule, of any element; free H atoms (no
    heavy atom in their molecule) never donate. Intramolecular H-bonds are
    not counted.

    Parameters
    ----------
    frames : list of Frame
    center : str or dict
        An atom selector (``{"HO": "O"}``, ``"O"``) gives the H-bonds of
        each selected atom: accepted by it (if it is a heavy atom) and
        donated by the H atoms bonded to it (or by itself, if it is an H).
        A molecular formula (``"HO"``) gives the H-bonds of each whole
        molecule: accepted by any of its heavy atoms, donated by any of
        its H atoms. Every match in a frame is a separate centre.
    r_HA : float, optional
        Maximum H...acceptor distance in Å, overriding *mode*.
    angle_min : float, optional
        Minimum D-H...A angle in degrees (vertex at H, 180 = linear),
        overriding *mode*.
    mode : str or HBondCriterion, optional
        H-bond definition, defaulting to :data:`DEFAULT_HBOND_MODE`
        (``'dha'``: H...A < 2.5 Å and D-H...A > 150°). Note that
        :func:`hbond_count` and :func:`hbond_acf` default to ``'buch'``
        instead, for backward compatibility -- pass the same *mode* to all
        of them before comparing their numbers.

    Returns
    -------
    HBondCounts
        Per-sample counts, with ``.distribution()`` for P(n_acc, n_don),
        ``.per_frame()`` for time series, and ``.acf()`` for lifetimes.
        ``.criterion`` carries the definition used.

    Examples
    --------
    >>> hbonds_at(frames, {"H2O": "O"}, mode="luzar-chandler")
    >>> hbonds_at(frames, {"H2O": "O"}, mode="henchman")   # no cutoffs
    """
    crit = hbond_criterion(mode, r_HA=r_HA, angle_min=angle_min)
    frame_idx, centre_ids, n_acc, n_don, bond_sets = [], [], [], [], []
    for t, frame in enumerate(frames):
        per_centre = _frame_hbonds_at(frame, center, criterion=crit)
        frame_bonds = set()
        for cid, acc, don in per_centre:
            frame_idx.append(t)
            centre_ids.append(cid)
            n_acc.append(len(acc))
            n_don.append(len(don))
            frame_bonds |= acc | don
        bond_sets.append(frozenset(frame_bonds))

    return HBondCounts(
        frame=np.array(frame_idx, dtype=int),
        center=np.array(centre_ids, dtype=int),
        accepted=np.array(n_acc, dtype=int),
        donated=np.array(n_don, dtype=int),
        bonds=bond_sets,
        criterion=crit,
    )
