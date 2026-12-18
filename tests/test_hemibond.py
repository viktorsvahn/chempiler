"""Tests for chempiler.hemibond.

Synthetic OH·H2O geometries are built at known R, alpha, beta and gamma,
so every parameter can be checked against the value it was constructed
with, and the criterion against geometries that should and should not
pass. The trajectory-level test runs the radical trajectory that ships
with the suite.
"""

import json
import numpy as np
import pytest
from pathlib import Path
from ase import Atoms

from chempiler.frame import Frame
from chempiler.hemibond import (HemibondCounts, HemibondCriterion,
                                HEMIBOND_CRITERIA, DEFAULT_HEMIBOND_MODE,
                                DIAGNOSTIC_ANGLES, hemibond_criterion,
                                wrap_degrees,
                                hemibond_geometry, hemibonds_in_frame,
                                defect_hemibonds)

TESTS_DIR = Path(__file__).parent
LARGE_CELL = (50.0, 50.0, 50.0)
O_IDX = np.array([0, 2])
H_IDX = np.array([1, 3, 4])


# ============================================================
# helpers
# ============================================================

def oh_water(R=2.80, alpha=90.0, beta_1=128.0, beta_2=128.0, phi_2=180.0,
             r_OH=0.98):
    """OH·H2O at a prescribed geometry.

    O* at the origin with its H along +x, so *alpha* places the water's
    oxygen directly. The water's two O-H bonds are set at *beta_1* and
    *beta_2* from the O_w->O* axis; *phi_2* rotates the second about that
    axis, so phi_2 = 180 puts both hydrogens in the plane of the figure
    and makes the pair symmetric whenever beta_1 == beta_2.

    Returns positions ordered O*, H*, O_w, H1, H2.
    """
    o_star = np.zeros(3)
    h_star = np.array([r_OH, 0.0, 0.0])
    o_w = R * np.array([np.cos(np.radians(alpha)),
                        np.sin(np.radians(alpha)), 0.0])
    to_star = (o_star - o_w) / R
    e1 = np.cross(to_star, [0.0, 0.0, 1.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(to_star, e1)

    h1 = o_w + r_OH * (np.cos(np.radians(beta_1)) * to_star
                       + np.sin(np.radians(beta_1)) * e1)
    d2 = (np.cos(np.radians(phi_2)) * e1 + np.sin(np.radians(phi_2)) * e2)
    h2 = o_w + r_OH * (np.cos(np.radians(beta_2)) * to_star
                       + np.sin(np.radians(beta_2)) * d2)
    return np.array([o_star, h_star, o_w, h1, h2])


def water_frame_axis(beta_deg, gamma_deg, sign=1.0, R=2.80, hoh=104.5,
                     r_OH=0.98, alpha_deg=90.0):
    """OH·H2O with the O-O axis at prescribed mirror-plane angles.

    The water sits at the origin in its own frame: bisector along +z,
    the two O-H in the x-z plane (so the molecular plane is x-z, normal
    +y), and the perpendicular mirror plane is y-z, normal +x. The axis
    is then built with ``sin(gamma)`` on x and ``sin(beta)`` on y, which
    is exactly what the two plane angles mean.

    Returns positions ordered O*, H*, O_w, H1, H2.
    """
    half = np.radians(hoh) / 2
    u1 = np.array([np.sin(half), 0.0, np.cos(half)])
    u2 = np.array([-np.sin(half), 0.0, np.cos(half)])

    dx = np.sin(np.radians(gamma_deg))
    dy = sign * np.sin(np.radians(beta_deg))
    rem = 1.0 - dx ** 2 - dy ** 2
    assert rem >= -1e-12, "beta and gamma overdetermine the axis"
    dz = -np.sqrt(max(rem, 0.0))          # -z: the lone-pair side
    d = np.array([dx, dy, dz])

    o_w = np.zeros(3)
    o_star = R * d
    # H* placed to give the requested alpha about the O*->O_w axis.
    to_w = (o_w - o_star) / R
    perp = np.cross(to_w, [0.0, 0.0, 1.0])
    perp = (perp / np.linalg.norm(perp) if np.linalg.norm(perp) > 1e-9
            else np.array([1.0, 0.0, 0.0]))
    h_star = o_star + r_OH * (np.cos(np.radians(alpha_deg)) * to_w
                              + np.sin(np.radians(alpha_deg)) * perp)
    return np.array([o_star, h_star, o_w, r_OH * u1, r_OH * u2])


def geometry_of(pos, cell=LARGE_CELL, pbc=False):
    cell = np.diag(cell)
    pbc = np.array([pbc] * 3)
    return hemibond_geometry(pos, cell, pbc, 0, [1], O_IDX, H_IDX)


# ============================================================
# geometry
# ============================================================

@pytest.mark.parametrize("R", [2.4, 2.8, 3.2])
@pytest.mark.parametrize("alpha", [45.0, 90.0, 125.0])
def test_R_and_alpha_match_construction(R, alpha):
    g = geometry_of(oh_water(R=R, alpha=alpha))
    assert g["R"][0] == pytest.approx(R, abs=1e-9)
    assert g["alpha"][0] == pytest.approx(alpha, abs=1e-6)


@pytest.mark.parametrize("b1,b2", [(128.0, 128.0), (38.0, 38.0), (70.0, 110.0)])
def test_beta_oh_is_the_smaller_angle(b1, b2):
    g = geometry_of(oh_water(beta_1=b1, beta_2=b2))
    assert g["beta_oh"][0] == pytest.approx(min(b1, b2), abs=1e-6)


def test_lonepair_is_the_supplement_of_the_bisector():
    g = geometry_of(oh_water(beta_1=128.0, beta_2=100.0, phi_2=150.0))
    assert (g["beta_lonepair"][0]
            == pytest.approx(180.0 - g["beta_bisector"][0], abs=1e-9))


def planar_pair(b1_deg, b2_deg, R=2.80, alpha_deg=90.0, r_OH=0.98):
    """OH·H2O with everything in one plane, so the azimuths are exact.

    O_w at the origin, O* at +x, both water O-H placed at given angles
    from the O_w->O* axis within the xy plane, and H* also in xy -- so
    P1 is the xy plane and every gamma is 0 or 180.
    """
    o_w = np.zeros(3)
    o_star = np.array([R, 0.0, 0.0])
    to_w = -np.array([1.0, 0.0, 0.0])
    h_star = o_star + r_OH * np.array(
        [np.cos(np.radians(alpha_deg)) * to_w[0],
         np.sin(np.radians(alpha_deg)), 0.0])
    h1 = o_w + r_OH * np.array([np.cos(np.radians(b1_deg)),
                                np.sin(np.radians(b1_deg)), 0.0])
    h2 = o_w + r_OH * np.array([np.cos(np.radians(b2_deg)),
                                np.sin(np.radians(b2_deg)), 0.0])
    return np.array([o_star, h_star, o_w, h1, h2])


@pytest.mark.parametrize("b1,b2", [(-108.0, 108.0), (-60.0, 150.0),
                                   (20.0, 160.0)])
def test_beta_azimuths_match_construction(b1, b2):
    g = geometry_of(planar_pair(b1, b2))
    got = sorted([g["beta1"][0], g["beta2"][0]])
    assert got == pytest.approx(sorted([b1, b2]), abs=1e-6)


def test_beta_is_signed_so_the_side_is_kept():
    """A reflection through the O-O axis flips the sign, not the magnitude."""
    a = geometry_of(planar_pair(-60.0, 150.0))
    b = geometry_of(planar_pair(60.0, -150.0))
    assert abs(a["beta1"][0]) == pytest.approx(abs(b["beta2"][0]), abs=1e-6)
    assert a["beta1"][0] * b["beta2"][0] < 0


def test_coplanar_water_has_gamma_of_zero_or_180():
    g = geometry_of(planar_pair(-108.0, 108.0))
    for key in ("gamma1", "gamma2"):
        assert abs(wrap_degrees(g[key][0])) == pytest.approx(180.0, abs=1e-6)


def test_hydrogens_turned_away_give_beta_past_90():
    """|beta| > 90 is exactly u . a < 0, and gamma agrees with it."""
    g = geometry_of(planar_pair(-108.0, 108.0))
    assert abs(g["beta1"][0]) > 90.0 and abs(g["beta2"][0]) > 90.0
    assert abs(g["gamma1"][0]) > 90.0 and abs(g["gamma2"][0]) > 90.0


def test_donating_hydrogen_gives_beta_inside_90():
    g = geometry_of(planar_pair(15.0, 150.0))
    assert min(abs(g["beta1"][0]), abs(g["beta2"][0])) < 90.0


def test_symmetric_straddle_sums_to_zero():
    g = geometry_of(planar_pair(-108.0, 108.0))
    assert wrap_degrees(g["beta1"][0] + g["beta2"][0]) == pytest.approx(0.0, abs=1e-6)
    assert wrap_degrees(g["gamma1"][0] - g["gamma2"][0]) == pytest.approx(0.0, abs=1e-6)


def test_collinear_hydroxyl_leaves_the_frame_undefined():
    """alpha = 180: O*, H* and O_w collinear, so P1 does not exist."""
    pos = planar_pair(-108.0, 108.0)
    pos[1] = pos[0] + np.array([0.98, 0.0, 0.0])      # H* along the axis
    g = geometry_of(pos)
    assert np.isnan(g["beta1"][0]) and np.isnan(g["gamma1"][0])


def test_labelling_is_independent_of_atom_order():
    """Swapping the two water hydrogens must not change the four angles."""
    pos = planar_pair(-60.0, 150.0)
    swapped = pos.copy()
    swapped[[3, 4]] = swapped[[4, 3]]
    a, b = geometry_of(pos), geometry_of(swapped)
    for key in ("beta1", "beta2", "gamma1", "gamma2"):
        assert a[key][0] == pytest.approx(b[key][0], abs=1e-6)


def test_wrap_degrees_folds_to_half_turn():
    assert wrap_degrees(190.0) == pytest.approx(-170.0)
    assert wrap_degrees(170.0 - -170.0) == pytest.approx(-20.0)
    assert wrap_degrees(0.0) == pytest.approx(0.0)


def test_dha_is_the_angle_at_the_donated_hydrogen():
    g = geometry_of(oh_water(R=2.8, beta_1=2.0, beta_2=120.0))
    assert g["dha"][0] > 170.0


def test_water_with_one_hydrogen_has_no_mirror_planes():
    pos = oh_water()[:4]
    cell, pbc = np.diag(LARGE_CELL), np.array([False] * 3)
    g = hemibond_geometry(pos, cell, pbc, 0, [1],
                          np.array([0, 2]), np.array([1, 3]))
    assert np.isfinite(g["beta_oh"][0])
    assert np.isnan(g["beta1"][0])
    assert np.isnan(g["gamma1"][0])


def test_minimum_image_is_applied():
    cell = np.diag((6.0, 6.0, 6.0))
    pbc = np.array([True] * 3)
    pos = oh_water(R=2.5, alpha=90.0)
    pos[2:] += np.array([0.0, 6.0, 0.0])
    g = hemibond_geometry(pos, cell, pbc, 0, [1], O_IDX, H_IDX)
    assert g["R"][0] == pytest.approx(2.5, abs=1e-9)


# ============================================================
# criterion
# ============================================================

def test_default_mode_resolves():
    crit = hemibond_criterion()
    assert crit.name == DEFAULT_HEMIBOND_MODE
    assert crit is HEMIBOND_CRITERIA[DEFAULT_HEMIBOND_MODE]


def test_override_marks_the_criterion_as_modified():
    crit = hemibond_criterion(beta_sum_max=20.0)
    assert crit.name.endswith("*")
    assert crit.beta_sum_max == 20.0
    assert hemibond_criterion().beta_sum_max == 180.0   # original untouched


def test_override_with_identical_value_is_not_a_modification():
    assert hemibond_criterion(beta_min=90.0).name == "chipman"


def test_unknown_mode_raises():
    with pytest.raises(ValueError, match="unknown hemibond mode"):
        hemibond_criterion("luzar-chandler")


def test_unknown_override_field_raises():
    with pytest.raises(ValueError, match="unknown criterion field"):
        hemibond_criterion(gamma_min=10.0)


@pytest.mark.parametrize("bad", [(125.0, 45.0), (-5.0, 40.0), (0.0, 200.0)])
def test_impossible_alpha_range_raises(bad):
    with pytest.raises(ValueError, match="alpha_range"):
        hemibond_criterion(alpha_range=bad)


@pytest.mark.parametrize("field", ["beta_min", "beta_sum_max", "gamma_diff_max"])
def test_out_of_range_bound_raises(field):
    with pytest.raises(ValueError, match=field):
        hemibond_criterion(**{field: 400.0})


def test_diagnostic_angles_are_all_present():
    g = geometry_of(oh_water())
    for key in DIAGNOSTIC_ANGLES:
        assert key in g


def test_hemibond_geometry_passes_and_h_bond_geometry_fails():
    """The discriminating case: same R and alpha, different orientation."""
    crit = hemibond_criterion(beta_sum_max=20.0, gamma_diff_max=20.0)
    hemi = geometry_of(planar_pair(-108.0, 108.0))
    hbond = geometry_of(planar_pair(15.0, 150.0))
    assert hemibonds_in_frame(hemi, crit)[0]
    assert not hemibonds_in_frame(hbond, crit)[0]


def test_beta_min_is_what_rejects_the_donated_h_bond():
    """The plane-angle definition could not do this; the signed one can."""
    donating = geometry_of(planar_pair(15.0, 150.0))
    assert hemibonds_in_frame(donating, hemibond_criterion(beta_min=0.0))[0]
    assert not hemibonds_in_frame(donating, hemibond_criterion(beta_min=90.0))[0]


def test_symmetry_bound_rejects_a_lopsided_pair():
    """Both hydrogens away, but not straddling the axis evenly."""
    lopsided = geometry_of(planar_pair(100.0, 170.0))
    assert hemibonds_in_frame(lopsided, hemibond_criterion())[0]
    assert not hemibonds_in_frame(
        lopsided, hemibond_criterion(beta_sum_max=20.0))[0]


def test_default_criterion_sets_no_symmetry_bound():
    crit = hemibond_criterion()
    assert crit.beta_sum_max == 180.0 and crit.gamma_diff_max == 180.0


@pytest.mark.parametrize("R,passes", [(2.9, True), (3.1, False)])
def test_R_bound(R, passes):
    g = geometry_of(planar_pair(-108.0, 108.0, R=R))
    assert bool(hemibonds_in_frame(g, hemibond_criterion())[0]) is passes


@pytest.mark.parametrize("alpha,passes", [(30.0, False), (90.0, True),
                                          (140.0, False)])
def test_alpha_bound(alpha, passes):
    g = geometry_of(planar_pair(-108.0, 108.0, alpha_deg=alpha))
    assert bool(hemibonds_in_frame(g, hemibond_criterion())[0]) is passes


def test_nan_never_passes():
    """A one-hydrogen water has no second azimuth, so it cannot hemibond."""
    pos = oh_water()[:4]
    cell, pbc = np.diag(LARGE_CELL), np.array([False] * 3)
    g = hemibond_geometry(pos, cell, pbc, 0, [1],
                          np.array([0, 2]), np.array([1, 3]))
    assert not hemibonds_in_frame(g, hemibond_criterion())[0]


def test_summary_tracks_the_bounds_it_describes():
    """An override must not leave a summary that contradicts the numbers."""
    loose = hemibond_criterion()
    tight = hemibond_criterion(beta_sum_max=25.0, gamma_diff_max=25.0)
    assert "no symmetry bound" in loose.summary
    assert "no symmetry bound" not in tight.summary
    assert "25" in tight.summary and "25" in tight.describe()


def test_summary_states_every_bound():
    crit = hemibond_criterion(R_max=2.8, alpha_range=(50.0, 120.0),
                              beta_min=100.0, beta_sum_max=15.0,
                              gamma_diff_max=35.0)
    for token in ("2.8", "50", "120", "100", "15", "35"):
        assert token in crit.summary


def test_describe_names_both_planes_and_the_reference():
    text = hemibond_criterion().describe()
    assert "O*-H*-O_w plane" in text and "perpendicular" in text
    assert "Chipman" in text


def test_parameters_are_plain_python_for_the_cache_key():
    params = hemibond_criterion().parameters
    assert set(params) == {"R_max", "alpha_range", "beta_min",
                           "beta_sum_max", "gamma_diff_max"}
    json.dumps({k: list(v) if isinstance(v, tuple) else v
                for k, v in params.items()})


# ============================================================
# counts over a trajectory
# ============================================================

@pytest.fixture(scope="module")
def radical_counts():
    from chempiler import ChempilerTrajectory
    path = TESTS_DIR / "39_water_OH_rad.traj"
    if not path.exists():
        pytest.skip("39_water_OH_rad.traj not present")
    traj = ChempilerTrajectory(str(path), mode="molecular",
                               covalent_scale=0.8)
    traj.build(max_frames=50)
    ident = traj.defect_identity(charge=-1, verbose=False)
    return traj, ident, defect_hemibonds(traj.frames, ident, verbose=False)


def test_counts_cover_every_frame(radical_counts):
    traj, ident, counts = radical_counts
    assert len(counts.pairs) == len(traj.frames)
    assert counts.frame.size == len(traj.frames) * ident.n_defects
    assert np.isfinite(counts.per_frame()).all()


def test_counts_never_exceed_candidates(radical_counts):
    _, _, counts = radical_counts
    assert np.all(counts.count <= counts.candidates)
    assert 0.0 <= counts.fraction_of_shell() <= 1.0


def test_distribution_sums_to_one(radical_counts):
    _, _, counts = radical_counts
    assert counts.distribution().sum() == pytest.approx(1.0)


def test_pairs_are_centred_on_the_defect(radical_counts):
    _, ident, counts = radical_counts
    for t, ps in enumerate(counts.pairs):
        for star, _ in ps:
            assert star in set(ident.host_index[t].tolist())


def test_tightening_symmetry_cannot_add_hemibonds(radical_counts):
    traj, ident, counts = radical_counts
    tight = defect_hemibonds(traj.frames, ident, beta_sum_max=20.0,
                             gamma_diff_max=20.0, verbose=False)
    assert np.all(tight.count <= counts.count)


def test_criterion_is_carried_on_the_result(radical_counts):
    _, _, counts = radical_counts
    assert counts.criterion.name == DEFAULT_HEMIBOND_MODE


def test_frame_count_mismatch_raises(radical_counts):
    traj, ident, _ = radical_counts
    with pytest.raises(ValueError, match="identity covers"):
        defect_hemibonds(traj.frames[:-1], ident, verbose=False)


# ============================================================
# cache round trip
# ============================================================

def test_save_load_round_trip(radical_counts, tmp_path):
    _, _, counts = radical_counts
    path = tmp_path / "hemi.json"
    counts.save(path, param_key="abc")
    back, key = HemibondCounts.load(path)
    assert key == "abc"
    assert np.array_equal(back.count, counts.count)
    assert np.array_equal(back.candidates, counts.candidates)
    assert back.criterion == counts.criterion
    assert back.pairs == counts.pairs


def test_cache_file_is_reused(radical_counts, tmp_path, capsys):
    traj, ident, counts = radical_counts
    path = tmp_path / "hemi.json"
    defect_hemibonds(traj.frames, ident, cache_file=path, verbose=False)
    capsys.readouterr()
    again = defect_hemibonds(traj.frames, ident, cache_file=path, verbose=False)
    assert "loaded hemibond cache" in capsys.readouterr().out
    assert np.array_equal(again.count, counts.count)


def test_load_rejects_a_criterion_from_another_definition(tmp_path):
    """A cache written by an older definition must say so, not TypeError."""
    import json
    path = tmp_path / "old.json"
    path.write_text(json.dumps({
        "param_key": "x", "frame": [0], "center": [1], "count": [0],
        "candidates": [2], "pairs": [[]],
        "criterion": {"name": "chipman", "reference": "", "summary": "",
                      "R_max": 3.0, "alpha_range": [45.0, 125.0],
                      "beta": "lonepair", "beta_range": [0.0, 90.0],
                      "gamma_max": 30.0},
    }))
    with pytest.raises(ValueError, match="cannot read"):
        HemibondCounts.load(path)


def test_load_reports_both_unexpected_and_missing_fields(tmp_path):
    import json
    path = tmp_path / "old.json"
    path.write_text(json.dumps({
        "param_key": "x", "frame": [], "center": [], "count": [],
        "candidates": [], "pairs": [],
        "criterion": {"name": "x", "reference": "", "summary": "",
                      "R_max": 3.0, "alpha_range": [45.0, 125.0],
                      "gamma_max": 30.0},
    }))
    with pytest.raises(ValueError) as e:
        HemibondCounts.load(path)
    assert "gamma_max" in str(e.value) and "beta_min" in str(e.value)


def test_cache_from_a_different_criterion_raises(radical_counts, tmp_path):
    traj, ident, _ = radical_counts
    path = tmp_path / "hemi.json"
    defect_hemibonds(traj.frames, ident, cache_file=path, verbose=False)
    with pytest.raises(ValueError):
        defect_hemibonds(traj.frames, ident, beta_sum_max=20.0,
                         cache_file=path, verbose=False)


def test_trajectory_method_matches_the_function(radical_counts):
    traj, ident, counts = radical_counts
    via = traj.defect_hemibonds(ident, verbose=False)
    assert np.array_equal(via.count, counts.count)


# ============================================================
# the criterion resolved in R
# ============================================================

from chempiler.hemibond import (HemibondProfile, hemibond_profile,
                                isotropic_reference)

PROFILE_EDGES = np.arange(0.0, 3.0001, 0.05)       # ends exactly at R_max


@pytest.fixture(scope="module")
def radical_profile(radical_counts):
    traj, ident, _ = radical_counts
    return hemibond_profile(traj.frames, ident, PROFILE_EDGES, verbose=False,
                            beta_sum_max=30.0, gamma_diff_max=30.0)


def test_profile_counts_are_nested(radical_profile):
    p = radical_profile
    assert np.all(p.n_sym <= p.n_away)
    assert np.all(p.n_away <= p.n_tot)


def test_profile_up_to_R_max_reproduces_the_counts(radical_counts):
    """Summed to R_max, the profile is the shell count it resolves."""
    traj, ident, _ = radical_counts
    crit = dict(beta_sum_max=30.0, gamma_diff_max=30.0)
    counts = defect_hemibonds(traj.frames, ident, verbose=False, **crit)
    prof = hemibond_profile(traj.frames, ident, PROFILE_EDGES,
                            verbose=False, **crit)
    assert prof.n_sym.sum() == counts.count.sum()
    assert prof.n_tot.sum() == counts.candidates.sum()


def test_profile_ignores_the_criterions_R_max(radical_counts):
    traj, ident, _ = radical_counts
    edges = np.arange(2.0, 5.0001, 0.25)
    a = hemibond_profile(traj.frames, ident, edges, verbose=False)
    b = hemibond_profile(traj.frames, ident, edges, verbose=False, R_max=2.5)
    assert np.array_equal(a.n_away, b.n_away)
    assert a.n_away[edges[1:] > 3.0].sum() > 0


def test_fractions_blank_thin_bins(radical_profile):
    away, sym = radical_profile.fractions(min_pairs=10)
    thin = radical_profile.n_tot < 10
    assert np.all(np.isnan(away[thin])) and np.all(np.isnan(sym[thin]))
    ok = ~thin
    assert np.allclose(away[ok], radical_profile.n_away[ok]
                       / radical_profile.n_tot[ok])


def test_profile_rejects_bad_edges(radical_counts):
    traj, ident, _ = radical_counts
    with pytest.raises(ValueError):
        hemibond_profile(traj.frames, ident, [3.0, 2.0], verbose=False)


def test_profile_save_load_and_cache(radical_profile, radical_counts,
                                     tmp_path, capsys):
    traj, ident, _ = radical_counts
    path = tmp_path / "prof.json"
    kw = dict(verbose=False, beta_sum_max=30.0, gamma_diff_max=30.0,
              cache_file=path)
    hemibond_profile(traj.frames, ident, PROFILE_EDGES, **kw)
    capsys.readouterr()
    again = hemibond_profile(traj.frames, ident, PROFILE_EDGES, **kw)
    assert "loaded hemibond-profile cache" in capsys.readouterr().out
    assert np.array_equal(again.n_sym, radical_profile.n_sym)
    assert again.criterion == radical_profile.criterion
    with pytest.raises(ValueError):
        hemibond_profile(traj.frames, ident, PROFILE_EDGES[:-1], **kw)


def test_isotropic_reference_matches_the_analytic_alpha_factor():
    """Without alpha the documented 20.9 % / 1.74 %; alpha is independent of
    the water's orientation, so the window scales both by
    (cos 45 - cos 125) / 2 = 0.640."""
    n = 20_000
    free = isotropic_reference(n_samples=n, seed=1, alpha_range=(0.0, 180.0),
                               beta_sum_max=30.0, gamma_diff_max=30.0)
    win = isotropic_reference(n_samples=n, seed=1, beta_sum_max=30.0,
                              gamma_diff_max=30.0)
    assert free[0] == pytest.approx(0.209, abs=0.01)
    assert free[1] == pytest.approx(0.0174, abs=0.003)
    f = (np.cos(np.radians(45)) - np.cos(np.radians(125))) / 2
    assert win[0] == pytest.approx(f * free[0], abs=0.01)


def test_isotropic_reference_is_seeded():
    assert isotropic_reference(n_samples=500, seed=3) == \
        isotropic_reference(n_samples=500, seed=3)
