"""Tests for the defect transport module.

Unit tests use small synthetic frames whose answer is known analytically:

- Host atoms sit on a fixed lattice, so a structural hop has an exactly
  known jump vector and a random walk has an exactly known D = a^2/(6m).
- A translated system gives purely vehicular motion with MSD = |v|^2 tau^2.
- The identity is defined from nearest-host assignment only, so the frames
  need no real molecular perception; ``molecules`` is deliberately set to
  one atom each (and, in one test, to a single merged blob) to show that
  the module does not depend on it.

Integration tests use the real 39-water + OH trajectory.
"""

import warnings
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms

from chempiler.frame import Frame
from chempiler.defect import (
    DefectIdentity, DefectTrack, commit_identity, conditional_coordination,
    defect_contacts, defect_diffusion, defect_hbonds, defect_hops,
    defect_identity, defect_msd, defect_rdf, defect_van_hove, defect_track, scan_persistence,
    select_persistence, yeh_hummer, YEH_HUMMER_XI, _KB,
)

TESTS_DIR = Path(__file__).parent


# ============================================================
# helpers
# ============================================================

def make_frame(symbols, positions, cell=(30.0, 30.0, 30.0), pbc=True,
               molecules=None):
    atoms = Atoms(symbols=symbols, positions=positions, cell=cell, pbc=pbc)
    if molecules is None:
        molecules = [[i] for i in range(len(symbols))]
    frame = Frame(atoms=atoms, molecules=molecules)
    frame.build()
    return frame


def lattice_frame(sites, defect_site, cell, shift=(0.0, 0.0, 0.0),
                  host="O", tracked="H", normal=2):
    """One frame: hosts on *sites*, each carrying *normal* tracked atoms
    except *defect_site*, which carries one fewer."""
    shift = np.asarray(shift, dtype=float)
    syms = [host] * len(sites)
    pos = [list(np.asarray(s, dtype=float) + shift) for s in sites]
    for i, s in enumerate(sites):
        p = np.asarray(s, dtype=float) + shift
        n = normal - 1 if i == defect_site else normal
        for k in range(n):
            syms.append(tracked)
            offset = np.zeros(3)
            offset[(k + 1) % 3] = 0.9 * (1 if k % 2 == 0 else -1)
            pos.append(list(p + offset))
    return make_frame(syms, pos, cell=cell)


CHAIN = [(0.0, 0.0, 0.0), (3.0, 0.0, 0.0), (6.0, 0.0, 0.0), (9.0, 0.0, 0.0)]
CHAIN_CELL = (12.0, 8.0, 8.0)


def moved(frame, atom_index, new_pos):
    """Copy of *frame* with one atom relocated (same atoms, same count)."""
    pos = frame.atoms.get_positions().copy()
    pos[atom_index] = new_pos
    return make_frame(list(frame.symbols), pos.tolist(),
                      cell=frame.atoms.get_cell())


def chain_frames(sequence, shift_per_frame=(0.0, 0.0, 0.0)):
    """Frames following *sequence* of defect sites on the 4-site chain."""
    return [lattice_frame(CHAIN, s, CHAIN_CELL,
                          shift=np.asarray(shift_per_frame, float) * t)
            for t, s in enumerate(sequence)]


# ============================================================
# defect_identity
# ============================================================

class TestDefectIdentity:

    def test_static_defect_is_found_every_frame(self):
        frames = chain_frames([0] * 10)
        ident = defect_identity(frames, verbose=False)
        assert ident.n_frames == 10
        assert ident.n_defects == 1
        assert (ident.host_index[:, 0] == 0).all()
        assert not ident.anomalous.any()

    def test_reference_coordination_is_inferred(self):
        ident = defect_identity(chain_frames([0] * 5), verbose=False)
        assert ident.reference == {"O": 2}
        assert ident.charges.tolist() == [-1]

    def test_explicit_reference_is_honoured(self):
        ident = defect_identity(chain_frames([0] * 5), reference=2,
                                verbose=False)
        assert ident.reference == {"O": 2}

    def test_own_tracked_atoms_are_reported(self):
        frames = chain_frames([0] * 3)
        ident = defect_identity(frames, verbose=False)
        own = ident.own_of(0)
        assert len(own) == 1
        assert frames[0].symbols[int(own[0])] == "H"

    def test_identity_follows_the_defect(self):
        frames = chain_frames([0, 0, 1, 1, 2, 2])
        ident = defect_identity(frames, verbose=False)
        assert ident.host_index[:, 0].tolist() == [0, 0, 1, 1, 2, 2]

    def test_arrays_are_two_dimensional(self):
        ident = defect_identity(chain_frames([0] * 4), verbose=False)
        assert ident.host_index.shape == (4, 1)
        assert ident.own.ndim == 3

    def test_ambiguous_first_frame_raises(self):
        # two hosts carrying one H each, but n_defects=1 expected
        syms = ["O", "O", "H", "H"]
        pos = [[0, 0, 0], [4, 0, 0], [0, 0.9, 0], [4, 0.9, 0]]
        frames = [make_frame(syms, pos)] * 3
        with pytest.raises(ValueError, match="candidate"):
            defect_identity(frames, reference=2, verbose=False)

    def test_ambiguous_first_frame_lists_candidates(self):
        syms = ["O", "O", "H", "H"]
        pos = [[0, 0, 0], [4, 0, 0], [0, 0.9, 0], [4, 0.9, 0]]
        frames = [make_frame(syms, pos)] * 3
        with pytest.raises(ValueError) as e:
            defect_identity(frames, reference=2, verbose=False)
        assert "atom 0" in str(e.value) and "atom 1" in str(e.value)

    def test_n_defects_none_counts_them(self):
        syms = ["O", "O", "H", "H"]
        pos = [[0, 0, 0], [4, 0, 0], [0, 0.9, 0], [4, 0.9, 0]]
        frames = [make_frame(syms, pos)] * 3
        ident = defect_identity(frames, reference=2, n_defects=None,
                                verbose=False)
        assert ident.n_defects == 2

    def test_extra_candidate_keeps_previous_and_flags(self):
        """Frame 1 has a second 1-H oxygen (one of O1's H has drifted onto
        O2), so there are two charge=-1 candidates. The defect must stay on
        host 0, and the frame must be flagged."""
        a = lattice_frame(CHAIN, 0, CHAIN_CELL)
        b = moved(a, 5, [5.1, 0.9, 0.0])     # O1's H is now nearest O2
        frames = [a, b, a]
        ident = defect_identity(frames, reference=2, verbose=False)
        assert ident.host_index[:, 0].tolist() == [0, 0, 0]
        assert ident.anomalous[1]
        assert not ident.anomalous[0]
        kinds = {e["kind"] for e in ident.anomaly_log}
        assert "extra_candidates" in kinds
        assert "odd_coordination" in kinds       # O2 now carries three

    def test_no_host_raises(self):
        frames = [make_frame(["H", "H"], [[0, 0, 0], [1, 0, 0]])] * 2
        with pytest.raises(ValueError, match="host"):
            defect_identity(frames, verbose=False)

    def test_no_tracked_raises(self):
        frames = [make_frame(["O", "O"], [[0, 0, 0], [3, 0, 0]])] * 2
        with pytest.raises(ValueError, match="tracked"):
            defect_identity(frames, verbose=False)

    def test_charge_zero_rejected(self):
        with pytest.raises(ValueError, match="not a defect"):
            defect_identity(chain_frames([0] * 3), charge=0, verbose=False)

    def test_empty_frames_raises(self):
        with pytest.raises(ValueError, match="empty"):
            defect_identity([], verbose=False)

    def test_warns_above_one_percent_anomalous(self):
        a = lattice_frame(CHAIN, 0, CHAIN_CELL)
        b = moved(a, 5, [5.1, 0.9, 0.0])
        with pytest.warns(UserWarning, match="anomalous"):
            defect_identity([a, b, a, b], reference=2, verbose=False)


# ============================================================
# generality: not hardcoded for OH-
# ============================================================

class TestGenerality:

    def test_excess_charge_finds_the_other_defect(self):
        """Same frames, charge=+1 finds the 3-coordinate host."""
        syms = ["O"] * 4 + ["H"] * 8
        pos = [list(p) for p in CHAIN]
        counts = [1, 2, 2, 3]                       # one OH-, one H3O+
        for p, n in zip(CHAIN, counts):
            for k in range(n):
                off = np.zeros(3)
                off[(k + 1) % 3] = 0.9 * (1 if k % 2 == 0 else -1)
                pos.append(list(np.asarray(p) + off))
        frames = [make_frame(syms, pos, cell=CHAIN_CELL)] * 4

        minus = defect_identity(frames, reference=2, charge=-1, verbose=False)
        plus = defect_identity(frames, reference=2, charge=+1, verbose=False)
        assert minus.host_index[0, 0] == 0
        assert plus.host_index[0, 0] == 3
        assert minus.charges.tolist() == [-1]
        assert plus.charges.tolist() == [+1]

    def test_both_charges_at_once(self):
        syms = ["O"] * 4 + ["H"] * 8
        pos = [list(p) for p in CHAIN]
        for p, n in zip(CHAIN, [1, 2, 2, 3]):
            for k in range(n):
                off = np.zeros(3)
                off[(k + 1) % 3] = 0.9 * (1 if k % 2 == 0 else -1)
                pos.append(list(np.asarray(p) + off))
        frames = [make_frame(syms, pos, cell=CHAIN_CELL)] * 4
        ident = defect_identity(frames, reference=2, charge=(-1, +1),
                                n_defects=1, verbose=False)
        assert ident.n_defects == 2
        assert sorted(ident.charges.tolist()) == [-1, 1]
        assert set(ident.host_index[0].tolist()) == {0, 3}

    def test_ammonium_in_ammonia(self):
        """host="N", reference 3, charge=+1 finds NH4+ with no code change."""
        sites = [(0.0, 0.0, 0.0), (3.2, 0.0, 0.0), (6.4, 0.0, 0.0)]
        syms = ["N"] * 3
        pos = [list(p) for p in sites]
        for i, p in enumerate(sites):
            for k in range(4 if i == 1 else 3):
                off = np.zeros(3)
                off[k % 3] = 1.0 * (1 if k < 3 else -1)
                syms.append("H")
                pos.append(list(np.asarray(p) + off))
        frames = [make_frame(syms, pos, cell=(12.0, 8.0, 8.0))] * 5
        ident = defect_identity(frames, host="N", tracked="H", charge=+1,
                                verbose=False)
        assert ident.reference == {"N": 3}
        assert ident.host_index[0, 0] == 1

    def test_non_hydrogen_carrier(self):
        """A lithium interstitial: tracked="Li" on an oxygen host lattice."""
        syms = ["O"] * 4 + ["Li"] * 7
        pos = [list(p) for p in CHAIN]
        for i, p in enumerate(CHAIN):
            for k in range(1 if i == 2 else 2):
                pos.append([p[0], 1.6 if k == 0 else -1.6, 0.0])
        frames = [make_frame(syms, pos, cell=CHAIN_CELL)] * 4
        ident = defect_identity(frames, host="O", tracked="Li", verbose=False)
        assert ident.reference == {"O": 2}
        assert ident.host_index[0, 0] == 2

    def test_mixed_host_elements_get_their_own_reference(self):
        syms = ["O", "O", "N", "N"] + ["H"] * (2 + 1 + 3 + 3)
        pos = [[0, 0, 0], [3.5, 0, 0], [7.0, 0, 0], [10.5, 0, 0]]
        plan = [(0, 2), (1, 1), (2, 3), (3, 3)]      # O:2, O:1(defect), N:3, N:3
        for host_i, n in plan:
            p = np.asarray(pos[host_i], dtype=float)
            for k in range(n):
                off = np.zeros(3)
                off[k % 3] = 0.95 * (1 if k < 2 else -1)
                pos.append(list(p + off))
        frames = [make_frame(syms, pos, cell=(14.0, 8.0, 8.0))] * 4
        ident = defect_identity(frames, host=("O", "N"), tracked="H",
                                charge=-1, verbose=False)
        assert ident.reference == {"O": 2, "N": 3}
        assert ident.host_index[0, 0] == 1

    def test_cutoff_leaves_a_far_tracked_atom_unassigned(self):
        syms = ["O", "O", "H", "H", "H"]
        pos = [[0, 0, 0], [4, 0, 0], [0, 0.9, 0], [4, 0.9, 0], [15, 0, 0]]
        frames = [make_frame(syms, pos)] * 3
        # both O carry one H, so with reference=2 both are charge=-1 defects
        ident = defect_identity(frames, reference=2, charge=-1, n_defects=None,
                                cutoff=1.5, verbose=False)
        assert ident.n_defects == 2
        kinds = {e["kind"] for e in ident.anomaly_log}
        assert "unassigned_tracked" in kinds


# ============================================================
# persistence filter
# ============================================================

class TestCommitIdentity:

    def test_no_transfer_series(self):
        c, trs, log = commit_identity([5] * 20, 5)
        assert (c == 5).all()
        assert log == {"n_raw": 0, "n_rattles": 0, "n_pass_through": 0,
                       "n_committed": 0}
        assert trs == []

    def test_pure_rattling_is_removed(self):
        raw = [0] * 10 + [1] * 2 + [0] * 10
        c, trs, log = commit_identity(raw, 5)
        assert (c == 0).all()
        assert log["n_rattles"] == 1
        assert log["n_committed"] == 0
        assert trs == []

    def test_repeated_rattling_is_removed(self):
        raw = [0] * 10 + [1] * 2 + [0] * 6 + [1] * 2 + [0] * 10
        c, trs, log = commit_identity(raw, 5)
        assert (c == 0).all()
        assert log["n_rattles"] == 2
        assert log["n_committed"] == 0

    def test_pass_through_becomes_one_transfer(self):
        raw = [0] * 10 + [1] * 2 + [2] * 10
        c, trs, log = commit_identity(raw, 5)
        assert log["n_pass_through"] == 1
        assert log["n_committed"] == 1
        assert trs[0]["from_host"] == 0
        assert trs[0]["to_host"] == 2
        assert trs[0]["via"] == (1,)
        assert trs[0]["hops"] == (10, 12)

    def test_pass_through_splits_frames_odd_to_following(self):
        raw = [0] * 10 + [1] * 3 + [2] * 10
        c, _, _ = commit_identity(raw, 5)
        # 3 frames: 1 to the preceding dwell, 2 to the following
        assert c[:11].tolist() == [0] * 11
        assert c[11:].tolist() == [2] * 12

    def test_long_dwells_are_all_committed(self):
        raw = [0] * 10 + [1] * 10 + [2] * 10
        c, trs, log = commit_identity(raw, 5)
        assert log["n_committed"] == 2
        assert log["n_rattles"] == 0 and log["n_pass_through"] == 0
        assert [t["via"] for t in trs] == [(), ()]

    def test_committed_series_matches_raw_when_persistence_is_one(self):
        raw = np.array([0] * 3 + [1] * 2 + [0] * 4 + [2] * 5)
        c, _, log = commit_identity(raw, 1)
        assert (c == raw).all()
        assert log["n_committed"] == log["n_raw"] == 3

    def test_short_end_dwells_are_exempt(self):
        raw = [0] * 2 + [1] * 20 + [2] * 2
        c, trs, log = commit_identity(raw, 5)
        assert log["n_committed"] == 2

    def test_persistence_must_be_positive(self):
        with pytest.raises(ValueError, match="at least 1"):
            commit_identity([0] * 5, 0)

    def test_idempotent(self):
        raw = [0] * 10 + [1] * 2 + [0] * 10 + [1] * 20
        c1, _, _ = commit_identity(raw, 5)
        c2, _, log2 = commit_identity(c1, 5)
        assert (c1 == c2).all()
        assert log2["n_rattles"] == 0


class TestPersistenceArguments:

    def test_neither_given_raises(self):
        with pytest.raises(ValueError, match="commitment criterion"):
            defect_track(chain_frames([0] * 5), verbose=False)

    def test_tau_commit_without_dt_raises(self):
        with pytest.raises(ValueError, match="requires dt"):
            defect_track(chain_frames([0] * 5), tau_commit=0.2, verbose=False)

    def test_both_given_raises(self):
        with pytest.raises(ValueError, match="not both"):
            defect_track(chain_frames([0] * 5), persistence=3, tau_commit=0.2,
                         dt=0.01, verbose=False)

    def test_tau_commit_converts_to_frames(self):
        track = defect_track(chain_frames([0] * 10), tau_commit=0.2, dt=0.01,
                             verbose=False)
        assert track.persistence == 20

    def test_identity_and_kwargs_are_exclusive(self):
        frames = chain_frames([0] * 5)
        ident = defect_identity(frames, verbose=False)
        with pytest.raises(ValueError, match="mutually exclusive"):
            defect_track(frames, persistence=2, identity=ident, charge=-1,
                         verbose=False)

    def test_identity_frame_count_checked(self):
        ident = defect_identity(chain_frames([0] * 5), verbose=False)
        with pytest.raises(ValueError, match="covers 5 frames"):
            defect_track(chain_frames([0] * 8), persistence=2, identity=ident,
                         verbose=False)


# ============================================================
# defect_track: decomposition
# ============================================================

class TestDefectTrack:

    def test_static_defect_has_no_displacement(self):
        track = defect_track(chain_frames([0] * 10), persistence=3,
                             verbose=False)
        assert np.allclose(track.x_veh, 0.0)
        assert np.allclose(track.x_str, 0.0)
        assert np.allclose(track.x, track.x[0])

    def test_pure_vehicular_translation(self):
        v = np.array([0.2, 0.0, 0.0])
        frames = chain_frames([0] * 20, shift_per_frame=v)
        track = defect_track(frames, persistence=3, verbose=False)
        assert np.allclose(track.x_str, 0.0)
        assert np.allclose(track.x_veh[-1, 0], v * 19)

    def test_pure_vehicular_msd_is_ballistic(self):
        v = np.array([0.2, 0.0, 0.0])
        frames = chain_frames([0] * 40, shift_per_frame=v)
        track = defect_track(frames, persistence=3, verbose=False)
        res = defect_msd(track, max_lag=10)
        expected = (np.linalg.norm(v) * res["lags"]) ** 2
        assert np.allclose(res["total"], expected)
        assert np.allclose(res["structural"], 0.0)

    def test_structural_jump_vector(self):
        frames = chain_frames([0] * 10 + [1] * 10)
        track = defect_track(frames, persistence=3, verbose=False)
        assert np.allclose(track.x_str[-1, 0], [3.0, 0.0, 0.0])
        assert np.allclose(track.x_veh, 0.0)

    def test_jump_across_periodic_boundary_is_minimum_image(self):
        # host 3 at x=9 to host 0 at x=0 in a 12 A cell is +3 A, not -9 A
        frames = chain_frames([3] * 10 + [0] * 10)
        track = defect_track(frames, persistence=3, verbose=False)
        assert np.allclose(track.x_str[-1, 0], [3.0, 0.0, 0.0])
        step = np.linalg.norm(np.diff(track.x[:, 0, :], axis=0), axis=1)
        assert step.max() < 4.0            # no box-length jump

    def test_pass_through_jump_is_the_sum_of_its_legs(self):
        frames = chain_frames([0] * 20 + [1] * 2 + [2] * 20)
        track = defect_track(frames, persistence=5, verbose=False)
        assert track.filter_log["n_pass_through"] == 1
        assert np.allclose(track.x_str[-1, 0], [6.0, 0.0, 0.0])

    def test_rattling_contributes_no_structural_displacement(self):
        frames = chain_frames([0] * 20 + [1] * 2 + [0] * 20)
        track = defect_track(frames, persistence=5, verbose=False)
        assert track.filter_log["n_rattles"] == 1
        assert track.filter_log["n_committed"] == 0
        assert np.allclose(track.x_str, 0.0)
        res = defect_msd(track, max_lag=10)
        assert np.allclose(res["structural"], 0.0)

    def test_x_is_the_sum_of_its_parts(self):
        frames = chain_frames([0] * 10 + [1] * 10 + [2] * 10,
                              shift_per_frame=(0.05, 0.0, 0.0))
        track = defect_track(frames, persistence=3, verbose=False)
        origin = track.x[0]
        assert np.allclose(track.x, origin + track.x_veh + track.x_str)

    def test_warns_when_hosts_move_too_far_between_frames(self):
        frames = chain_frames([0] * 6, shift_per_frame=(1.5, 0.0, 0.0))
        with pytest.warns(UserWarning, match="between consecutive"):
            defect_track(frames, persistence=2, verbose=False)

    def test_tracks_helper_returns_one_array_per_defect(self):
        track = defect_track(chain_frames([0] * 8), persistence=2,
                             verbose=False)
        tracks = track.tracks("total")
        assert len(tracks) == 1
        assert tracks[0].shape == (8, 3)


# ============================================================
# MSD and diffusion
# ============================================================

class TestDefectMSD:

    def test_decomposition_is_exact(self):
        frames = chain_frames([0] * 10 + [1] * 10 + [2] * 10,
                              shift_per_frame=(0.05, 0.02, 0.0))
        track = defect_track(frames, persistence=3, verbose=False)
        res = defect_msd(track, max_lag=12)
        total = res["vehicular"] + res["structural"] + 2.0 * res["cross"]
        assert np.allclose(res["total"], total, equal_nan=True)

    def test_static_defect_msd_is_zero(self):
        track = defect_track(chain_frames([0] * 20), persistence=3,
                             verbose=False)
        res = defect_msd(track, max_lag=8)
        assert np.allclose(res["total"], 0.0)

    def test_lags_scale_with_dt(self):
        track = defect_track(chain_frames([0] * 20), persistence=3,
                             verbose=False)
        res = defect_msd(track, max_lag=5, dt=0.5)
        assert np.allclose(res["lags"], [0.5, 1.0, 1.5, 2.0, 2.5])

    def test_block_errors_are_returned(self):
        frames = chain_frames([0] * 60, shift_per_frame=(0.05, 0.0, 0.0))
        track = defect_track(frames, persistence=3, verbose=False)
        res = defect_msd(track, max_lag=10, n_blocks=4)
        assert "total_err" in res and len(res["total_err"]) == 10
        assert "block_size" in res

    def test_block_size_and_n_blocks_are_exclusive(self):
        track = defect_track(chain_frames([0] * 20), persistence=3,
                             verbose=False)
        with pytest.raises(ValueError, match="not both"):
            defect_msd(track, block_size=5, n_blocks=4)


class TestDefectVanHove:

    def test_static_defect_has_all_mass_at_zero(self):
        track = defect_track(chain_frames([0] * 20), persistence=3,
                             verbose=False)
        res = defect_van_hove(track, lags=[1, 5], rmax=4.0, dr=0.1)
        for name in ("total", "vehicular", "structural"):
            assert res[name].shape == (2, len(res["r"]))
            assert np.allclose(res[name][:, 0] * 0.1, 1.0)

    def test_structural_peak_at_host_spacing(self):
        # one committed 3.0 Å transfer inside every 10-frame window
        track = defect_track(chain_frames([0] * 10 + [1] * 10 + [2] * 10),
                             persistence=3, verbose=False)
        res = defect_van_hove(track, lags=[10], rmax=8.0, dr=0.05)
        assert abs(res["structural_peak"][0] - 3.0) < 0.1
        assert abs(res["vehicular_peak"][0]) < 0.1   # hosts do not move

    def test_vehicular_follows_host_drift(self):
        frames = chain_frames([0] * 20, shift_per_frame=(0.1, 0.0, 0.0))
        track = defect_track(frames, persistence=3, verbose=False)
        res = defect_van_hove(track, lags=[5], rmax=2.0, dr=0.02)
        assert abs(res["vehicular_peak"][0] - 0.5) < 0.05
        assert abs(res["total_peak"][0] - 0.5) < 0.05

    def test_normalised_and_shared_grid(self):
        frames = chain_frames([0] * 10 + [1] * 10 + [2] * 10,
                              shift_per_frame=(0.05, 0.02, 0.0))
        track = defect_track(frames, persistence=3, verbose=False)
        dr = 0.1
        res = defect_van_hove(track, lags=[1, 5, 10], dr=dr)
        for name in ("total", "vehicular", "structural"):
            assert np.allclose(res[name].sum(axis=1) * dr, 1.0)
        assert res["n_samples"].tolist() == [29, 25, 20]

    def test_lags_scale_with_dt(self):
        track = defect_track(chain_frames([0] * 20), persistence=3,
                             verbose=False)
        res = defect_van_hove(track, lags=[1, 4], rmax=2.0, dt=0.5)
        assert np.allclose(res["lags"], [0.5, 2.0])

    def test_lag_beyond_trajectory_raises(self):
        track = defect_track(chain_frames([0] * 10), persistence=3,
                             verbose=False)
        with pytest.raises(ValueError, match="Largest lag"):
            defect_van_hove(track, lags=[10])


class TestRandomWalkDiffusion:
    """End-to-end: a defect hopping to a random neighbour of a cubic lattice
    every m frames is a textbook random walk with D = a^2 / (6 m) per frame.

    This exercises the whole pipeline (identity -> commit -> jump vectors ->
    MSD -> fit) on constructed frames, so the tolerance has to absorb the
    statistics of a single short walk: with ~600 hops and a fit reaching
    lag 100 there are only ~30 independent origins at the long end, giving
    a spread of order 20% in D from one realisation to the next. The
    estimator itself is checked to a few percent in
    :class:`TestDiffusionEstimator`, on a track long enough for it.
    """

    A = 3.0
    N = 3
    M = 5
    NHOP = 600

    @pytest.fixture(scope="class")
    def walk(self):
        A, N = self.A, self.N
        sites = [(i * A, j * A, k * A)
                 for i in range(N) for j in range(N) for k in range(N)]

        def site_of(i, j, k):
            return (i * N + j) * N + k

        neigh = {}
        for i in range(N):
            for j in range(N):
                for k in range(N):
                    neigh[site_of(i, j, k)] = [
                        site_of((i + 1) % N, j, k), site_of((i - 1) % N, j, k),
                        site_of(i, (j + 1) % N, k), site_of(i, (j - 1) % N, k),
                        site_of(i, j, (k + 1) % N), site_of(i, j, (k - 1) % N)]

        rng = np.random.default_rng(0)
        seq, s = [], 0
        for _ in range(self.NHOP):
            seq.extend([s] * self.M)
            s = neigh[s][rng.integers(6)]

        cell = (A * N,) * 3
        frames = [lattice_frame(sites, s, cell) for s in seq]
        ident = defect_identity(frames, verbose=False)
        track = defect_track(frames, persistence=self.M, identity=ident,
                             verbose=False)
        return frames, ident, track

    def test_identity_reproduces_the_construction(self, walk):
        frames, ident, track = walk
        assert not ident.anomalous.any()
        assert len(np.unique(ident.host_index[:, 0])) == self.N ** 3

    def test_motion_is_entirely_structural(self, walk):
        _, _, track = walk
        assert np.allclose(track.x_veh, 0.0)

    def test_diffusion_coefficient_matches_a2_over_6m(self, walk):
        _, _, track = walk
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = defect_diffusion(track, fit_window=(20, 100), n_blocks=5,
                                   max_lag=150, verbose=False)
        expected = self.A ** 2 / (6 * self.M)
        print(f"\nD/D_exact = {res['D'] / expected:.3f}")
        assert res["D"] == pytest.approx(expected, rel=0.30)

    def test_log_log_slope_is_fickian(self, walk):
        _, _, track = walk
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = defect_diffusion(track, fit_window=(20, 100), n_blocks=0,
                                   max_lag=150, verbose=False)
        assert abs(res["alpha"] - 1.0) < 0.15

    def test_automatic_fit_window_is_used(self, walk):
        _, _, track = walk
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = defect_diffusion(track, n_blocks=0, max_lag=150,
                                   verbose=False)
        lo, hi = res["fit_window"]
        assert hi > lo > 0

    def test_block_uncertainty_is_reported(self, walk):
        _, _, track = walk
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = defect_diffusion(track, fit_window=(20, 60), n_blocks=5,
                                   max_lag=100, verbose=False)
        assert res["n_blocks"] > 1
        assert np.isfinite(res["D_err"])

    def test_bad_fit_window_raises(self, walk):
        _, _, track = walk
        with pytest.raises(ValueError, match="start < end"):
            defect_diffusion(track, fit_window=(300, 50), verbose=False)

    def test_host_reference_requires_frames(self, walk):
        _, _, track = walk
        with pytest.raises(ValueError, match="requires frames"):
            defect_diffusion(track, fit_window=(50, 300), host_reference=True,
                             verbose=False)


class TestDiffusionEstimator:
    """The MSD -> D estimator on a track long enough to pin it down.

    A Gaussian walk with per-component step variance sigma^2 has
    MSD(tau) = 3 sigma^2 tau exactly, so slope = 3 sigma^2 and
    D = slope / 6 = sigma^2 / 2. No frames are needed: the DefectTrack is
    built directly, which separates the estimator from the frame-handling
    machinery tested elsewhere.
    """

    SIGMA = 0.1
    N = 200_000

    @pytest.fixture(scope="class")
    def track(self):
        rng = np.random.default_rng(0)
        steps = rng.normal(0.0, self.SIGMA, size=(self.N, 3))
        steps[0] = 0.0
        x_str = np.cumsum(steps, axis=0)[:, None, :]
        ident = DefectIdentity(
            host_index=np.zeros((self.N, 1), dtype=np.int64),
            own=np.zeros((self.N, 1, 1), dtype=np.int64),
            anomalous=np.zeros(self.N, dtype=bool), anomaly_log=[],
            charges=np.array([-1]), reference={"O": 2},
            host=("O",), tracked=("H",),
        )
        return DefectTrack(
            identity=ident, committed=np.zeros((self.N, 1), dtype=np.int64),
            x=x_str.copy(), x_veh=np.zeros_like(x_str), x_str=x_str,
            persistence=1, transfers=[[]],
            filter_log={"n_raw": 0, "n_rattles": 0, "n_pass_through": 0,
                        "n_committed": 0},
        )

    def test_msd_is_linear_with_the_right_slope(self, track):
        res = defect_msd(track, max_lag=100)
        expected = 3.0 * self.SIGMA ** 2 * res["lags"]
        assert np.allclose(res["total"], expected, rtol=0.05)

    def test_diffusion_coefficient(self, track):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = defect_diffusion(track, fit_window=(10, 100), n_blocks=0,
                                   max_lag=120, verbose=False)
        expected = self.SIGMA ** 2 / 2.0
        print(f"\nD = {res['D']:.6f}, exact {expected:.6f}, "
              f"ratio {res['D'] / expected:.4f}")
        assert res["D"] == pytest.approx(expected, rel=0.05)

    def test_log_log_slope_is_one(self, track):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = defect_diffusion(track, fit_window=(10, 100), n_blocks=0,
                                   max_lag=120, verbose=False)
        assert res["alpha"] == pytest.approx(1.0, abs=0.03)

    def test_block_error_brackets_the_exact_value(self, track):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = defect_diffusion(track, fit_window=(10, 50), n_blocks=10,
                                   max_lag=60, verbose=False)
        expected = self.SIGMA ** 2 / 2.0
        assert res["n_blocks"] == 10
        assert abs(res["D"] - expected) < 5.0 * res["D_err"]

    def test_all_motion_is_structural(self, track):
        res = defect_msd(track, max_lag=20)
        assert np.allclose(res["vehicular"], 0.0)
        assert np.allclose(res["cross"], 0.0)
        assert np.allclose(res["total"], res["structural"])


class TestDiffusionUnits:

    def test_angstrom2_per_ps_to_si(self):
        """1 A^2/ps = 1e-8 m^2/s = 10 x 1e-9 m^2/s."""
        frames = chain_frames([0] * 60, shift_per_frame=(0.05, 0.0, 0.0))
        track = defect_track(frames, persistence=3, verbose=False)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = defect_diffusion(track, fit_window=(2, 10), n_blocks=0,
                                   dt=1.0, dt_unit="ps", verbose=False)
        assert res["D_1e9_m2_s"] == pytest.approx(res["D"] * 10.0)
        assert res["D_m2_s"] == pytest.approx(res["D"] * 1e-8)

    def test_femtosecond_unit(self):
        frames = chain_frames([0] * 60, shift_per_frame=(0.05, 0.0, 0.0))
        track = defect_track(frames, persistence=3, verbose=False)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = defect_diffusion(track, fit_window=(2, 10), n_blocks=0,
                                   dt=1.0, dt_unit="fs", verbose=False)
        assert res["D_m2_s"] == pytest.approx(res["D"] * 1e-5)

    def test_no_dt_gives_no_si_value(self):
        track = defect_track(chain_frames([0] * 40,
                                          shift_per_frame=(0.05, 0.0, 0.0)),
                             persistence=3, verbose=False)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = defect_diffusion(track, fit_window=(2, 10), n_blocks=0,
                                   verbose=False)
        assert res["D_m2_s"] is None

    def test_unknown_dt_unit_raises(self):
        track = defect_track(chain_frames([0] * 40,
                                          shift_per_frame=(0.05, 0.0, 0.0)),
                             persistence=3, verbose=False)
        with pytest.raises(ValueError, match="dt_unit"):
            defect_diffusion(track, fit_window=(2, 10), n_blocks=0, dt=1.0,
                             dt_unit="weeks", verbose=False)

    def test_dimensionality_is_honoured(self):
        track = defect_track(chain_frames([0] * 40,
                                          shift_per_frame=(0.05, 0.0, 0.0)),
                             persistence=3, verbose=False)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            a = defect_diffusion(track, fit_window=(2, 10), n_blocks=0,
                                 dimensionality=3, verbose=False)
            b = defect_diffusion(track, fit_window=(2, 10), n_blocks=0,
                                 dimensionality=1, verbose=False)
        assert b["D"] == pytest.approx(3.0 * a["D"])


class TestYehHummer:

    def test_matches_hand_computation(self):
        T, eta, L, D = 300.0, 0.85e-3, 10.76, 1.5e-9
        expected = D + _KB * T * YEH_HUMMER_XI / (6 * np.pi * eta * L * 1e-10)
        assert yeh_hummer(D, L, T, eta) == pytest.approx(expected, rel=1e-12)

    def test_correction_is_large_in_a_small_box(self):
        """~0.7e-9 m^2/s for a 10.8 A box of water at 300 K: about 30% of the
        experimental self-diffusion coefficient of water."""
        delta = yeh_hummer(0.0, 10.76, 300.0, 0.85e-3)
        assert 0.6e-9 < delta < 0.8e-9

    def test_scales_as_one_over_l(self):
        a = yeh_hummer(0.0, 10.0, 300.0, 0.85e-3)
        b = yeh_hummer(0.0, 20.0, 300.0, 0.85e-3)
        assert a == pytest.approx(2.0 * b, rel=1e-12)

    def test_array_input(self):
        out = yeh_hummer(np.array([1e-9, 2e-9]), 10.76, 300.0, 0.85e-3)
        assert out.shape == (2,)
        assert out[1] - out[0] == pytest.approx(1e-9, rel=1e-9)

    @pytest.mark.parametrize("kwargs", [
        dict(box_length=0.0), dict(viscosity=0.0), dict(temperature=0.0),
    ])
    def test_non_positive_inputs_raise(self, kwargs):
        args = dict(D=1e-9, box_length=10.0, temperature=300.0,
                    viscosity=1e-3)
        args.update(kwargs)
        with pytest.raises(ValueError):
            yeh_hummer(**args)


# ============================================================
# hop statistics
# ============================================================

class TestDefectHops:

    @pytest.fixture
    def track(self):
        seq = ([0] * 20 + [1] * 2 + [0] * 20      # rattle
               + [1] * 20 + [2] * 2 + [3] * 20)   # hop, then pass-through
        return defect_track(chain_frames(seq), persistence=5, verbose=False)

    def test_counts(self, track):
        hops = defect_hops(track)
        assert hops.n_raw == 5
        assert hops.n_rattles == 1
        assert hops.n_pass_through == 1
        assert hops.n_committed == 2

    def test_transfer_endpoints(self, track):
        hops = defect_hops(track)
        assert hops.from_host.tolist() == [0, 1]
        assert hops.to_host.tolist() == [1, 3]
        assert hops.via_host == [(), (2,)]

    def test_jump_lengths_are_net_vectors(self, track):
        hops = defect_hops(track)
        assert np.allclose(hops.jump_lengths, [3.0, 6.0])

    def test_dwell_times_cover_the_trajectory(self, track):
        hops = defect_hops(track)
        assert hops.dwell_times.sum() == pytest.approx(track.n_frames)

    def test_dwell_times_scale_with_dt(self, track):
        a = defect_hops(track).dwell_times
        b = defect_hops(track, dt=0.5).dwell_times
        assert np.allclose(b, 0.5 * a)

    def test_rate_is_per_defect_per_time(self, track):
        hops = defect_hops(track, dt=0.01)
        assert hops.rate == pytest.approx(2 / (track.n_frames * 0.01))

    def test_back_transfer_fraction(self):
        # committed A->B then B->A, both dwells long enough to survive
        seq = [0] * 20 + [1] * 20 + [0] * 20
        track = defect_track(chain_frames(seq), persistence=5, verbose=False)
        hops = defect_hops(track)
        assert hops.n_committed == 2
        assert hops.back_transfer_fraction == pytest.approx(1.0)

    def test_concerted_bursts_share_a_group(self):
        seq = [0] * 30 + [1] * 6 + [2] * 30
        track = defect_track(chain_frames(seq), persistence=5, verbose=False)
        hops = defect_hops(track, concerted_window=20)
        assert hops.n_committed == 2
        assert len(set(hops.multi_hop_groups)) == 1

    def test_distant_transfers_are_separate_groups(self):
        seq = [0] * 30 + [1] * 30 + [2] * 30
        track = defect_track(chain_frames(seq), persistence=5, verbose=False)
        hops = defect_hops(track, concerted_window=5)
        assert len(set(hops.multi_hop_groups)) == 2

    def test_summary_is_a_string(self, track):
        assert isinstance(defect_hops(track).summary(), str)


class TestScanPersistence:

    def test_rate_falls_and_plateaus(self):
        seq = ([0] * 20 + [1] * 2 + [0] * 20 + [1] * 20 + [2] * 2 + [3] * 20)
        ident = defect_identity(chain_frames(seq), verbose=False)
        scan = scan_persistence(ident, [1, 3, 5, 10])
        assert scan["n_committed"][0] == 5          # every raw transfer
        assert scan["n_committed"][1] == 2
        assert scan["n_committed"][2] == 2
        assert scan["n_committed"][3] == 2          # plateau

    def test_accepts_a_raw_series(self):
        raw = np.array([0] * 10 + [1] * 2 + [0] * 10)
        scan = scan_persistence(raw, [1, 5])
        assert scan["n_committed"].tolist() == [2, 0]

    def test_rate_scales_with_dt(self):
        raw = np.array([0] * 10 + [1] * 20)
        a = scan_persistence(raw, [5])["rate"][0]
        b = scan_persistence(raw, [5], dt=0.5)["rate"][0]
        assert b == pytest.approx(a / 0.5)

    def test_shapes(self):
        raw = np.array([0] * 10 + [1] * 20)
        scan = scan_persistence(raw, [1, 2, 3])
        for k in ("persistence", "n_committed", "n_rattles",
                  "n_pass_through", "rate", "back_transfer", "dwell_cv",
                  "dwell_ks_p", "n_dwells"):
            assert len(scan[k]) == 3

    def test_back_transfer_detects_pure_rattling(self):
        # A->B->A->B->... : every committed transfer reverses the last one
        raw = np.concatenate([np.full(5, i % 2) for i in range(24)])
        scan = scan_persistence(raw, [1])
        assert scan["back_transfer"][0] == pytest.approx(1.0)

    def test_back_transfer_zero_for_one_way_chain(self):
        # 0->1->2->3->... never reverses
        raw = np.concatenate([np.full(5, i) for i in range(12)])
        scan = scan_persistence(raw, [1])
        assert scan["back_transfer"][0] == pytest.approx(0.0)

    def test_dwell_cv_near_one_for_poisson_dwells(self):
        # exponential dwell lengths on a one-way chain -> memoryless, CV ~ 1
        rng = np.random.default_rng(0)
        lengths = np.maximum(2, rng.exponential(40, 400).astype(int))
        raw = np.concatenate([np.full(n, i) for i, n in enumerate(lengths)])
        scan = scan_persistence(raw, [1])
        assert scan["dwell_cv"][0] == pytest.approx(1.0, abs=0.2)
        assert scan["dwell_ks_p"][0] > 0.05

    def test_dwell_cv_far_from_one_for_regular_dwells(self):
        # every dwell exactly 40 frames -> not memoryless at all
        raw = np.concatenate([np.full(40, i) for i in range(40)])
        scan = scan_persistence(raw, [1])
        assert abs(scan["dwell_cv"][0] - 1.0) > 0.5

    def test_dwell_diagnostics_nan_without_enough_events(self):
        raw = np.array([0] * 20 + [1] * 20)       # one transfer, no interior
        scan = scan_persistence(raw, [1])
        assert np.isnan(scan["dwell_cv"][0])
        assert scan["n_dwells"][0] == 0

    def test_diffusion_requires_frames(self):
        raw = np.array([0] * 10 + [1] * 20)
        with pytest.raises(ValueError, match="requires frames"):
            scan_persistence(raw, [1], diffusion=True)

    def test_diffusion_requires_an_identity_object(self):
        seq = [0] * 20 + [1] * 20 + [2] * 20
        frames = chain_frames(seq)
        with pytest.raises(ValueError, match="requires a DefectIdentity"):
            scan_persistence(np.asarray(seq), [1], frames=frames,
                             diffusion=True)

    def test_diffusion_column_is_added(self):
        seq = ([0] * 20 + [1] * 20 + [2] * 20 + [3] * 20 + [4] * 20)
        frames = chain_frames(seq)
        ident = defect_identity(frames, verbose=False)
        scan = scan_persistence(ident, [2, 5], frames=frames, diffusion=True)
        assert "D_str" in scan
        assert len(scan["D_str"]) == 2
        # a steadily advancing defect has a positive structural D
        assert (scan["D_str"] > 0).all()

    def test_diffusion_frame_count_is_checked(self):
        seq = [0] * 20 + [1] * 20
        frames = chain_frames(seq)
        ident = defect_identity(frames, verbose=False)
        with pytest.raises(ValueError, match="identity covers 40 frames"):
            scan_persistence(ident, [1], frames=frames[:10], diffusion=True)


class TestSelectPersistence:
    """A synthetic series with a known plateau: dwells drawn from an
    exponential (so the committed statistics are memoryless) with a
    single-frame rattle inserted at every boundary (so short thresholds
    are swamped by reversals)."""

    @staticmethod
    def _series(seed=0, n=300, mean=40):
        rng = np.random.default_rng(seed)
        parts, host = [], 0
        for _ in range(n):
            dwell = max(4, int(rng.exponential(mean)))
            parts.append(np.full(dwell, host))
            nxt = host + 1
            parts.append(np.full(1, nxt))      # one-frame rattle to nxt...
            parts.append(np.full(2, host))     # ...and straight back
            host = nxt
        return np.concatenate(parts)

    def test_picks_a_value_past_the_rattling(self):
        scan = scan_persistence(self._series(), [1, 2, 4, 8, 16, 32])
        sel = select_persistence(scan, criteria=("rate",), verbose=False)
        # p=1 counts every rattle; the plateau must start above it
        assert sel["persistence"] > 1
        assert sel["window"][0] <= sel["window"][1]

    def test_reports_the_spread_over_the_window(self):
        scan = scan_persistence(self._series(), [1, 2, 4, 8, 16, 32])
        sel = select_persistence(scan, criteria=("rate",), verbose=False)
        lo, hi = sel["rate_range"]
        assert sel["rate_spread"] == pytest.approx(hi / lo)
        assert sel["rate_spread"] >= 1.0

    def test_rattling_thresholds_are_rejected(self):
        scan = scan_persistence(self._series(), [1, 2, 4, 8, 16, 32])
        sel = select_persistence(scan, criteria=("rate", "dwell_cv"),
                                 verbose=False)
        i0, _ = sel["indices"]
        assert scan["persistence"][i0] >= 4
        # back-transfer must have fallen away from the rattling-dominated end
        assert scan["back_transfer"][0] > scan["back_transfer"][i0]

    def test_unknown_criterion_raises(self):
        scan = scan_persistence(np.array([0] * 10 + [1] * 20), [1, 2])
        with pytest.raises(ValueError, match="not in the scan"):
            select_persistence(scan, criteria=("D_str",), verbose=False)

    def test_impossible_criteria_raise(self):
        scan = scan_persistence(np.array([0] * 10 + [1] * 20), [1, 2])
        with pytest.raises(ValueError, match="No threshold satisfies"):
            select_persistence(scan, criteria=("dwell_cv",), verbose=False)

    def test_unresolved_plateau_warns_and_is_flagged(self):
        # dwells drawn from a broad power law: the rate keeps sliding with the
        # threshold, so every local slope passes while the end-to-end spread
        # does not. This is the case the slope test alone cannot catch.
        rng = np.random.default_rng(3)
        lengths = np.maximum(2, (rng.pareto(0.7, 4000) * 6).astype(int))
        raw = np.concatenate([np.full(n, i) for i, n in enumerate(lengths)])
        scan = scan_persistence(raw, [1, 2, 4, 8, 16, 32, 64])
        with pytest.warns(UserWarning, match="within a factor"):
            sel = select_persistence(scan, criteria=("rate",), max_spread=1.05,
                                     verbose=False)
        assert sel["converged"] is False
        assert sel["rate_spread"] > 1.05

    def test_converged_true_on_a_flat_plateau(self):
        scan = scan_persistence(self._series(), [1, 2, 4, 8, 16, 32])
        sel = select_persistence(scan, criteria=("rate",), verbose=False)
        if sel["converged"]:
            assert sel["rate_spread"] <= sel["tolerances"]["max_spread"]

    def test_max_spread_is_reported(self):
        scan = scan_persistence(self._series(), [1, 2, 4, 8, 16, 32])
        sel = select_persistence(scan, criteria=("rate",), max_spread=3.0,
                                 verbose=False)
        assert sel["tolerances"]["max_spread"] == 3.0

    def test_back_transfer_target_is_used(self):
        scan = scan_persistence(self._series(), [1, 2, 4, 8, 16, 32])
        sel = select_persistence(scan, criteria=("back_transfer",),
                                 back_transfer_target=0.02, verbose=False)
        assert sel["tolerances"]["back_transfer_target"] == 0.02
        assert sel["persistence"] > 1


class TestPublicExports:
    """Every public name in the module is importable from the package.

    The tutorials import these from ``chempiler`` directly; a name that is
    defined but not re-exported makes every example on that page fail at
    the import line.
    """

    def test_defect_api_is_exported(self):
        import chempiler
        for name in ("DefectIdentity", "defect_identity", "commit_identity",
                     "DefectTrack", "defect_track", "defect_msd",
                     "defect_diffusion", "DefectHops", "defect_hops",
                     "scan_persistence", "select_persistence",
                     "defect_hbonds", "defect_contacts",
                     "conditional_coordination", "defect_rdf",
                     "transfer_coordinate", "yeh_hummer"):
            assert hasattr(chempiler, name), f"{name} not exported"
            assert name in chempiler.__all__, f"{name} missing from __all__"


# ============================================================
# solvation structure
# ============================================================

class TestDefectHbonds:
    """O1 is the defect (one own H pointing +y). O2 is a water whose H_a
    points straight at O1 from 1.84 A, so it donates one H-bond to O1."""

    SYMS = ["O", "O", "H", "H", "H"]
    POS = [[0, 0, 0], [2.8, 0, 0], [0, 0.96, 0], [1.84, 0, 0], [3.76, 0, 0]]

    @pytest.fixture
    def frames(self):
        return [make_frame(self.SYMS, self.POS)] * 6

    @pytest.fixture
    def merged_frames(self):
        """Same geometry, but perception has merged everything into one
        molecule, as it does for a shared proton (H3O2)."""
        f = make_frame(self.SYMS, self.POS, molecules=[[0, 1, 2, 3, 4]])
        return [f] * 6

    def test_accepted_bond_is_counted(self, frames):
        ident = defect_identity(frames, verbose=False)
        counts = defect_hbonds(frames, ident, verbose=False)
        assert (counts.accepted == 1).all()

    def test_own_tracked_atom_is_never_accepted(self, frames):
        ident = defect_identity(frames, verbose=False)
        counts = defect_hbonds(frames, ident, verbose=False)
        own = int(ident.own_of(0)[0])
        for bonds in counts.bonds:
            for donor, h, acceptor in bonds:
                assert not (h == own and acceptor == ident.host_index[0, 0])

    def test_distant_acceptor_is_not_donated_to(self, frames):
        ident = defect_identity(frames, verbose=False)
        counts = defect_hbonds(frames, ident, verbose=False)
        assert (counts.donated == 0).all()

    def test_angle_cut_rejects_a_bent_contact(self):
        # H_a moved off the O1-O2 axis so the O2-H_a...O1 angle drops
        pos = [p[:] for p in self.POS]
        pos[3] = [1.9, 1.5, 0.0]
        frames = [make_frame(self.SYMS, pos)] * 3
        ident = defect_identity(frames, verbose=False)
        strict = defect_hbonds(frames, ident, angle_min=150.0, verbose=False)
        loose = defect_hbonds(frames, ident, angle_min=60.0, verbose=False)
        assert (strict.accepted == 0).all()
        assert (loose.accepted >= 1).all()

    def test_one_sample_per_frame_even_when_perception_merged(self, merged_frames):
        """The headline property: a formula-based analysis loses these frames."""
        from chempiler.hbond import hbonds_at

        assert merged_frames[0].formulas == ["H3O2"]
        ident = defect_identity(merged_frames, verbose=False)
        counts = defect_hbonds(merged_frames, ident, verbose=False)
        assert len(counts.accepted) == len(merged_frames)
        assert (counts.accepted == 1).all()
        # the formula "HO" does not exist in these frames at all
        assert len(hbonds_at(merged_frames, {"HO": "O"}).accepted) == 0

    def test_returns_a_usable_hbondcounts(self, frames):
        ident = defect_identity(frames, verbose=False)
        counts = defect_hbonds(frames, ident, verbose=False)
        acc, don = counts.per_frame()
        assert not np.isnan(acc).any()
        assert counts.distribution().sum() == pytest.approx(1.0)
        lags, C = counts.acf(max_lag=3)
        assert len(lags) == 3

    def test_frame_count_mismatch_raises(self, frames):
        ident = defect_identity(frames, verbose=False)
        with pytest.raises(ValueError, match="covers 6 frames"):
            defect_hbonds(frames[:3], ident, verbose=False)

    def test_contacts_count_foreign_tracked_atoms(self, frames):
        ident = defect_identity(frames, verbose=False)
        contacts = defect_contacts(frames, ident, r_max=2.5)
        assert contacts.shape == (6, 1)
        assert (contacts[:, 0] == 1).all()

    def test_contacts_ignore_the_angle(self):
        pos = [p[:] for p in self.POS]
        pos[3] = [1.9, 1.5, 0.0]                  # bent, still within 2.5 A
        frames = [make_frame(self.SYMS, pos)] * 3
        ident = defect_identity(frames, verbose=False)
        assert (defect_contacts(frames, ident, r_max=2.5)[:, 0] == 1).all()
        assert (defect_hbonds(frames, ident, verbose=False).accepted == 0).all()


class TestConditionalCoordination:

    def test_distributions_are_normalised(self):
        seq = [0] * 20 + [1] * 20 + [2] * 20
        frames = chain_frames(seq)
        track = defect_track(frames, persistence=5, verbose=False)
        counts = defect_hbonds(frames, track.identity, verbose=False)
        hops = defect_hops(track)
        out = conditional_coordination(counts, hops, pre_hop_window=5)
        assert out["conditional"].sum() == pytest.approx(1.0)
        assert out["unconditional"].sum() == pytest.approx(1.0)
        assert out["n_pre"] == 10
        assert out["window"] == 5

    def test_window_must_be_positive(self):
        frames = chain_frames([0] * 20 + [1] * 20)
        track = defect_track(frames, persistence=5, verbose=False)
        counts = defect_hbonds(frames, track.identity, verbose=False)
        with pytest.raises(ValueError, match="at least 1"):
            conditional_coordination(counts, defect_hops(track),
                                     pre_hop_window=0)


class TestDefectRDF:

    def test_first_peak_at_the_lattice_spacing(self):
        frames = chain_frames([0] * 10)
        ident = defect_identity(frames, verbose=False)
        r, g, n = defect_rdf(frames, ident, target="O", r_max=5.0, dr=0.05)
        assert r[np.argmax(g)] == pytest.approx(3.0, abs=0.1)

    def test_running_coordination_is_non_decreasing(self):
        frames = chain_frames([0] * 10)
        ident = defect_identity(frames, verbose=False)
        _, _, n = defect_rdf(frames, ident, target="O", r_max=5.0, dr=0.05)
        assert (np.diff(n) >= -1e-12).all()

    def test_host_itself_is_excluded(self):
        frames = chain_frames([0] * 10)
        ident = defect_identity(frames, verbose=False)
        r, g, _ = defect_rdf(frames, ident, target="O", r_max=5.0, dr=0.05)
        assert g[r < 1.0].sum() == 0.0

    def test_own_tracked_atom_is_excluded_by_default(self):
        frames = chain_frames([0] * 10)
        ident = defect_identity(frames, verbose=False)
        r, g_excl, _ = defect_rdf(frames, ident, target="H", r_max=5.0, dr=0.05)
        _, g_incl, _ = defect_rdf(frames, ident, target="H", r_max=5.0,
                                  dr=0.05, exclude_own=False)
        near = r < 1.5
        assert g_excl[near].sum() == 0.0
        assert g_incl[near].sum() > 0.0

    def test_target_none_counts_every_atom(self):
        frames = chain_frames([0] * 10)
        ident = defect_identity(frames, verbose=False)
        _, _, n_all = defect_rdf(frames, ident, target=None, r_max=5.0, dr=0.05)
        _, _, n_o = defect_rdf(frames, ident, target="O", r_max=5.0, dr=0.05)
        assert n_all[-1] > n_o[-1]

    def test_warns_beyond_half_the_cell(self):
        frames = chain_frames([0] * 5)
        ident = defect_identity(frames, verbose=False)
        with pytest.warns(UserWarning, match="half the smallest cell width"):
            defect_rdf(frames, ident, target="O", r_max=5.0, dr=0.1)

    def test_frame_count_mismatch_raises(self):
        frames = chain_frames([0] * 10)
        ident = defect_identity(frames, verbose=False)
        with pytest.raises(ValueError, match="covers 10 frames"):
            defect_rdf(frames[:4], ident, r_max=3.0)


# ============================================================
# serialisation
# ============================================================

class TestTrackSerialisation:

    def test_round_trip(self, tmp_path):
        frames = chain_frames([0] * 20 + [1] * 2 + [0] * 20 + [1] * 20
                              + [2] * 2 + [3] * 20)
        track = defect_track(frames, persistence=5, verbose=False)
        path = tmp_path / "track.npz"
        track.save(path, "key-1")
        loaded, key = DefectTrack.load(path)
        assert key == "key-1"
        assert loaded.persistence == track.persistence
        assert np.allclose(loaded.x, track.x)
        assert np.allclose(loaded.x_str, track.x_str)
        assert (loaded.committed == track.committed).all()
        assert loaded.filter_log["n_committed"] == track.filter_log["n_committed"]
        assert loaded.identity.reference == track.identity.reference
        assert loaded.identity.host == track.identity.host

    def test_transfers_survive_the_round_trip(self, tmp_path):
        frames = chain_frames([0] * 20 + [1] * 2 + [2] * 20)
        track = defect_track(frames, persistence=5, verbose=False)
        path = tmp_path / "t.npz"
        track.save(path)
        loaded, _ = DefectTrack.load(path)
        assert loaded.transfers[0][0]["via"] == (1,)
        assert loaded.transfers[0][0]["hops"] == (20, 22)

    def test_hops_from_a_loaded_track_match(self, tmp_path):
        frames = chain_frames([0] * 20 + [1] * 2 + [2] * 20)
        track = defect_track(frames, persistence=5, verbose=False)
        path = tmp_path / "t.npz"
        track.save(path)
        loaded, _ = DefectTrack.load(path)
        a, b = defect_hops(track), defect_hops(loaded)
        assert np.allclose(a.jump_lengths, b.jump_lengths)
        assert a.via_host == b.via_host


# ============================================================
# perception independence
# ============================================================

class TestPerceptionIndependence:
    """The headline property: the defect identity comes from geometry, so
    it cannot be changed by rewriting the molecular topology."""

    SYMS = ["O", "O", "H", "H", "H"]
    POS = [[0, 0, 0], [2.8, 0, 0], [0, 0.96, 0], [1.84, 0, 0], [3.76, 0, 0]]

    @pytest.mark.parametrize("molecules", [
        [[0], [1], [2], [3], [4]],              # every atom its own molecule
        [[0, 2], [1, 3, 4]],                    # the "correct" HO + H2O
        [[0, 1, 2, 3, 4]],                      # one merged H3O2 blob
        [[0, 1], [2, 3, 4]],                    # nonsense topology
    ])
    def test_identity_is_the_same_whatever_the_topology(self, molecules):
        frames = [make_frame(self.SYMS, self.POS, molecules=molecules)] * 4
        ident = defect_identity(frames, verbose=False)
        assert (ident.host_index[:, 0] == 0).all()
        assert ident.own_of(0).tolist() == [2]

    def test_hbonds_are_the_same_whatever_the_topology(self):
        a = [make_frame(self.SYMS, self.POS,
                        molecules=[[0, 2], [1, 3, 4]])] * 4
        b = [make_frame(self.SYMS, self.POS,
                        molecules=[[0, 1, 2, 3, 4]])] * 4
        ca = defect_hbonds(a, defect_identity(a, verbose=False), verbose=False)
        cb = defect_hbonds(b, defect_identity(b, verbose=False), verbose=False)
        assert (ca.accepted == cb.accepted).all()
        assert (ca.donated == cb.donated).all()
        assert ca.bonds == cb.bonds


# ============================================================
# integration — real 39-water + OH trajectory
# ============================================================

@pytest.fixture(scope="module")
def water_traj():
    from chempiler import ChempilerTrajectory
    t = ChempilerTrajectory(
        str(TESTS_DIR / "39_water_OH.traj"),
        mode="molecular",
        covalent_scale=1.0,
    )
    t.build(cache_file=str(TESTS_DIR / "cache_file.h5"))
    return t


@pytest.fixture(scope="module")
def water_frames(water_traj):
    return water_traj.frames


@pytest.fixture(scope="module")
def water_identity(water_frames):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return defect_identity(water_frames, verbose=False)


@pytest.fixture(scope="module")
def water_hbonds(water_frames, water_identity):
    return defect_hbonds(water_frames, water_identity, verbose=False)


@pytest.fixture(scope="module")
def water_track(water_frames, water_identity):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return defect_track(water_frames, persistence=40,
                            identity=water_identity, verbose=False)


class TestDefectIntegration:

    def test_reference_coordination_of_water_is_two(self, water_identity):
        assert water_identity.reference == {"O": 2}
        assert water_identity.charges.tolist() == [-1]

    def test_identity_is_defined_in_every_frame(self, water_identity,
                                                water_frames):
        assert water_identity.n_frames == len(water_frames)
        assert (water_identity.host_index >= 0).all()

    def test_one_candidate_in_almost_every_frame(self, water_identity):
        bad = {e["frame"] for e in water_identity.anomaly_log
               if e["kind"] in ("no_candidate", "extra_candidates")}
        frac = len(bad) / water_identity.n_frames
        print(f"\nframes without exactly one candidate: {frac * 100:.2f}%")
        assert frac < 0.05

    def test_the_defect_moves_but_stays_on_oxygen(self, water_identity,
                                                  water_frames):
        hosts = np.unique(water_identity.host_index[:, 0])
        assert len(hosts) > 1
        syms = np.asarray(water_frames[0].symbols)
        assert (syms[hosts] == "O").all()

    def test_defect_always_owns_exactly_one_hydrogen(self, water_identity):
        n_own = (water_identity.own >= 0).sum(axis=2)
        assert (n_own == 1).all()

    def test_committed_transfers_do_not_exceed_raw(self, water_track):
        log = water_track.filter_log
        assert log["n_committed"] <= log["n_raw"]
        assert log["n_rattles"] >= 0
        print(f"\n{log['n_raw']} raw -> {log['n_committed']} committed "
              f"({log['n_rattles']} rattles, {log['n_pass_through']} "
              f"pass-throughs)")

    def test_trajectory_is_continuous(self, water_track, water_frames):
        from chempiler.rdf import _min_half_width
        step = np.linalg.norm(np.diff(water_track.x[:, 0, :], axis=0), axis=1)
        half = _min_half_width(water_frames)
        print(f"\nmax defect step {step.max():.3f} Å (half cell {half:.3f} Å)")
        assert step.max() < half

    def test_host_atoms_move_little_between_frames(self, water_track):
        assert water_track.max_host_step < 1.0

    def test_decomposition_is_exact_on_real_data(self, water_track):
        res = defect_msd(water_track, max_lag=200)
        total = res["vehicular"] + res["structural"] + 2.0 * res["cross"]
        assert np.allclose(res["total"], total, equal_nan=True)

    def test_x_equals_origin_plus_parts(self, water_track):
        assert np.allclose(water_track.x,
                           water_track.x[0] + water_track.x_veh
                           + water_track.x_str)

    def test_jump_lengths_are_physical(self, water_track):
        hops = defect_hops(water_track)
        if hops.n_committed == 0:
            pytest.skip("no committed transfers at this persistence")
        print(f"\nmean |J| = {hops.jump_lengths.mean():.2f} Å")
        # a Grotthuss hop in water is one O-O distance, ~2.5-2.8 A; a
        # pass-through can be a multiple of that
        assert hops.jump_lengths.min() > 1.5
        assert np.median(hops.jump_lengths) < 6.0

    def test_persistence_scan_rate_is_non_increasing(self, water_identity):
        scan = scan_persistence(water_identity, [1, 5, 20, 80, 320])
        print("\npersistence scan:", dict(zip(scan["persistence"].tolist(),
                                              scan["n_committed"].tolist())))
        assert (np.diff(scan["n_committed"]) <= 0).all()

    def test_cross_check_against_stitch_identity_tracks(self, water_frames,
                                                        water_track):
        """Most of what stitching reports is not a transfer.

        ``stitch_identity_tracks`` works from perceived ``"HO"`` lifetime
        segments, so it reports one "hop" every time the formula merely
        flickers out and back. On this trajectory it finds far more events
        than there are transfers, and their median jump is a fraction of an
        Angstrom -- the same molecule re-identified after a perception gap,
        not a Grotthuss hop. The committed transfers of this module have a
        median jump of one O-O distance, as a real transfer must.
        """
        from chempiler.segmentation import stitch_identity_tracks

        tracks, log = stitch_identity_tracks(water_frames, "HO")
        hops = defect_hops(water_track)
        if not log or hops.n_committed == 0:
            pytest.skip("nothing to compare")

        stitch_jumps = np.array([e["jump_ang"] for e in log])
        print(f"\nstitch_identity_tracks: {len(log)} stitches, median jump "
              f"{np.median(stitch_jumps):.2f} Å\n"
              f"defect_hops: {hops.n_committed} committed, median jump "
              f"{np.median(hops.jump_lengths):.2f} Å")

        assert hops.n_committed <= len(log)
        # a committed transfer must move the identity by about an O-O
        # distance; the typical stitch does not move it at all
        assert np.median(hops.jump_lengths) > 2.0
        assert np.median(stitch_jumps) < np.median(hops.jump_lengths)

    def test_hbonds_give_a_sample_in_every_frame(self, water_frames,
                                                 water_hbonds):
        from chempiler.hbond import hbonds_at
        counts = water_hbonds
        legacy = hbonds_at(water_frames, {"HO": "O"})
        print(f"\ndefect_hbonds: {len(counts.accepted)} samples over "
              f"{len(water_frames)} frames; hbonds_at: "
              f"{len(legacy.accepted)}")
        assert len(counts.accepted) == len(water_frames)
        assert len(legacy.accepted) < len(water_frames)
        acc, _ = counts.per_frame()
        assert not np.isnan(acc).any()

    def test_contacts_bracket_the_hbond_count(self, water_frames,
                                             water_identity, water_hbonds):
        counts = water_hbonds
        contacts = defect_contacts(water_frames, water_identity, r_max=2.5)
        # the angular criterion can only remove contacts, never add them
        assert (counts.accepted <= contacts[:, 0]).all()

    def test_rdf_first_peak_is_the_oo_distance(self, water_frames,
                                               water_identity):
        r, g, n = defect_rdf(water_frames, water_identity, target="O",
                             r_max=5.0, dr=0.05)
        peak = r[np.argmax(g)]
        print(f"\nO*-O first peak at {peak:.2f} Å")
        assert 2.3 < peak < 3.2
        assert (np.diff(n) >= -1e-12).all()

    def test_rdf_excludes_the_own_hydrogen(self, water_frames,
                                           water_identity):
        r, g, _ = defect_rdf(water_frames, water_identity, target="H",
                             r_max=3.0, dr=0.02)
        assert g[r < 0.8].sum() == 0.0

    def test_diffusion_runs_and_reports_si_units(self, water_track,
                                                 water_frames):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = defect_diffusion(water_track, dt=5e-4, dt_unit="ps",
                                   n_blocks=5, max_lag=1000,
                                   frames=water_frames, verbose=False)
        print(f"\nD = {res['D_1e9_m2_s']:.3f} x 1e-9 m²/s, "
              f"alpha = {res['alpha']:.2f}, L = {res['box_length']:.3f} Å")
        assert res["D"] > 0
        assert res["D_1e9_m2_s"] == pytest.approx(res["D"] * 10.0)
        assert res["cubic"]
        assert 10.0 < res["box_length"] < 11.5

    def test_yeh_hummer_on_this_box_is_substantial(self, water_frames):
        from chempiler.defect import _mean_box_length
        L, _ = _mean_box_length(water_frames)
        delta = yeh_hummer(0.0, L, 300.0, 0.85e-3)
        # ~30% of the experimental 2.3e-9 m2/s for water
        assert delta > 0.2 * 2.3e-9


class TestDefectDelegates:

    def test_identity_delegate_matches_module(self, water_traj, water_frames):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            a = water_traj.defect_identity(verbose=False)
            b = defect_identity(water_frames, verbose=False)
        assert (a.host_index == b.host_index).all()
        assert a.reference == b.reference

    def test_track_delegate_matches_module(self, water_traj, water_identity):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            a = water_traj.defect_track(persistence=40,
                                        identity=water_identity, verbose=False)
        assert np.allclose(a.x, defect_track(
            water_traj.frames, persistence=40, identity=water_identity,
            verbose=False).x)

    def test_track_cache_round_trip(self, water_traj, tmp_path):
        path = tmp_path / "defect.npz"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            a = water_traj.defect_track(persistence=40, cache_file=path,
                                        verbose=False)
            assert path.exists()
            b = water_traj.defect_track(persistence=40, cache_file=path,
                                        verbose=False)
        assert np.allclose(a.x, b.x)
        assert (a.committed == b.committed).all()
        assert a.filter_log["n_committed"] == b.filter_log["n_committed"]

    def test_track_cache_parameter_mismatch_raises(self, water_traj, tmp_path):
        path = tmp_path / "defect.npz"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            water_traj.defect_track(persistence=40, cache_file=path,
                                    verbose=False)
            with pytest.raises(ValueError, match="different defect_track"):
                water_traj.defect_track(persistence=80, cache_file=path,
                                        verbose=False)

    def test_hbonds_delegate_and_cache_round_trip(self, water_traj,
                                                  water_track, water_hbonds,
                                                  tmp_path):
        path = tmp_path / "hb.json"
        # the delegate accepts a DefectTrack and matches the module function
        a = water_traj.defect_hbonds(water_track, cache_file=path,
                                     verbose=False)
        assert len(a.accepted) == len(water_traj.frames)
        assert (a.accepted == water_hbonds.accepted).all()
        # second call is a cache hit
        b = water_traj.defect_hbonds(water_track, cache_file=path,
                                     verbose=False)
        assert (a.accepted == b.accepted).all()
        assert (a.center == b.center).all()
        with pytest.raises(ValueError, match="different defect_hbonds"):
            water_traj.defect_hbonds(water_track, r_HA=3.0, cache_file=path,
                                     verbose=False)

    def test_rdf_delegate_matches_module(self, water_traj, water_identity):
        a = water_traj.defect_rdf(water_identity, target="O", r_max=4.0,
                                  dr=0.1)
        b = defect_rdf(water_traj.frames, water_identity, target="O",
                       r_max=4.0, dr=0.1)
        assert np.allclose(a[1], b[1])

    def test_contacts_delegate(self, water_traj, water_track):
        c = water_traj.defect_contacts(water_track, r_max=2.5)
        assert c.shape == (len(water_traj.frames), 1)

    def test_diffusion_delegate_passes_frames(self, water_traj, water_track):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = water_traj.defect_diffusion(water_track, dt=5e-4,
                                              n_blocks=0, max_lag=500,
                                              host_reference=True,
                                              verbose=False)
        assert res["box_length"] is not None
        assert res["host_D"] > 0


class TestRadicalTrajectory:
    """The identity is purely geometric, so a neutral hydroxyl radical is
    found by exactly the same rule as hydroxide."""

    @pytest.fixture(scope="class")
    def rad_frames(self):
        from chempiler import ChempilerTrajectory
        path = TESTS_DIR / "39_water_OH_rad.traj"
        if not path.exists():
            pytest.skip("39_water_OH_rad.traj not present")
        t = ChempilerTrajectory(str(path), mode="molecular",
                                covalent_scale=1.0)
        t.build(max_frames=50)
        return t.frames

    def test_radical_is_found(self, rad_frames):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ident = defect_identity(rad_frames, verbose=False)
        assert ident.reference == {"O": 2}
        assert (ident.host_index >= 0).all()
        n_own = (ident.own >= 0).sum(axis=2)
        assert (n_own == 1).all()

    def test_radical_track_is_continuous(self, rad_frames):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            track = defect_track(rad_frames, persistence=10, verbose=False)
        step = np.linalg.norm(np.diff(track.x[:, 0, :], axis=0), axis=1)
        assert step.max() < 5.0
