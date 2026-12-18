"""
Tests for host_exchange, hop_species_distances, and the state_engine caches.

``host_exchange`` is the defect-free counterpart of ``defect_track``: the
same commitment filter (``commit_identity``) applied to every tracked
atom's nearest-host series instead of to one defect's identity. These
tests pin that behaviour and, in ``TestFilterCoherence``, that the two
entry points agree where they must.

Unit tests use minimal synthetic Frames so they run without the
trajectory files. Integration tests load the real 39-water trajectory.
"""

import numpy as np
import pytest
from pathlib import Path
from ase import Atoms

from chempiler.frame import Frame
from chempiler.defect import (
    host_exchange, hop_species_distances, defect_identity, defect_track,
)

TESTS_DIR = Path(__file__).parent


# ============================================================
# helpers
# ============================================================

def make_frame(symbols, positions, cell=(100.0, 100.0, 100.0), pbc=False,
               molecules=None):
    atoms = Atoms(symbols=symbols, positions=positions, cell=cell, pbc=pbc)
    if molecules is None:
        molecules = [[i] for i in range(len(symbols))]
    frame = Frame(atoms=atoms, molecules=molecules)
    frame.build()
    return frame


def traj(*frames_data, cell=(100.0, 100.0, 100.0), pbc=False):
    """Build a list of frames from (symbols, positions) pairs."""
    return [make_frame(s, p, cell=cell, pbc=pbc) for s, p in frames_data]


def hold(symbols, positions, n):
    """The same (symbols, positions) pair repeated *n* times."""
    return [(symbols, positions)] * n


O2H = ["O", "O", "H"]
NEAR_0 = [[0.0, 0.0, 0.0], [5.0, 0.0, 0.0], [0.9, 0.0, 0.0]]
NEAR_1 = [[0.0, 0.0, 0.0], [5.0, 0.0, 0.0], [4.9, 0.0, 0.0]]


# ============================================================
# host_exchange — unit tests
# ============================================================

class TestHostExchange:

    def test_no_hops_in_a_stable_system(self):
        frames = traj(*hold(O2H, NEAR_0, 6))
        ex = host_exchange(frames, persistence=1, verbose=False)
        assert ex.n_raw == 0
        assert ex.n_committed == 0
        assert len(ex.committed_frames) == 0

    def test_single_hop_detected_with_hosts(self):
        frames = traj(*(hold(O2H, NEAR_0, 3) + hold(O2H, NEAR_1, 3)))
        ex = host_exchange(frames, persistence=1, verbose=False)
        assert ex.n_committed == 1
        assert ex.from_host[0] == 0
        assert ex.to_host[0] == 1
        assert ex.atom[0] == 2          # the H is atom index 2

    def test_hop_frame_index_is_the_dwell_boundary(self):
        frames = traj(*(hold(O2H, NEAR_0, 3) + hold(O2H, NEAR_1, 3)))
        ex = host_exchange(frames, persistence=1, verbose=False)
        # the first frame on the new host, not the frame it was confirmed
        assert ex.committed_frames[0] == 3

    def test_jump_length_is_the_host_host_distance(self):
        frames = traj(*(hold(O2H, NEAR_0, 3) + hold(O2H, NEAR_1, 3)))
        ex = host_exchange(frames, persistence=1, verbose=False)
        assert ex.jump_lengths[0] == pytest.approx(5.0)

    def test_persistence_suppresses_a_rattle(self):
        frames = traj(*(hold(O2H, NEAR_0, 5) + hold(O2H, NEAR_1, 1)
                        + hold(O2H, NEAR_0, 5)))
        ex = host_exchange(frames, persistence=3, verbose=False)
        assert ex.n_raw == 2
        assert ex.n_rattles == 1
        assert ex.n_committed == 0

    def test_persistence_1_counts_the_rattle(self):
        frames = traj(*(hold(O2H, NEAR_0, 5) + hold(O2H, NEAR_1, 1)
                        + hold(O2H, NEAR_0, 5)))
        ex = host_exchange(frames, persistence=1, verbose=False)
        assert ex.n_committed == 2
        assert ex.back_transfer_fraction == pytest.approx(1.0)

    def test_pass_through_is_recorded_as_via(self):
        o3h = ["O", "O", "O", "H"]
        at = lambda x: [[0., 0., 0.], [5., 0., 0.], [10., 0., 0.], [x, 0., 0.]]
        frames = traj(*(hold(o3h, at(0.9), 5) + hold(o3h, at(4.9), 1)
                        + hold(o3h, at(9.9), 5)))
        ex = host_exchange(frames, persistence=3, verbose=False)
        assert ex.n_pass_through == 1
        assert ex.n_committed == 1
        assert ex.from_host[0] == 0 and ex.to_host[0] == 2
        assert ex.via_host[0] == (1,)

    def test_only_the_hopping_atom_is_reported(self):
        syms = ["O", "O", "H", "H"]
        a = [[0., 0., 0.], [5., 0., 0.], [0.9, 0., 0.], [4.2, 0., 0.]]
        b = [[0., 0., 0.], [5., 0., 0.], [4.9, 0., 0.], [4.2, 0., 0.]]
        frames = traj(*(hold(syms, a, 3) + hold(syms, b, 3)))
        ex = host_exchange(frames, persistence=1, verbose=False)
        assert ex.n_committed == 1
        assert ex.atom[0] == 2

    def test_general_species_li_between_n(self):
        syms = ["N", "N", "Li"]
        a = [[0., 0., 0.], [5., 0., 0.], [0.9, 0., 0.]]
        b = [[0., 0., 0.], [5., 0., 0.], [4.9, 0., 0.]]
        frames = traj(*(hold(syms, a, 3) + hold(syms, b, 3)))
        ex = host_exchange(frames, tracked="Li", host="N", persistence=1,
                           verbose=False)
        assert ex.n_committed == 1

    def test_cutoff_makes_unassigned_its_own_state(self):
        syms = ["O", "H"]
        near = [[0., 0., 0.], [0.9, 0., 0.]]
        far = [[0., 0., 0.], [2.0, 0., 0.]]
        frames = traj(*(hold(syms, near, 3) + hold(syms, far, 3)
                        + hold(syms, near, 3)))
        ex = host_exchange(frames, persistence=1, cutoff=1.25, verbose=False)
        assert ex.n_committed == 2
        assert ex.to_host[0] == -1      # left the host
        assert ex.from_host[1] == -1    # came back
        assert np.isnan(ex.jump_lengths[0])

    def test_committed_shape_and_atom_index(self):
        frames = traj(*hold(O2H, NEAR_0, 4))
        ex = host_exchange(frames, persistence=1, verbose=False)
        assert ex.committed.shape == (4, 1)
        assert ex.n_frames == 4 and ex.n_tracked == 1
        assert ex.atom_index.tolist() == [2]

    def test_rate_scales_with_dt(self):
        frames = traj(*(hold(O2H, NEAR_0, 5) + hold(O2H, NEAR_1, 5)))
        a = host_exchange(frames, persistence=1, verbose=False).rate
        b = host_exchange(frames, persistence=1, dt=0.5, verbose=False).rate
        assert b == pytest.approx(a / 0.5)

    def test_tau_commit_equals_frames(self):
        frames = traj(*(hold(O2H, NEAR_0, 5) + hold(O2H, NEAR_1, 1)
                        + hold(O2H, NEAR_0, 5)))
        a = host_exchange(frames, persistence=4, verbose=False)
        b = host_exchange(frames, tau_commit=0.02, dt=0.005, verbose=False)
        assert a.n_committed == b.n_committed
        assert b.persistence == 4

    def test_commitment_criterion_is_required(self):
        frames = traj(*hold(O2H, NEAR_0, 3))
        with pytest.raises(ValueError, match="commitment criterion"):
            host_exchange(frames, verbose=False)

    def test_missing_species_raises(self):
        frames = traj(*hold(["O", "O"], [[0., 0., 0.], [5., 0., 0.]], 3))
        with pytest.raises(ValueError, match="tracked element"):
            host_exchange(frames, persistence=1, verbose=False)

    def test_summary_is_a_string(self):
        frames = traj(*(hold(O2H, NEAR_0, 3) + hold(O2H, NEAR_1, 3)))
        ex = host_exchange(frames, persistence=1, verbose=False)
        assert "committed" in ex.summary()


class TestHostExchangeCache:

    def _frames(self):
        return traj(*(hold(O2H, NEAR_0, 5) + hold(O2H, NEAR_1, 5)))

    def test_round_trip(self, tmp_path):
        cache = tmp_path / "ex.npz"
        a = host_exchange(self._frames(), persistence=2, cache_file=cache,
                          verbose=False)
        assert cache.exists()
        b = host_exchange(self._frames(), persistence=2, cache_file=cache,
                          verbose=False)
        assert a.n_committed == b.n_committed
        np.testing.assert_array_equal(a.committed, b.committed)
        np.testing.assert_array_equal(a.from_host, b.from_host)
        np.testing.assert_allclose(a.jump_lengths, b.jump_lengths)
        assert a.via_host == b.via_host
        assert a.persistence == b.persistence

    def test_different_parameters_raise(self, tmp_path):
        cache = tmp_path / "ex.npz"
        host_exchange(self._frames(), persistence=2, cache_file=cache,
                      verbose=False)
        with pytest.raises(ValueError, match="different host_exchange"):
            host_exchange(self._frames(), persistence=4, cache_file=cache,
                          verbose=False)

    def test_cache_from_another_trajectory_raises(self, tmp_path):
        cache = tmp_path / "ex.npz"
        host_exchange(self._frames(), persistence=2, cache_file=cache,
                      verbose=False)
        with pytest.raises(ValueError, match="different host_exchange"):
            host_exchange(self._frames()[:6], persistence=2, cache_file=cache,
                          verbose=False)


# ============================================================
# one filter, two scopes
# ============================================================

class TestFilterCoherence:
    """The defect path and the per-atom path share ``commit_identity``,
    so where they look at the same event they must agree."""

    def _frames(self):
        """A hydroxide whose proton the neighbouring water hands over."""
        syms = ["O", "O", "H", "H", "H"]

        def at(x):
            return [[0., 0., 0.], [5., 0., 0.],
                    [0.9, 0.5, 0.], [4.1, 0., 0.], [x, 0., 0.]]
        return traj(*(hold(syms, at(1.0), 6) + hold(syms, at(4.0), 6)))

    def test_raw_transfer_counts_agree(self):
        frames = self._frames()
        ident = defect_identity(frames, verbose=False)
        track = defect_track(frames, persistence=1, identity=ident,
                             verbose=False)
        ex = host_exchange(frames, persistence=1, verbose=False)
        # the only nearest-host change in the system is the shared proton
        assert ex.n_raw == track.filter_log["n_raw"]

    def test_both_refuse_a_missing_commitment_criterion(self):
        frames = self._frames()
        with pytest.raises(ValueError, match="commitment criterion"):
            host_exchange(frames, verbose=False)
        with pytest.raises(ValueError, match="commitment criterion"):
            defect_track(frames, verbose=False)


# ============================================================
# hop_species_distances
# ============================================================

class TestHopSpeciesDistances:

    def _frames_with_ho(self):
        """O0/O1 share a proton; a spectator HO molecule sits at x=20."""
        syms = ["O", "O", "H", "H", "H", "O", "H"]

        def at(x):
            return [[0., 0., 0.], [5., 0., 0.],
                    [0.9, 0.5, 0.], [4.1, 0., 0.], [x, 0., 0.],
                    [20., 0., 0.], [20.9, 0., 0.]]
        mols = [[0, 2], [1, 3, 4], [5, 6]]
        return [make_frame(syms, at(x), molecules=mols)
                for x in [1.0] * 4 + [4.0] * 4]

    def test_measures_distance_to_the_formula(self):
        frames = self._frames_with_ho()
        ex = host_exchange(frames, persistence=1, verbose=False)
        d = hop_species_distances(frames, ex, formula="HO")
        assert d["n_measured"] == d["n_hops_total"] == 1
        assert d["distances"][0] > 0
        assert d["mean"] == pytest.approx(d["distances"][0])

    def test_absent_formula_measures_nothing(self):
        frames = self._frames_with_ho()
        ex = host_exchange(frames, persistence=1, verbose=False)
        d = hop_species_distances(frames, ex, formula="He")
        assert d["n_measured"] == 0
        assert np.isnan(d["mean"])
        assert d["n_hops_total"] == 1

    def test_reference_from_and_to_differ(self):
        frames = self._frames_with_ho()
        ex = host_exchange(frames, persistence=1, verbose=False)
        a = hop_species_distances(frames, ex, formula="HO", reference="from")
        b = hop_species_distances(frames, ex, formula="HO", reference="to")
        assert a["distances"][0] != b["distances"][0]

    def test_invalid_reference_raises(self):
        frames = self._frames_with_ho()
        ex = host_exchange(frames, persistence=1, verbose=False)
        with pytest.raises(ValueError, match="must be 'tracked'"):
            hop_species_distances(frames, ex, formula="HO", reference="nope")

    def test_tracked_reference_rejected_for_defect_hops(self):
        from chempiler.defect import defect_hops
        # O0 carries one H, O1 carries two: with reference=2, O0 is the
        # only charge=-1 defect, so the identity is unambiguous.
        syms = ["O", "O", "H", "H", "H"]

        def at(x):
            return [[0., 0., 0.], [5., 0., 0.],
                    [0.9, 0.5, 0.], [4.1, 0., 0.], [x, 0., 0.]]
        frames = traj(*(hold(syms, at(1.0), 4) + hold(syms, at(4.0), 4)))
        track = defect_track(frames, persistence=1, reference=2,
                             verbose=False)
        hops = defect_hops(track)
        with pytest.raises(ValueError, match="needs a HostExchange"):
            hop_species_distances(frames, hops, reference="tracked")


# ============================================================
# integration — real 39-water trajectory
# ============================================================

@pytest.fixture(scope="module")
def water_frames():
    from chempiler import ChempilerTrajectory
    t = ChempilerTrajectory(
        str(TESTS_DIR / "39_water_OH.traj"),
        mode="molecular",
        covalent_scale=1.0,
    )
    t.build(cache_file=str(TESTS_DIR / "cache_file.h5"))
    return t.frames


class TestHostExchangeIntegration:

    def test_hosts_and_atoms_have_the_right_elements(self, water_frames):
        symbols = water_frames[0].symbols
        o_idx = {i for i, s in enumerate(symbols) if s == "O"}
        h_idx = {i for i, s in enumerate(symbols) if s == "H"}
        ex = host_exchange(water_frames, persistence=20, verbose=False)
        assert set(ex.atom.tolist()) <= h_idx
        assert set(ex.from_host.tolist()) <= o_idx
        assert set(ex.to_host.tolist()) <= o_idx

    def test_from_and_to_always_differ(self, water_frames):
        ex = host_exchange(water_frames, persistence=20, verbose=False)
        assert (ex.from_host != ex.to_host).all()

    def test_frame_indices_in_range(self, water_frames):
        ex = host_exchange(water_frames, persistence=20, verbose=False)
        assert ((ex.committed_frames >= 0)
                & (ex.committed_frames < len(water_frames))).all()

    def test_persistence_reduces_committed_transfers(self, water_frames):
        a = host_exchange(water_frames, persistence=1, verbose=False)
        b = host_exchange(water_frames, persistence=20, verbose=False)
        assert b.n_committed <= a.n_committed
        assert a.n_raw == b.n_raw          # the filter never invents raw hops

    def test_jumps_are_one_host_host_distance(self, water_frames):
        """The tell for a real transfer: ~2.5-2.8 Å for O-O in water, not
        the sub-Ångström 'hops' a perception-based method reports."""
        ex = host_exchange(water_frames, persistence=20, verbose=False)
        assert np.nanmedian(ex.jump_lengths) == pytest.approx(2.5, abs=0.4)


# ============================================================
# state_engine caches (molecule-level trackers, unchanged)
# ============================================================

class TestStateEngineCache:

    def _frames(self):
        """One H moving from O0 to O1 between frame 1 and frame 2."""
        return traj(
            (["O", "O", "H"], [[0., 0., 0.], [3., 0., 0.], [0.9, 0., 0.]]),
            (["O", "O", "H"], [[0., 0., 0.], [3., 0., 0.], [0.9, 0., 0.]]),
            (["O", "O", "H"], [[0., 0., 0.], [3., 0., 0.], [2.1, 0., 0.]]),
            (["O", "O", "H"], [[0., 0., 0.], [3., 0., 0.], [2.1, 0., 0.]]),
        )

    def test_coordination_dynamics_round_trip(self, tmp_path):
        from chempiler.state_engine import coordination_dynamics
        frames = self._frames()
        cache = tmp_path / "coord.json"
        result = coordination_dynamics(frames, cache_file=cache)
        loaded = coordination_dynamics(frames, cache_file=cache)
        assert loaded["mode"] == result["mode"]
        assert loaded["transitions"] == result["transitions"]
        np.testing.assert_array_equal(loaded["residence_times"],
                                      result["residence_times"])

    def test_ligand_exchange_round_trip(self, tmp_path):
        from chempiler.state_engine import ligand_exchange
        frames = self._frames()
        cache = tmp_path / "lig.json"
        result = ligand_exchange(frames, cache_file=cache)
        loaded = ligand_exchange(frames, cache_file=cache)
        assert loaded["transitions"] == result["transitions"]
        assert loaded["n_transitions"] == result["n_transitions"]

    def test_ligand_exchange_different_formulas_raise(self, tmp_path):
        from chempiler.state_engine import ligand_exchange
        frames = self._frames()
        cache = tmp_path / "lig.json"
        ligand_exchange(frames, cache_file=cache)
        with pytest.raises(ValueError, match="different ligand_exchange"):
            ligand_exchange(frames, formulas=["H2O"], cache_file=cache)


class TestLegacyHopPathRemoved:
    """The causal-debounce implementation is gone: one filter only.

    It recorded transitions at the confirmation frame rather than the
    dwell boundary, so its hop times were late by ``persistence - 1``
    frames, and it could not represent a pass-through.
    """

    def test_tracker_module_is_gone(self):
        with pytest.raises(ImportError):
            import chempiler.core.tracker        # noqa: F401

    def test_state_field_module_is_gone(self):
        with pytest.raises(ImportError):
            import chempiler.core.state_field    # noqa: F401

    def test_atom_hop_is_gone(self):
        import chempiler.state_engine as se
        assert not hasattr(se, "atom_hop")
        assert not hasattr(se, "hop_species_distances")
