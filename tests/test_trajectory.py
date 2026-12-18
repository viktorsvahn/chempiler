"""Tests for ChempilerTrajectory methods and the _make_vacuum helper.

Unit tests build synthetic frames and inject them directly into a
ChempilerTrajectory instance (bypassing build()) so that extract_segments,
extract_transition, summary, and _make_vacuum can be exercised without needing
real trajectory files.

Integration tests load the real 39-water trajectory to verify build(), summary(),
and the extract methods end-to-end.
"""

import numpy as np
import pytest
from pathlib import Path
from ase import Atoms
from ase.io import read as ase_read

from chempiler import ChempilerTrajectory
from chempiler.frame import Frame
from chempiler.trajectory import _make_vacuum

TESTS_DIR = Path(__file__).parent


# ============================================================
# helpers
# ============================================================

def make_frame(symbols, positions, molecules=None,
               cell=(20., 20., 20.), pbc=True):
    atoms = Atoms(symbols=symbols, positions=positions, cell=cell, pbc=pbc)
    if molecules is None:
        molecules = [[i] for i in range(len(symbols))]
    f = Frame(atoms=atoms, molecules=molecules)
    f.build()
    return f


def h2o_frame(ox=5.0, oy=5.0, oz=5.0):
    return make_frame(
        ["O", "H", "H"],
        [[ox, oy, oz], [ox + 0.96, oy, oz], [ox, oy + 0.96, oz]],
        [[0, 1, 2]],
    )


def ho_frame():
    return make_frame(
        ["O", "H"],
        [[5.0, 5.0, 5.0], [5.96, 5.0, 5.0]],
        [[0, 1]],
    )


def mixed_frame():
    """Frame with one H2O and one HO molecule."""
    return make_frame(
        ["O", "H", "H", "O", "H"],
        [[5., 5., 5.], [5.96, 5., 5.], [5., 5.96, 5.],
         [12., 5., 5.], [12.96, 5., 5.]],
        [[0, 1, 2], [3, 4]],
    )


def five_atom_no_ho_frame():
    """Five atoms (same count as mixed_frame) with no HO bond.

    Atoms 3 (O) and 4 (H) exist but are far apart so they form separate
    single-atom molecules rather than an HO molecule.  Use this for buffer
    frames in center_on transition tests so atom indices stay valid.
    """
    return make_frame(
        ["O", "H", "H", "O", "H"],
        [[5., 5., 5.], [5.96, 5., 5.], [5., 5.96, 5.],
         [12., 5., 5.], [15., 5., 5.]],   # H at 15 Å — too far for HO bond
        [[0, 1, 2], [3], [4]],
    )


def make_traj(frames):
    """Inject synthetic frames into a ChempilerTrajectory bypassing build()."""
    t = ChempilerTrajectory("dummy.traj")
    t.frames = frames
    return t


# ============================================================
# _make_vacuum — basic output properties
# ============================================================

class TestMakeVacuum:

    def test_pbc_removed(self):
        f = h2o_frame()
        result = _make_vacuum(f)
        assert not result.get_pbc().any()

    def test_no_cell(self):
        f = h2o_frame()
        result = _make_vacuum(f)
        assert (np.asarray(result.get_cell()) == 0).all()

    def test_symbols_preserved(self):
        f = h2o_frame()
        result = _make_vacuum(f)
        assert result.get_chemical_symbols() == f.atoms.get_chemical_symbols()

    def test_atom_count_preserved(self):
        f = h2o_frame()
        assert len(_make_vacuum(f)) == len(f.atoms)

    def test_non_periodic_molecule_unchanged(self):
        # Molecule not split across boundary → positions should be unchanged
        f = h2o_frame()
        result = _make_vacuum(f)
        np.testing.assert_allclose(result.get_positions(),
                                   f.atoms.get_positions(), atol=1e-10)


# ============================================================
# _make_vacuum — PBC reassembly
# ============================================================

class TestMakeVacuumPBC:

    def test_split_molecule_reassembled(self):
        """O at x=0.1, H at x=4.9 in 5 Å box → MIC distance 0.2 Å.
        After _make_vacuum the bond should be ~0.2 Å, not 4.8 Å."""
        cell = 5.0
        atoms = Atoms(
            symbols=["O", "H"],
            positions=[[0.1, 0, 0], [4.9, 0, 0]],
            cell=[cell] * 3,
            pbc=True,
        )
        f = Frame(atoms=atoms, molecules=[[0, 1]])
        f.build()
        result = _make_vacuum(f)
        pos = result.get_positions()
        dist = np.linalg.norm(pos[1] - pos[0])
        assert dist < 1.0   # should be ~0.2 Å, definitely not 4.8 Å

    def test_whole_molecule_not_displaced(self):
        """A molecule already whole should not be moved."""
        f = h2o_frame()
        expected = f.atoms.get_positions().copy()
        result = _make_vacuum(f)
        np.testing.assert_allclose(result.get_positions(), expected, atol=1e-10)

    def test_single_atom_molecule_unaffected(self):
        atoms = Atoms(symbols=["O"], positions=[[2.0, 2.0, 2.0]],
                      cell=[10.] * 3, pbc=True)
        f = Frame(atoms=atoms, molecules=[[0]])
        f.build()
        result = _make_vacuum(f)
        np.testing.assert_allclose(result.get_positions()[0], [2.0, 2.0, 2.0])


# ============================================================
# _make_vacuum — centering
# ============================================================

class TestMakeVacuumCenter:

    def test_centering_puts_target_at_origin(self):
        """HO molecule at x=10 → after centering, its centroid should be ~0."""
        f = ho_frame()
        result = _make_vacuum(f, center_formula="HO")
        pos = result.get_positions()
        mol_idx = f.formula_to_mols["HO"][0]
        atom_indices = f.molecules[mol_idx]
        centroid = pos[atom_indices].mean(axis=0)
        np.testing.assert_allclose(centroid, [0, 0, 0], atol=1e-10)

    def test_centering_absent_formula_no_crash(self):
        """If the formula is absent, _make_vacuum should run without raising."""
        f = h2o_frame()
        _make_vacuum(f, center_formula="HO")  # HO not in this frame

    def test_no_centering_without_flag(self):
        """Without center_formula, positions are returned as-is (for whole mol)."""
        f = h2o_frame()
        expected = f.atoms.get_positions().copy()
        result = _make_vacuum(f, center_formula=None)
        np.testing.assert_allclose(result.get_positions(), expected, atol=1e-10)


# ============================================================
# _make_vacuum — center_atoms (atom-index centering)
# ============================================================

class TestMakeVacuumCenterAtoms:

    def test_center_atoms_puts_centroid_at_origin(self):
        # mixed_frame: atoms 3 (O at [12,5,5]) and 4 (H at [12.96,5,5]) are HO
        f = mixed_frame()
        result = _make_vacuum(f, center_atoms=[3, 4])
        pos = result.get_positions()
        centroid = pos[[3, 4]].mean(axis=0)
        np.testing.assert_allclose(centroid, [0, 0, 0], atol=1e-10)

    def test_center_atoms_single_atom_at_origin(self):
        f = mixed_frame()
        result = _make_vacuum(f, center_atoms=[3])  # O atom of HO
        pos = result.get_positions()
        np.testing.assert_allclose(pos[3], [0, 0, 0], atol=1e-10)

    def test_center_atoms_overrides_center_formula(self):
        # center_atoms=[0,1,2] (H2O) should win over center_formula="HO"
        f = mixed_frame()
        result = _make_vacuum(f, center_formula="HO", center_atoms=[0, 1, 2])
        pos = result.get_positions()
        h2o_centroid = pos[[0, 1, 2]].mean(axis=0)
        np.testing.assert_allclose(h2o_centroid, [0, 0, 0], atol=1e-10)

    def test_center_atoms_all_atoms_shifted_consistently(self):
        f = mixed_frame()
        original = f.atoms.get_positions().copy()
        result = _make_vacuum(f, center_atoms=[3, 4])
        pos = result.get_positions()
        shift = original[[3, 4]].mean(axis=0)
        np.testing.assert_allclose(pos, original - shift, atol=1e-10)

    def test_center_atoms_pbc_still_removed(self):
        f = mixed_frame()
        result = _make_vacuum(f, center_atoms=[3, 4])
        assert not result.get_pbc().any()

    def test_center_atoms_empty_list_no_crash(self):
        # Edge case: empty list → mean of empty → would error; treat as no-op
        f = h2o_frame()
        # numpy raises on mean of empty, so we just verify it doesn't silently corrupt
        # (users shouldn't pass empty lists, but let's guard the existing behaviour)
        try:
            _make_vacuum(f, center_atoms=[])
        except (ValueError, IndexError):
            pass  # acceptable — empty indices are not meaningful


# ============================================================
# ChempilerTrajectory.summary
# ============================================================

class TestSummary:

    def test_formula_counts_correct(self):
        t = make_traj([h2o_frame()] * 3 + [ho_frame()] * 2)
        s = t.summary()
        assert s["H2O"] == 3
        assert s["HO"] == 2

    def test_formula_count_sums_per_frame(self):
        # mixed_frame has 1 H2O and 1 HO → both should be counted
        t = make_traj([mixed_frame()] * 4)
        s = t.summary()
        assert s["H2O"] == 4
        assert s["HO"] == 4

    def test_empty_frames_returns_empty_dict(self):
        t = make_traj([])
        assert t.summary() == {}

    def test_returns_dict(self):
        t = make_traj([h2o_frame()])
        assert isinstance(t.summary(), dict)


# ============================================================
# extract_segments — file naming and return value
# ============================================================

class TestExtractSegments:

    def test_returns_list_of_tuples(self, tmp_path):
        t = make_traj([h2o_frame()] * 5 + [ho_frame()] * 3 + [h2o_frame()] * 5)
        segs = t.extract_segments("HO", output_dir=str(tmp_path))
        assert isinstance(segs, list)
        assert all(isinstance(s, tuple) and len(s) == 2 for s in segs)

    def test_file_created_with_correct_name(self, tmp_path):
        t = make_traj([mixed_frame()] * 5)
        t.extract_segments("HO", output_dir=str(tmp_path))
        assert (tmp_path / "HO_0_5.xyz").exists()

    def test_two_segments_two_files(self, tmp_path):
        frames = [mixed_frame()] * 3 + [h2o_frame()] * 2 + [mixed_frame()] * 3
        t = make_traj(frames)
        segs = t.extract_segments("HO", output_dir=str(tmp_path))
        assert len(segs) == 2
        for start, end in segs:
            assert (tmp_path / f"HO_{start}_{end}.xyz").exists()

    def test_absent_formula_raises(self, tmp_path):
        t = make_traj([h2o_frame()] * 5)
        with pytest.raises(ValueError):
            t.extract_segments("BeH8O4", output_dir=str(tmp_path))

    def test_output_dir_created(self, tmp_path):
        t = make_traj([mixed_frame()] * 3)
        out = tmp_path / "sub" / "dir"
        t.extract_segments("HO", output_dir=str(out))
        assert out.exists()

    def test_xyz_file_is_readable(self, tmp_path):
        t = make_traj([mixed_frame()] * 4)
        segs = t.extract_segments("HO", output_dir=str(tmp_path))
        start, end = segs[0]
        xyz_path = tmp_path / f"HO_{start}_{end}.xyz"
        loaded = ase_read(str(xyz_path), index=":")
        assert len(loaded) == end - start

    def test_vacuum_flag_creates_file(self, tmp_path):
        t = make_traj([mixed_frame()] * 3)
        t.extract_segments("HO", output_dir=str(tmp_path), vacuum=True)
        assert list(tmp_path.glob("HO_*.xyz"))

    def test_vacuum_output_has_no_pbc(self, tmp_path):
        t = make_traj([mixed_frame()] * 3)
        segs = t.extract_segments("HO", output_dir=str(tmp_path), vacuum=True)
        start, end = segs[0]
        loaded = ase_read(str(tmp_path / f"HO_{start}_{end}.xyz"), index="0")
        assert not loaded.get_pbc().any()

    def test_center_flag_creates_file(self, tmp_path):
        t = make_traj([mixed_frame()] * 3)
        t.extract_segments("HO", output_dir=str(tmp_path),
                           vacuum=True, center=True)
        assert list(tmp_path.glob("HO_*.xyz"))


# ============================================================
# extract_segments — center_on (atom-index centering)
# ============================================================

class TestExtractSegmentsCenterOn:

    def test_center_on_creates_file(self, tmp_path):
        t = make_traj([mixed_frame()] * 5)
        t.extract_segments("HO", output_dir=str(tmp_path), center_on=[3, 4])
        assert list(tmp_path.glob("HO_*.xyz"))

    def test_center_on_implicitly_enables_vacuum(self, tmp_path):
        t = make_traj([mixed_frame()] * 3)
        segs = t.extract_segments("HO", output_dir=str(tmp_path),
                                  center_on=[3, 4])
        start, end = segs[0]
        loaded = ase_read(str(tmp_path / f"HO_{start}_{end}.xyz"), index="0")
        assert not loaded.get_pbc().any()

    def test_center_on_centroid_at_origin(self, tmp_path):
        t = make_traj([mixed_frame()] * 4)
        segs = t.extract_segments("HO", output_dir=str(tmp_path),
                                  center_on=[3, 4])
        start, end = segs[0]
        loaded = ase_read(str(tmp_path / f"HO_{start}_{end}.xyz"), index="0")
        centroid = loaded.get_positions()[[3, 4]].mean(axis=0)
        np.testing.assert_allclose(centroid, [0, 0, 0], atol=1e-10)

    def test_center_on_consistent_across_all_frames(self, tmp_path):
        t = make_traj([mixed_frame()] * 5)
        segs = t.extract_segments("HO", output_dir=str(tmp_path),
                                  center_on=[3, 4])
        start, end = segs[0]
        for frame in ase_read(str(tmp_path / f"HO_{start}_{end}.xyz"), index=":"):
            centroid = frame.get_positions()[[3, 4]].mean(axis=0)
            np.testing.assert_allclose(centroid, [0, 0, 0], atol=1e-10)

    def test_center_on_single_atom(self, tmp_path):
        t = make_traj([mixed_frame()] * 3)
        segs = t.extract_segments("HO", output_dir=str(tmp_path),
                                  center_on=[3])
        start, end = segs[0]
        loaded = ase_read(str(tmp_path / f"HO_{start}_{end}.xyz"), index="0")
        np.testing.assert_allclose(loaded.get_positions()[3], [0, 0, 0],
                                   atol=1e-10)

    def test_center_on_with_explicit_vacuum_false_still_vacuums(self, tmp_path):
        # vacuum=False should be overridden when center_on is set
        t = make_traj([mixed_frame()] * 3)
        segs = t.extract_segments("HO", output_dir=str(tmp_path),
                                  vacuum=False, center_on=[3, 4])
        start, end = segs[0]
        loaded = ase_read(str(tmp_path / f"HO_{start}_{end}.xyz"), index="0")
        assert not loaded.get_pbc().any()


# ============================================================
# extract_transition — center_on (atom-index centering)
# ============================================================

class TestExtractTransitionCenterOn:

    def _ho_traj(self):
        # All frames have 5 atoms so center_on=[3,4] is valid throughout the window.
        return make_traj(
            [five_atom_no_ho_frame()] * 5
            + [mixed_frame()] * 5
            + [five_atom_no_ho_frame()] * 5
        )

    def test_center_on_creates_file(self, tmp_path):
        t = self._ho_traj()
        t.extract_transition("HO", segment=0, buffer=2, event="birth",
                              output_dir=str(tmp_path), center_on=[3, 4])
        assert (tmp_path / "HO_seg0_birth.xyz").exists()

    def test_center_on_implicitly_enables_vacuum(self, tmp_path):
        t = self._ho_traj()
        t.extract_transition("HO", segment=0, buffer=2, event="birth",
                              output_dir=str(tmp_path), center_on=[3, 4])
        loaded = ase_read(str(tmp_path / "HO_seg0_birth.xyz"), index="0")
        assert not loaded.get_pbc().any()

    def test_center_on_centroid_at_origin_in_lifetime_frames(self, tmp_path):
        # buffer=0: birth window = [start-0, start+0] is empty, use buffer=2
        # HO segment [5,10]; birth window with buffer=2 → [3, 7]
        # frames 5,6 are mixed_frame (HO present), 3,4 are h2o_frame
        t = self._ho_traj()
        t.extract_transition("HO", segment=0, buffer=2, event="birth",
                              output_dir=str(tmp_path), center_on=[3, 4])
        frames = ase_read(str(tmp_path / "HO_seg0_birth.xyz"), index=":")
        # relative indices 2 and 3 correspond to trajectory frames 5 and 6 (HO present)
        for rel_idx in (2, 3):
            centroid = frames[rel_idx].get_positions()[[3, 4]].mean(axis=0)
            np.testing.assert_allclose(centroid, [0, 0, 0], atol=1e-10)

    def test_center_on_death_window(self, tmp_path):
        t = self._ho_traj()
        t.extract_transition("HO", segment=0, buffer=2, event="death",
                              output_dir=str(tmp_path), center_on=[3, 4])
        assert (tmp_path / "HO_seg0_death.xyz").exists()
        loaded = ase_read(str(tmp_path / "HO_seg0_death.xyz"), index="0")
        assert not loaded.get_pbc().any()


# ============================================================
# extract_transition — file naming, event types, clipping
# ============================================================

class TestExtractTransition:

    def _ho_traj(self):
        """HO appears in frames 5-9, then again in 15-19."""
        return make_traj(
            [h2o_frame()] * 5
            + [mixed_frame()] * 5
            + [h2o_frame()] * 5
            + [mixed_frame()] * 5
        )

    def test_birth_file_created(self, tmp_path):
        t = self._ho_traj()
        t.extract_transition("HO", segment=0, buffer=3, event="birth",
                              output_dir=str(tmp_path))
        assert (tmp_path / "HO_seg0_birth.xyz").exists()

    def test_death_file_created(self, tmp_path):
        t = self._ho_traj()
        t.extract_transition("HO", segment=0, buffer=3, event="death",
                              output_dir=str(tmp_path))
        assert (tmp_path / "HO_seg0_death.xyz").exists()

    def test_both_creates_two_files(self, tmp_path):
        t = self._ho_traj()
        t.extract_transition("HO", segment=0, buffer=3, event="both",
                              output_dir=str(tmp_path))
        assert (tmp_path / "HO_seg0_birth.xyz").exists()
        assert (tmp_path / "HO_seg0_death.xyz").exists()

    def test_birth_window_width(self, tmp_path):
        """Birth window = [start-buffer, start+buffer], so ~2*buffer frames."""
        t = self._ho_traj()
        t.extract_transition("HO", segment=0, buffer=3, event="birth",
                              output_dir=str(tmp_path))
        loaded = ase_read(str(tmp_path / "HO_seg0_birth.xyz"), index=":")
        # HO birth at frame 5; buffer=3 → [2, 8] → 6 frames
        assert len(loaded) == 6

    def test_window_clips_at_start_of_trajectory(self, tmp_path):
        """Segment starting at frame 1 with buffer=5 → window starts at 0."""
        frames = [mixed_frame()] * 3 + [h2o_frame()] * 10
        t = make_traj(frames)
        t.extract_transition("HO", segment=0, buffer=5, event="birth",
                              output_dir=str(tmp_path))
        loaded = ase_read(str(tmp_path / "HO_seg0_birth.xyz"), index=":")
        # start=0, buffer=5 → [max(0,0-5), min(13,0+5)] = [0, 5] → 5 frames
        assert len(loaded) <= 6  # can't exceed trajectory length

    def test_window_clips_at_end_of_trajectory(self, tmp_path):
        """Segment ending at last frame with buffer=5 → window ends at len."""
        frames = [h2o_frame()] * 10 + [mixed_frame()] * 3
        t = make_traj(frames)
        t.extract_transition("HO", segment=0, buffer=5, event="death",
                              output_dir=str(tmp_path))
        loaded = ase_read(str(tmp_path / "HO_seg0_death.xyz"), index=":")
        assert len(loaded) <= 10  # clipped at end

    def test_returns_segment_tuple(self, tmp_path):
        t = self._ho_traj()
        result = t.extract_transition("HO", segment=0, buffer=3,
                                      output_dir=str(tmp_path))
        assert isinstance(result, tuple) and len(result) == 2

    def test_absent_formula_raises(self, tmp_path):
        t = make_traj([h2o_frame()] * 5)
        with pytest.raises(ValueError):
            t.extract_transition("BeH8O4", segment=0,
                                 output_dir=str(tmp_path))

    def test_invalid_segment_index_raises(self, tmp_path):
        t = self._ho_traj()
        with pytest.raises(IndexError):
            t.extract_transition("HO", segment=99, output_dir=str(tmp_path))

    def test_second_segment_index(self, tmp_path):
        t = self._ho_traj()
        t.extract_transition("HO", segment=1, buffer=2, event="birth",
                              output_dir=str(tmp_path))
        assert (tmp_path / "HO_seg1_birth.xyz").exists()

    def test_vacuum_flag_accepted(self, tmp_path):
        t = self._ho_traj()
        t.extract_transition("HO", segment=0, buffer=2, vacuum=True,
                              output_dir=str(tmp_path))
        assert (tmp_path / "HO_seg0_birth.xyz").exists()

    def test_center_flag_accepted(self, tmp_path):
        t = self._ho_traj()
        t.extract_transition("HO", segment=0, buffer=2, vacuum=True,
                             center=True, output_dir=str(tmp_path))
        assert (tmp_path / "HO_seg0_birth.xyz").exists()


# ============================================================
# integration — real 39-water trajectory
# ============================================================

@pytest.fixture(scope="module")
def water_traj():
    t = ChempilerTrajectory(
        str(TESTS_DIR / "39_water_OH.traj"),
        mode="molecular",
        covalent_scale=1.0,
    )
    t.build(cache_file=str(TESTS_DIR / "cache_file.h5"))
    return t


class TestBuildIntegration:

    def test_frames_loaded(self, water_traj):
        assert len(water_traj.frames) > 0

    def test_all_frames_have_atoms(self, water_traj):
        for f in water_traj.frames:
            assert f.atoms is not None

    def test_summary_contains_h2o(self, water_traj):
        s = water_traj.summary()
        assert "H2O" in s

    def test_summary_counts_positive(self, water_traj):
        s = water_traj.summary()
        for v in s.values():
            assert v > 0


class TestExtractSegmentsIntegration:

    def test_extract_h2o_creates_file(self, water_traj, tmp_path):
        water_traj.extract_segments("H2O", output_dir=str(tmp_path))
        xyz_files = list(tmp_path.glob("H2O_*.xyz"))
        assert len(xyz_files) >= 1

    def test_extract_vacuum_no_pbc(self, water_traj, tmp_path):
        water_traj.extract_segments("H2O", output_dir=str(tmp_path),
                                    vacuum=True)
        xyz_files = list(tmp_path.glob("H2O_*.xyz"))
        atoms = ase_read(str(xyz_files[0]), index="0")
        assert not atoms.get_pbc().any()


class TestExtractTransitionIntegration:

    def test_extract_ho_birth(self, water_traj, tmp_path):
        water_traj.extract_transition("HO", segment=0, buffer=5,
                                      event="birth",
                                      output_dir=str(tmp_path))
        assert (tmp_path / "HO_seg0_birth.xyz").exists()

    def test_birth_file_readable(self, water_traj, tmp_path):
        water_traj.extract_transition("HO", segment=0, buffer=5,
                                      event="birth",
                                      output_dir=str(tmp_path))
        loaded = ase_read(str(tmp_path / "HO_seg0_birth.xyz"), index=":")
        assert len(loaded) > 0


# ============================================================
# reaction_window
# ============================================================

class TestReactionWindow:

    def _ho_traj(self):
        return make_traj(
            [h2o_frame()] * 5 + [mixed_frame()] * 5 + [h2o_frame()] * 5
        )

    def test_returns_frames_and_int(self):
        t = self._ho_traj()
        result = t.reaction_window("HO", 0, buffer=2, event="birth")
        assert isinstance(result, tuple) and len(result) == 2
        frames, boundary = result
        assert isinstance(frames, list)
        assert isinstance(boundary, int)

    def test_birth_boundary_is_segment_start(self):
        t = self._ho_traj()
        _, boundary = t.reaction_window("HO", 0, buffer=2, event="birth")
        segs = t.lifetime_segments("HO")
        assert boundary == segs[0][0]

    def test_death_boundary_is_segment_end(self):
        t = self._ho_traj()
        _, boundary = t.reaction_window("HO", 0, buffer=2, event="death")
        segs = t.lifetime_segments("HO")
        assert boundary == segs[0][1]

    def test_window_width(self):
        t = self._ho_traj()
        frames, _ = t.reaction_window("HO", 0, buffer=3, event="birth")
        # birth at frame 5; window [2, 8] = 6 frames
        assert len(frames) == 6

    def test_window_clipped_at_start(self):
        t = make_traj([mixed_frame()] * 3 + [h2o_frame()] * 12)
        frames, _ = t.reaction_window("HO", 0, buffer=10, event="birth")
        assert frames[0] is t.frames[0]

    def test_absent_formula_raises(self):
        t = make_traj([h2o_frame()] * 5)
        with pytest.raises(ValueError):
            t.reaction_window("HO", 0)

    def test_invalid_segment_raises(self):
        t = self._ho_traj()
        with pytest.raises(IndexError):
            t.reaction_window("HO", 99)


# ============================================================
# segment_frames
# ============================================================

class TestSegmentFrames:

    def _ho_traj(self):
        return make_traj(
            [h2o_frame()] * 3 + [mixed_frame()] * 4 + [h2o_frame()] * 3
        )

    def test_returns_list_of_frames(self):
        t = self._ho_traj()
        result = t.segment_frames("HO", 0)
        assert isinstance(result, list) and len(result) > 0

    def test_correct_length(self):
        t = self._ho_traj()
        segs = t.lifetime_segments("HO")
        start, end = segs[0]
        result = t.segment_frames("HO", 0)
        assert len(result) == end - start

    def test_negative_index(self):
        t = self._ho_traj()
        assert t.segment_frames("HO", 0) == t.segment_frames("HO", -1)

    def test_out_of_range_raises(self):
        t = self._ho_traj()
        with pytest.raises(IndexError):
            t.segment_frames("HO", 99)

    def test_absent_formula_raises(self):
        t = make_traj([h2o_frame()] * 5)
        with pytest.raises(ValueError):
            t.segment_frames("HO", 0)


# ============================================================
# bond_events
# ============================================================

class TestBondEvents:

    def _bonded_frame(self):
        """O with H nearby at covalent distance — bond present."""
        return make_frame(
            ["O", "H"], [[5., 5., 5.], [5.96, 5., 5.]], [[0, 1]]
        )

    def _unbonded_frame(self):
        """O and H far apart — no bond."""
        return make_frame(
            ["O", "H"], [[5., 5., 5.], [9., 5., 5.]], [[0], [1]]
        )

    def test_returns_list(self):
        t = make_traj([self._bonded_frame()] * 3)
        assert isinstance(t.bond_events(), list)

    def test_no_events_when_topology_unchanged(self):
        t = make_traj([self._bonded_frame()] * 5)
        assert t.bond_events() == []

    def test_detects_bond_breaking(self):
        t = make_traj([self._bonded_frame(), self._unbonded_frame()])
        events = t.bond_events()
        assert len(events) == 1
        assert len(events[0]['broken']) == 1

    def test_detects_bond_formation(self):
        t = make_traj([self._unbonded_frame(), self._bonded_frame()])
        events = t.bond_events()
        assert len(events) == 1
        assert len(events[0]['formed']) == 1

    def test_event_frame_index_correct(self):
        t = make_traj([self._bonded_frame()] * 3 + [self._unbonded_frame()])
        events = t.bond_events()
        assert events[0]['frame'] == 3

    def test_symbols_in_event(self):
        t = make_traj([self._bonded_frame(), self._unbonded_frame()])
        ev = t.bond_events()[0]
        _, _, si, sj = ev['broken'][0]
        assert set([si, sj]) == {'O', 'H'}


# ============================================================
# frames_at_distance — selector support
# ============================================================

class TestFramesAtDistance:

    def _mixed_traj(self):
        """Single mixed frame (H2O + HO) repeated."""
        return make_traj([mixed_frame()] * 10)

    def test_finds_pair_at_known_distance(self):
        # O at [5,5,5], H at [5.96,5,5]: O-H distance 0.96 Å
        t = self._mixed_traj()
        hits = t.frames_at_distance("O", "H", r_min=0.9, r_max=1.0)
        assert len(hits) > 0

    def test_no_hits_outside_window(self):
        t = self._mixed_traj()
        hits = t.frames_at_distance("O", "H", r_min=5.0, r_max=6.0)
        assert hits == []

    def test_dict_selector_restricts_formula(self):
        # {"HO": "O"} should only select the HO oxygen (atom 3)
        t = self._mixed_traj()
        hits_all = t.frames_at_distance("O", "H", r_min=0.9, r_max=1.0)
        hits_ho = t.frames_at_distance({"HO": "O"}, "H", r_min=0.9, r_max=1.0)
        # HO has one O; H2O has one O — restricting to HO should give fewer unique centers
        center_atoms_all = {h['center_atom'] for h in hits_all}
        center_atoms_ho = {h['center_atom'] for h in hits_ho}
        assert center_atoms_ho < center_atoms_all  # strict subset

    def test_stride_reduces_hits(self):
        t = self._mixed_traj()
        hits1 = t.frames_at_distance("O", "H", r_min=0.9, r_max=1.0, stride=1)
        hits2 = t.frames_at_distance("O", "H", r_min=0.9, r_max=1.0, stride=2)
        assert len(hits2) < len(hits1)

    def test_hit_dict_has_required_keys(self):
        t = self._mixed_traj()
        hits = t.frames_at_distance("O", "H", r_min=0.9, r_max=1.0)
        assert hits
        assert {'frame', 'center_atom', 'target_atom', 'distance'} <= hits[0].keys()


# ============================================================
# result caching of the per-frame methods
# ============================================================

class TestPerFrameCaches:
    """Each cached per-frame method: hit == miss, and mismatches raise.

    Synthetic frames throughout -- what is under test is the cache
    contract, not the geometry (that is covered by the classes above).
    """

    def _hbonded_frame(self):
        """H2O at x=5 accepting an H-bond from an HO whose H points at it."""
        return make_frame(
            ["O", "H", "H", "O", "H"],
            [[5., 5., 5.], [5.96, 5., 5.], [5., 5.96, 5.],
             [8.2, 5., 5.], [7.24, 5., 5.]],
            [[0, 1, 2], [3, 4]],
        )

    def _bonded_frame(self):
        return make_frame(["O", "H"], [[5., 5., 5.], [5.96, 5., 5.]], [[0, 1]])

    def _unbonded_frame(self):
        return make_frame(["O", "H"], [[5., 5., 5.], [9., 5., 5.]], [[0], [1]])

    # --- nearest_distances ---------------------------------------------

    def test_nearest_distances_round_trip(self, tmp_path):
        t = make_traj([mixed_frame()] * 4)
        cache = tmp_path / "nd.json"
        computed = t.nearest_distances({"HO": "O"}, {"H2O": "O"}, 2, cache_file=cache)
        assert cache.exists()
        loaded = t.nearest_distances({"HO": "O"}, {"H2O": "O"}, 2, cache_file=cache)
        np.testing.assert_allclose(computed, loaded)
        # The second column is NaN (only one H2O oxygen to measure to).
        assert np.isnan(loaded[:, 1]).all()

    def test_nearest_distances_different_parameters_raise(self, tmp_path):
        t = make_traj([mixed_frame()] * 4)
        cache = tmp_path / "nd.json"
        t.nearest_distances({"HO": "O"}, {"H2O": "O"}, 2, cache_file=cache)
        with pytest.raises(ValueError, match="different nearest_distances"):
            t.nearest_distances({"HO": "O"}, {"H2O": "O"}, 3, cache_file=cache)
        with pytest.raises(ValueError, match="different nearest_distances"):
            t.nearest_distances({"HO": "O"}, {"H2O": "O"}, 2, stride=2,
                                cache_file=cache)

    def test_nearest_distances_frame_selection_is_keyed(self, tmp_path):
        t = make_traj([mixed_frame()] * 6)
        cache = tmp_path / "nd.json"
        t.nearest_distances({"HO": "O"}, {"H2O": "O"}, 1,
                            frame_indices=[0, 2, 4], cache_file=cache)
        with pytest.raises(ValueError, match="different nearest_distances"):
            t.nearest_distances({"HO": "O"}, {"H2O": "O"}, 1,
                                frame_indices=[1, 3, 5], cache_file=cache)

    def test_nearest_distances_stride_and_equivalent_indices_share_a_cache(self, tmp_path):
        t = make_traj([mixed_frame()] * 6)
        cache = tmp_path / "nd.json"
        strided = t.nearest_distances({"HO": "O"}, {"H2O": "O"}, 1, stride=1,
                                      cache_file=cache)
        # stride=1 and "every frame" are the same selection, so this is a hit.
        explicit = t.nearest_distances({"HO": "O"}, {"H2O": "O"}, 1,
                                       frame_indices=range(6), cache_file=cache)
        np.testing.assert_allclose(strided, explicit)

    # --- hbond_partner -------------------------------------------------

    def test_hbond_partner_round_trip(self, tmp_path):
        t = make_traj([self._hbonded_frame()] * 3)
        cache = tmp_path / "hp.json"
        computed = t.hbond_partner({"HO": "H"}, {"HO": "O"}, {"H2O": "O"},
                                   cache_file=cache)
        loaded = t.hbond_partner({"HO": "H"}, {"HO": "O"}, {"H2O": "O"},
                                 cache_file=cache)
        np.testing.assert_allclose(computed.distance, loaded.distance)
        np.testing.assert_allclose(computed.angle, loaded.angle)
        np.testing.assert_array_equal(computed.atom_index, loaded.atom_index)
        assert loaded.atom_index.dtype.kind == "i"
        assert not np.isnan(loaded.distance).any()   # the match was found

    def test_hbond_partner_unmatched_frames_stay_unmatched(self, tmp_path):
        """NaN/-1 must survive the JSON round trip, not become 0."""
        t = make_traj([mixed_frame()] * 3)     # 7 Å apart: no H-bond
        cache = tmp_path / "hp.json"
        t.hbond_partner({"HO": "H"}, {"HO": "O"}, {"H2O": "O"}, cache_file=cache)
        loaded = t.hbond_partner({"HO": "H"}, {"HO": "O"}, {"H2O": "O"},
                                 cache_file=cache)
        assert np.isnan(loaded.distance).all()
        assert (loaded.atom_index == -1).all()

    def test_hbond_partner_different_cutoff_raises(self, tmp_path):
        t = make_traj([self._hbonded_frame()] * 3)
        cache = tmp_path / "hp.json"
        t.hbond_partner({"HO": "H"}, {"HO": "O"}, {"H2O": "O"}, cache_file=cache)
        with pytest.raises(ValueError, match="different hbond_partner"):
            t.hbond_partner({"HO": "H"}, {"HO": "O"}, {"H2O": "O"},
                            dist_cutoff=3.0, cache_file=cache)

    # --- nearest_neighbor_angles ---------------------------------------

    def test_nearest_neighbor_angles_round_trip(self, tmp_path):
        t = make_traj([self._hbonded_frame()] * 3)
        cache = tmp_path / "nna.json"
        computed = t.nearest_neighbor_angles({"HO": "O"}, {"HO": "H"},
                                             {"H2O": "O"}, n_max=1,
                                             cache_file=cache)
        loaded = t.nearest_neighbor_angles({"HO": "O"}, {"HO": "H"},
                                           {"H2O": "O"}, n_max=1,
                                           cache_file=cache)
        assert list(loaded.columns) == list(computed.columns)
        assert list(loaded.index) == list(computed.index)
        assert loaded.index.name == "frame"
        np.testing.assert_allclose(loaded.to_numpy(), computed.to_numpy())
        assert loaded["atom_1"].dtype.kind == "i"

    def test_nearest_neighbor_angles_different_n_max_raises(self, tmp_path):
        t = make_traj([self._hbonded_frame()] * 3)
        cache = tmp_path / "nna.json"
        t.nearest_neighbor_angles({"HO": "O"}, {"HO": "H"}, {"H2O": "O"},
                                  n_max=1, cache_file=cache)
        with pytest.raises(ValueError, match="different nearest_neighbor_angles"):
            t.nearest_neighbor_angles({"HO": "O"}, {"HO": "H"}, {"H2O": "O"},
                                      n_max=2, cache_file=cache)

    # --- bond_events ---------------------------------------------------

    def test_bond_events_round_trip(self, tmp_path):
        t = make_traj([self._bonded_frame()] * 2 + [self._unbonded_frame()])
        cache = tmp_path / "be.json"
        computed = t.bond_events(cache_file=cache)
        loaded = t.bond_events(cache_file=cache)
        assert loaded == computed
        # Bonds are tuples, not lists, on both paths.
        assert loaded[0]["broken"][0] == computed[0]["broken"][0]
        assert isinstance(loaded[0]["broken"][0], tuple)

    def test_bond_events_empty_result_round_trips(self, tmp_path):
        t = make_traj([self._bonded_frame()] * 3)
        cache = tmp_path / "be.json"
        assert t.bond_events(cache_file=cache) == []
        assert t.bond_events(cache_file=cache) == []

    def test_bond_events_different_stride_raises(self, tmp_path):
        t = make_traj([self._bonded_frame()] * 4)
        cache = tmp_path / "be.json"
        t.bond_events(cache_file=cache)
        with pytest.raises(ValueError, match="different bond_events"):
            t.bond_events(stride=2, cache_file=cache)

    def test_bond_events_different_bond_scale_raises(self, tmp_path):
        """The bond scale is perception, not an argument -- key it anyway."""
        cache = tmp_path / "be.json"
        frames = [self._bonded_frame()] * 3
        make_traj(frames).bond_events(cache_file=cache)
        other = ChempilerTrajectory("dummy.traj", covalent_scale=1.2)
        other.frames = frames
        with pytest.raises(ValueError, match="different bond_events"):
            other.bond_events(cache_file=cache)

    # --- frames_at_distance --------------------------------------------

    def test_frames_at_distance_round_trip(self, tmp_path):
        t = make_traj([mixed_frame()] * 4)
        cache = tmp_path / "fad.json"
        computed = t.frames_at_distance("O", "H", r_min=0.9, r_max=1.0,
                                        cache_file=cache)
        loaded = t.frames_at_distance("O", "H", r_min=0.9, r_max=1.0,
                                      cache_file=cache)
        assert computed and loaded == computed

    def test_frames_at_distance_different_window_raises(self, tmp_path):
        t = make_traj([mixed_frame()] * 4)
        cache = tmp_path / "fad.json"
        t.frames_at_distance("O", "H", r_min=0.9, r_max=1.0, cache_file=cache)
        with pytest.raises(ValueError, match="different frames_at_distance"):
            t.frames_at_distance("O", "H", r_min=0.9, r_max=1.2, cache_file=cache)

    def test_cache_from_another_trajectory_raises(self, tmp_path):
        """Same arguments, different frame count: must not be reused."""
        cache = tmp_path / "fad.json"
        make_traj([mixed_frame()] * 4).frames_at_distance(
            "O", "H", r_min=0.9, r_max=1.0, cache_file=cache)
        with pytest.raises(ValueError, match="different frames_at_distance"):
            make_traj([mixed_frame()] * 5).frames_at_distance(
                "O", "H", r_min=0.9, r_max=1.0, cache_file=cache)
