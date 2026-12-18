"""High-level analysis functions for tracking chemical state changes.

Each function wraps the per-frame ``_track_state`` loop -- which calls
``entity_fn`` on every frame, so entities that appear or disappear
mid-trajectory are handled -- with chemistry-specific entity and state
definitions.

Functions
---------
ligand_exchange        Track changes in molecular formula over time.
coordination_dynamics  Track changes in coordination environment over time.

These follow *molecules* and their perceived environments. Atoms hopping
between hosts are not tracked here: that is
:func:`chempiler.defect.host_exchange` for every tracked atom, and
:func:`chempiler.defect.defect_track` for a single defect's identity.
Both are defined geometrically and share one commitment filter
(:func:`chempiler.defect.commit_identity`), so they agree with each other
in a way a second, independent implementation here would not.
"""

import numpy as np
from chempiler.core.diskcache import cached_json, param_key, retuple
from chempiler.selectors import atoms, molecules


def _restore_states(result):
    """Undo what JSON flattened in a tracker result dict.

    ``transitions`` is a list of tuples whose state entries may themselves be
    tuples (a coordination environment), and ``residence_times`` is an array.
    """
    out = dict(result)
    out["transitions"] = [retuple(t) for t in result["transitions"]]
    out["residence_times"] = np.asarray(result["residence_times"])
    return out


def _track_state(frames, entities_per_frame, state_fn, mode="generic"):
    """Generic per-frame state tracker for analyses with changing entity sets.

    entity_fn is called on every frame, so entities that appear or disappear
    mid-trajectory (e.g., newly formed molecules) are handled correctly.

    Parameters
    ----------
    frames : list of Frame
    entities_per_frame : callable(frame) -> iterable of int
        Returns the entities to observe in a given frame.
    state_fn : callable(frame, entity) -> hashable
        Returns the current state of an entity.
    mode : str
        Label stored in the result dict.

    Returns
    -------
    dict with keys:
        mode            : str
        transitions     : list of (frame_idx, entity, from_state, to_state)
        n_transitions   : int
        residence_times : numpy.ndarray — frames spent in final state
    """
    transitions = []
    residence = {}
    prev_state = {}

    frame0 = frames[0]
    for e in entities_per_frame(frame0):
        prev_state[e] = state_fn(frame0, e)
        residence[e] = 1

    for t in range(1, len(frames)):
        frame = frames[t]
        for e in set(entities_per_frame(frame)):
            s = state_fn(frame, e)
            if e not in prev_state:
                prev_state[e] = s
                residence[e] = 1
                continue
            if s != prev_state[e]:
                transitions.append((t, e, prev_state[e], s))
                prev_state[e] = s
                residence[e] = 1
            else:
                residence[e] += 1

    return {
        "mode": mode,
        "n_transitions": len(transitions),
        "transitions": transitions,
        "residence_times": np.array(list(residence.values())),
    }


def ligand_exchange(frames, formulas=None, cache_file=None):
    """Track changes in molecular formula for each molecule over time.

    A transition is recorded whenever a molecule's formula changes, which
    indicates a bond-breaking or bond-forming event (reaction).

    Parameters
    ----------
    frames : list of Frame
    formulas : list of str, optional
        Restrict tracking to molecules with these formulas. If None, all
        molecules are tracked.
    cache_file : str or Path, optional
        Path to a JSON file. If it exists, the result is loaded from it
        instead of recomputed; otherwise it is computed and saved there.
        *formulas* and the number of frames are stored and checked on load,
        so a cache from a different call or trajectory raises rather than
        being reused.

    Returns
    -------
    dict with keys:
        mode            : "ligand_exchange"
        transitions     : list of (frame_idx, mol_idx, from_formula, to_formula)
        n_transitions   : int
        residence_times : numpy.ndarray

    Raises
    ------
    ValueError
        If *cache_file* exists but was computed with different parameters.
    """
    if cache_file is not None:
        key = param_key(formulas=None if formulas is None else list(formulas),
                        n_frames=len(frames))
        return cached_json(
            cache_file, key, 'ligand_exchange', 'ligand-exchange',
            lambda: ligand_exchange(frames, formulas=formulas),
            restore=_restore_states,
        )

    def entities(frame):
        if formulas is None:
            return molecules(frame)
        idx = []
        for f in formulas:
            idx.extend(frame.formula_to_mols.get(f, []))
        return np.array(idx, dtype=np.int32)

    def state_fn(frame, m):
        return frame.formulas[m]

    return _track_state(frames, entities, state_fn, mode="ligand_exchange")


def coordination_dynamics(frames, atom_symbol="O", cache_file=None):
    """Track changes in the coordination environment of each atom over time.

    The state of each atom is the sorted tuple of element symbols of all atoms
    in its molecule. A transition signals that the atom's bonding environment
    has changed.

    Parameters
    ----------
    frames : list of Frame
    atom_symbol : str
        Element to track (e.g. ``"O"`` to follow oxygen coordination).
    cache_file : str or Path, optional
        Path to a JSON file. If it exists, the result is loaded from it
        instead of recomputed; otherwise it is computed and saved there.
        *atom_symbol* and the number of frames are stored and checked on
        load, so a cache from a different call or trajectory raises rather
        than being reused.

    Returns
    -------
    dict with keys:
        mode            : "coordination"
        transitions     : list of (frame_idx, atom_idx, from_env, to_env)
        n_transitions   : int
        residence_times : numpy.ndarray

    Raises
    ------
    ValueError
        If *cache_file* exists but was computed with different parameters.
    """
    if cache_file is not None:
        key = param_key(atom_symbol=atom_symbol, n_frames=len(frames))
        return cached_json(
            cache_file, key, 'coordination_dynamics', 'coordination',
            lambda: coordination_dynamics(frames, atom_symbol=atom_symbol),
            restore=_restore_states,
        )

    def entities(frame):
        return atoms(frame, atom_symbol)

    def state_fn(frame, a):
        mol_id = frame.atom_to_mol[a]
        if mol_id < 0:
            return None
        mol = frame.molecules[mol_id]
        return tuple(sorted(frame.atoms[i].symbol for i in mol))

    return _track_state(frames, entities, state_fn, mode="coordination")


