"""Shared disk-cache plumbing for analysis results.

:mod:`chempiler.cache` caches the *perception* step (molecular frames, HDF5).
This module caches the step after it: the results of the analyses that loop
over those frames. Every cached analysis in chempiler follows one contract:

* the call's parameters are reduced to a canonical *param_key* string,
* that key is written next to the result,
* on load the stored key is compared with the key of the current call, and a
  mismatch raises instead of handing back numbers computed for another call.

The last point is the reason this is not an ``lru_cache``-style helper: a
stale file on disk outlives the process, so silently reusing it is how wrong
numbers end up in a figure. Use one *cache_file* per distinct call.

Three entry points cover every caller:

``cached_arrays``
    for analyses that return a tuple of numpy arrays (g(r), MSD, p(r, tau),
    ...). Stored as plain JSON -- these are plot data, a few hundred to a few
    thousand floats, and being able to open the file in any editor is worth
    more than the bytes saved by a binary format.

``cached_json``
    for the rest of the JSON-shaped results: event lists, transition lists,
    statistics dicts.

``cached_result``
    for analyses whose result is an object with its own ``save``/``load``
    (:class:`~chempiler.hbond.HBondCounts`,
    :class:`~chempiler.defect.DefectTrack`, ...).

All three are read-through: a hit never computes, a miss computes and writes.
None of them touches the frames on a hit, so a cached analysis also skips
loading the frame cache (see
:class:`~chempiler.trajectory._LazyFrames`) -- do the work inside the
*compute* callable to keep that true, and keep ``len(frames)`` as the only
frame access on the cache-lookup path.
"""

import json
from pathlib import Path

import numpy as np


def param_key(**params):
    """Canonical string for a set of call parameters.

    Values must be plain Python (``float``, ``int``, ``str``, ``bool``,
    ``None``, and tuples/lists/dicts of those), and the key is their ``repr``:
    ``2`` and ``2.0`` are different keys, as are ``(0, 1)`` and ``[0, 1]``.
    Normalise at the call site -- ``r_HA=float(r_HA)``, ``bins=int(bins)`` --
    so that the same call always produces the same key.

    Include anything the result depends on, in particular the number of
    frames, so a cache from another trajectory is rejected.

    Returns
    -------
    str
    """
    return repr(sorted(params.items(), key=lambda kv: kv[0]))


def check_key(path, cached, current, label):
    """Raise if a cache file's stored key is not *current*.

    Parameters
    ----------
    path : str or Path
        Cache file, named in the message.
    cached, current : str
        Stored and expected param key.
    label : str
        Name of the function the cache belongs to, e.g. ``"msd"``.

    Raises
    ------
    ValueError
        If the keys differ.
    """
    if cached != current:
        raise ValueError(
            f"{path} was computed with different {label}() parameters, frames "
            f"or error estimator than this call -- delete it to recompute, or "
            f"use a different cache_file.\n  cached: {cached}\n  now:    {current}"
        )


def _to_json(array):
    """Array as nested lists, with NaN as null (NaN is not valid JSON)."""
    a = np.asarray(array)
    if a.dtype.kind == "f" and np.isnan(a).any():
        return np.where(np.isnan(a), None, a).tolist()
    return a.tolist()


def _from_json(obj, dtype):
    """Nested lists back to an array; null becomes NaN for float dtypes."""
    if dtype is None:
        return np.array(obj)
    return np.array(obj, dtype=dtype)


def cached_result(cache_file, key, label, what, compute, load, save):
    """Read-through cache for a result object with its own save/load.

    Parameters
    ----------
    cache_file : str or Path
        Written on a miss, read on a hit. Parent directories are created.
    key : str
        Param key from :func:`param_key`.
    label : str
        Function name for the mismatch message, e.g. ``"hbonds_at"``.
    what : str
        Human-readable name for the progress line, e.g. ``"H-bond"``.
    compute : callable
        ``() -> result``. Called only on a miss.
    load : callable
        ``(path) -> (result, stored_key)``.
    save : callable
        ``(result, path, key) -> None``.

    Returns
    -------
    The cached or freshly computed result.

    Raises
    ------
    ValueError
        If *cache_file* exists but stores a different param key.
    """
    path = Path(cache_file)
    if path.exists():
        result, cached = load(path)
        check_key(cache_file, cached, key, label)
        print(f"[Chempiler] loaded {what} cache → {cache_file}")
        return result

    result = compute()
    path.parent.mkdir(parents=True, exist_ok=True)
    save(result, path, key)
    print(f"[Chempiler] saved {what} cache → {cache_file}")
    return result


def cached_arrays(cache_file, key, label, what, keys, compute,
                  dtypes=None, scalars=()):
    """Read-through JSON cache for an analysis returning arrays.

    Parameters
    ----------
    cache_file : str or Path
        Written on a miss, read on a hit. Parent directories are created.
    key : str
        Param key from :func:`param_key`.
    label : str
        Function name for the mismatch message, e.g. ``"msd"``.
    what : str
        Human-readable name for the progress line, e.g. ``"MSD"``.
    keys : sequence of str
        Name per element of the computed tuple, in order. These are the JSON
        keys, so they are part of the file format: keep them stable, and make
        an element optional (added later, or only returned for some
        arguments) by leaving it out of *keys* and out of the key.
    compute : callable
        ``() -> tuple of arrays`` (or a single array when *keys* has one
        entry). Called only on a miss.
    dtypes : dict, optional
        ``{key: dtype}`` for elements that must not come back as float,
        e.g. ``{"n_samples": int}``. Default float, which turns a stored
        null back into NaN.
    scalars : sequence of str
        Keys in *keys* whose element is a plain Python float, not an array,
        and should be returned as one.

    Returns
    -------
    The same tuple *compute* returns (a bare array/scalar if *keys* has one
    entry), either loaded or freshly computed.

    Raises
    ------
    ValueError
        If *cache_file* exists but stores a different param key.
    """
    keys = list(keys)
    dtypes = dtypes or {}
    path = Path(cache_file)

    def _unpack(values):
        return values[0] if len(keys) == 1 else tuple(values)

    if path.exists():
        with open(path) as f:
            data = json.load(f)
        check_key(cache_file, data.get("param_key"), key, label)
        missing = [k for k in keys if k not in data]
        if missing:
            raise ValueError(
                f"{cache_file} is missing {', '.join(missing)} -- it was "
                f"written by an older chempiler. Delete it to recompute."
            )
        print(f"[Chempiler] loaded {what} cache → {cache_file}")
        return _unpack([
            float(data[k]) if k in scalars
            else _from_json(data[k], dtypes.get(k, float))
            for k in keys
        ])

    result = compute()
    values = [result] if len(keys) == 1 else list(result)
    if len(values) != len(keys):
        raise RuntimeError(
            f"{label}() returned {len(values)} values but the cache names "
            f"{len(keys)}: {keys}. This is a chempiler bug."
        )
    payload = {k: (float(v) if k in scalars else _to_json(v))
               for k, v in zip(keys, values)}
    payload["param_key"] = key
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"[Chempiler] saved {what} cache → {cache_file}")
    return _unpack(values)


def _json_default(obj):
    """Encode numpy types that ``json`` does not know about."""
    if isinstance(obj, np.ndarray):
        return _to_json(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        value = float(obj)
        return None if np.isnan(value) else value
    if isinstance(obj, (set, frozenset)):
        return sorted(obj)
    raise TypeError(f"{type(obj).__name__} is not JSON-serialisable")


def retuple(obj):
    """Lists back to tuples, recursively.

    JSON has one sequence type, so a result whose identity depends on tuples
    (hashable states, atom-index triplets) needs this on the way back in.
    """
    if isinstance(obj, list):
        return tuple(retuple(o) for o in obj)
    return obj


def cached_json(cache_file, key, label, what, compute, restore=None):
    """Read-through JSON cache for any JSON-serialisable result.

    For results that are not a tuple of arrays -- a list of event dicts, a
    statistics dict -- where :func:`cached_arrays` does not fit. Numpy arrays
    and scalars inside the result are encoded; everything else must be plain
    JSON types.

    Parameters
    ----------
    cache_file : str or Path
        Written on a miss, read on a hit. Parent directories are created.
    key : str
        Param key from :func:`param_key`.
    label : str
        Function name for the mismatch message, e.g. ``"bond_events"``.
    what : str
        Human-readable name for the progress line, e.g. ``"bond-event"``.
    compute : callable
        ``() -> result``. Called only on a miss.
    restore : callable, optional
        ``(decoded) -> result``, applied to what came out of the file to undo
        what JSON flattened (lists back to arrays or tuples). Without it a
        hit returns lists where the computed result had arrays or tuples.

    Returns
    -------
    The cached or freshly computed result.

    Raises
    ------
    ValueError
        If *cache_file* exists but stores a different param key.
    """
    path = Path(cache_file)
    if path.exists():
        with open(path) as f:
            data = json.load(f)
        check_key(cache_file, data.get("param_key"), key, label)
        print(f"[Chempiler] loaded {what} cache → {cache_file}")
        result = data["result"]
        return restore(result) if restore is not None else result

    result = compute()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump({"param_key": key, "result": result}, f,
                  indent=2, default=_json_default)
    print(f"[Chempiler] saved {what} cache → {cache_file}")
    return result


def load_result(cache_file):
    """Read any JSON result cache written by :func:`cached_arrays`.

    The counterpart of :func:`chempiler.load_rdf` for every other cached
    analysis: lets a plotting script reuse a cache without rebuilding the
    trajectory it came from.

    Parameters
    ----------
    cache_file : str or Path

    Returns
    -------
    dict
        ``{name: numpy.ndarray}`` for every stored array, plus
        ``'param_key'`` -- the call the cache was written for, as a string.
        A file written by :func:`cached_json` instead has its payload under
        ``'result'``, decoded as plain JSON types.
    """
    with open(cache_file) as f:
        data = json.load(f)
    if "result" in data:
        return {"result": data["result"], "param_key": data.get("param_key", "")}

    def _array(value):
        if not isinstance(value, list):
            return value
        try:
            return np.array(value, dtype=float)
        except (TypeError, ValueError):
            # Not a numeric array: an object's own save() wrote this file
            # (e.g. HBondCounts' ragged bond lists). Hand it back as-is.
            return value

    out = {k: _array(v) for k, v in data.items() if k != "param_key"}
    out["param_key"] = data.get("param_key", "")
    return out
