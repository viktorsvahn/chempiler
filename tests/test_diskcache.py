"""Tests for the shared result-cache plumbing (chempiler.core.diskcache).

All synthetic: the contract under test is "a hit returns what the miss
returned, and never recomputes; a cache written for another call raises".
The per-module caches that build on it are tested in each module's own test
file (e.g. TestMSDCache in test_msd.py).
"""

import json

import numpy as np
import pytest

from chempiler.core.diskcache import (
    cached_arrays, cached_json, cached_result, check_key, load_result,
    param_key, retuple,
)


class Counter:
    """Callable returning a fixed value and counting its calls."""

    def __init__(self, value):
        self.value = value
        self.calls = 0

    def __call__(self):
        self.calls += 1
        return self.value


# ============================================================
# param_key
# ============================================================

class TestParamKey:

    def test_order_does_not_matter(self):
        assert param_key(a=1, b=2) == param_key(b=2, a=1)

    def test_different_value_gives_different_key(self):
        assert param_key(a=1) != param_key(a=2)

    def test_int_and_float_are_different_keys(self):
        # Hence the float()/int() normalisation at every call site.
        assert param_key(a=2) != param_key(a=2.0)

    def test_none_is_keyed(self):
        assert param_key(a=None) != param_key(a=0)

    def test_nested_containers_are_keyed(self):
        assert param_key(a={'H2O': 'O'}) != param_key(a={'HO': 'O'})


class TestCheckKey:

    def test_match_is_silent(self):
        check_key("f.json", "k", "k", "msd")

    def test_mismatch_names_the_function_and_both_keys(self):
        with pytest.raises(ValueError) as exc:
            check_key("f.json", "old", "new", "msd")
        msg = str(exc.value)
        assert "different msd()" in msg
        assert "old" in msg and "new" in msg
        assert "f.json" in msg


# ============================================================
# cached_arrays
# ============================================================

class TestCachedArrays:

    def _call(self, path, compute, key="k", keys=("x", "y"), **kw):
        return cached_arrays(path, key, "demo", "demo", keys, compute, **kw)

    def test_miss_computes_and_writes(self, tmp_path):
        path = tmp_path / "c.json"
        compute = Counter((np.array([1.0, 2.0]), np.array([3.0, 4.0])))
        out = self._call(path, compute)
        assert compute.calls == 1
        assert path.exists()
        np.testing.assert_allclose(out[0], [1.0, 2.0])

    def test_hit_does_not_compute(self, tmp_path):
        path = tmp_path / "c.json"
        compute = Counter((np.array([1.0, 2.0]), np.array([3.0, 4.0])))
        first = self._call(path, compute)
        second = self._call(path, compute)
        assert compute.calls == 1
        for a, b in zip(first, second):
            np.testing.assert_allclose(a, b)

    def test_mismatched_key_raises(self, tmp_path):
        path = tmp_path / "c.json"
        self._call(path, Counter((np.zeros(2), np.zeros(2))), key="one")
        with pytest.raises(ValueError, match="different demo"):
            self._call(path, Counter((np.zeros(2), np.zeros(2))), key="two")

    def test_nan_survives_the_round_trip(self, tmp_path):
        path = tmp_path / "c.json"
        value = (np.array([1.0, np.nan]), np.array([np.nan, 2.0]))
        self._call(path, Counter(value))
        # NaN is not valid JSON, so it must be stored as null...
        stored = json.loads(path.read_text())
        assert stored["x"] == [1.0, None]
        # ...and come back as NaN.
        x, y = self._call(path, Counter(value))
        assert np.isnan(x[1]) and np.isnan(y[0])

    def test_int_dtype_is_preserved(self, tmp_path):
        path = tmp_path / "c.json"
        value = (np.array([1.0, 2.0]), np.array([3, 4]))
        self._call(path, Counter(value), dtypes={"y": int})
        _, y = self._call(path, Counter(value), dtypes={"y": int})
        assert y.dtype.kind == "i"

    def test_two_dimensional_array_round_trips(self, tmp_path):
        path = tmp_path / "c.json"
        value = np.arange(6.0).reshape(2, 3)
        self._call(path, Counter(value), keys=("p",))
        loaded = self._call(path, Counter(value), keys=("p",))
        np.testing.assert_allclose(loaded, value)

    def test_single_key_returns_a_bare_array(self, tmp_path):
        path = tmp_path / "c.json"
        out = self._call(path, Counter(np.zeros(3)), keys=("p",))
        assert isinstance(out, np.ndarray)

    def test_scalars_come_back_as_floats(self, tmp_path):
        path = tmp_path / "c.json"
        value = (np.zeros(2), 1.5)
        self._call(path, Counter(value), scalars=("y",))
        _, y = self._call(path, Counter(value), scalars=("y",))
        assert isinstance(y, float) and y == 1.5

    def test_wrong_number_of_values_is_a_bug_not_a_silent_cache(self, tmp_path):
        path = tmp_path / "c.json"
        with pytest.raises(RuntimeError, match="chempiler bug"):
            self._call(path, Counter((np.zeros(2),)))
        assert not path.exists()

    def test_cache_missing_a_key_asks_for_a_rebuild(self, tmp_path):
        path = tmp_path / "c.json"
        path.write_text(json.dumps({"param_key": "k", "x": [1.0]}))
        with pytest.raises(ValueError, match="older chempiler"):
            self._call(path, Counter((np.zeros(1), np.zeros(1))))

    def test_parent_directory_is_created(self, tmp_path):
        path = tmp_path / "sub" / "dir" / "c.json"
        self._call(path, Counter((np.zeros(1), np.zeros(1))))
        assert path.exists()


# ============================================================
# cached_json
# ============================================================

class TestCachedJson:

    def _call(self, path, compute, key="k", **kw):
        return cached_json(path, key, "demo", "demo", compute, **kw)

    def test_round_trip_of_an_event_list(self, tmp_path):
        path = tmp_path / "c.json"
        value = [{"frame": 3, "formed": [[1, 2, "O", "H"]]}]
        self._call(path, Counter(value))
        assert self._call(path, Counter(value)) == value

    def test_hit_does_not_compute(self, tmp_path):
        path = tmp_path / "c.json"
        compute = Counter([{"frame": 1}])
        self._call(path, compute)
        self._call(path, compute)
        assert compute.calls == 1

    def test_mismatched_key_raises(self, tmp_path):
        path = tmp_path / "c.json"
        self._call(path, Counter([]), key="one")
        with pytest.raises(ValueError, match="different demo"):
            self._call(path, Counter([]), key="two")

    def test_numpy_values_are_encoded(self, tmp_path):
        path = tmp_path / "c.json"
        value = {"n": np.int32(4), "t": np.array([1.0, np.nan])}
        self._call(path, Counter(value))
        loaded = self._call(path, Counter(value))
        assert loaded["n"] == 4
        assert loaded["t"] == [1.0, None]

    def test_restore_rebuilds_what_json_flattened(self, tmp_path):
        path = tmp_path / "c.json"
        value = {"transitions": [(1, 2, ("O", "H"), None)],
                 "residence_times": np.array([3, 4])}

        def restore(d):
            return {"transitions": [retuple(t) for t in d["transitions"]],
                    "residence_times": np.asarray(d["residence_times"])}

        self._call(path, Counter(value), restore=restore)
        loaded = self._call(path, Counter(value), restore=restore)
        assert loaded["transitions"] == [(1, 2, ("O", "H"), None)]
        np.testing.assert_array_equal(loaded["residence_times"], [3, 4])

    def test_unserialisable_value_raises(self, tmp_path):
        path = tmp_path / "c.json"
        with pytest.raises(TypeError):
            self._call(path, Counter({"f": object()}))


# ============================================================
# cached_result
# ============================================================

class TestCachedResult:

    def _call(self, path, compute, key="k"):
        def save(result, p, k):
            p.write_text(json.dumps({"param_key": k, "value": result}))

        def load(p):
            d = json.loads(p.read_text())
            return d["value"], d["param_key"]

        return cached_result(path, key, "demo", "demo", compute, load, save)

    def test_miss_saves_and_hit_loads(self, tmp_path):
        path = tmp_path / "c.json"
        compute = Counter([1, 2, 3])
        assert self._call(path, compute) == [1, 2, 3]
        assert self._call(path, compute) == [1, 2, 3]
        assert compute.calls == 1

    def test_mismatched_key_raises(self, tmp_path):
        path = tmp_path / "c.json"
        self._call(path, Counter(1), key="one")
        with pytest.raises(ValueError, match="different demo"):
            self._call(path, Counter(1), key="two")

    def test_parent_directory_is_created(self, tmp_path):
        path = tmp_path / "sub" / "c.json"
        self._call(path, Counter(1))
        assert path.exists()


# ============================================================
# load_result
# ============================================================

class TestLoadResult:

    def test_arrays_and_key_are_returned(self, tmp_path):
        path = tmp_path / "c.json"
        cached_arrays(path, "mykey", "demo", "demo", ("x", "y"),
                      lambda: (np.array([1.0]), np.array([2.0])))
        out = load_result(path)
        assert out["param_key"] == "mykey"
        np.testing.assert_allclose(out["x"], [1.0])
        np.testing.assert_allclose(out["y"], [2.0])

    def test_cached_json_payload_is_returned_under_result(self, tmp_path):
        path = tmp_path / "c.json"
        cached_json(path, "mykey", "demo", "demo", lambda: [{"frame": 1}])
        out = load_result(path)
        assert out["result"] == [{"frame": 1}]
        assert out["param_key"] == "mykey"


class TestRetuple:

    def test_nested_lists_become_tuples(self):
        assert retuple([1, [2, 3]]) == (1, (2, 3))

    def test_other_types_pass_through(self):
        assert retuple("O") == "O"
        assert retuple(None) is None
