"""Gate for the Vector3-is-load-bearing census (R62: must have teeth).

Guards the reproducible decision that 2D velocity stays 3-component. A future
round must not start the P1-b 3->2 refactor on a mere grep; the census must
still find the real sites, and the verdict builder must fail on an empty tree.
"""
from scripts.experiments.vfield_component_census import census


def _fixture(tmp_path):
    src = tmp_path / "LBM2D"
    src.mkdir()
    (src / "_fake.py").write_text(
        "class S:\n"
        "    def step(self):\n"
        "        a = self.v[i][2]\n"
        "        for axis in ti.static(range(3)):\n"
        "            b = self.v[i][axis]\n"
        "        self.v[i] = ti.Vector([0.0, 0.0, 0.0])\n"
        "        # spatial indices must NOT be counted as component access\n"
        "        c = self.v[i, j, nx - 2]\n",
        encoding="utf-8",
    )
    return src


def test_real_source_has_load_bearing_sites():
    r = census()
    assert r["verdict"] == "CENSUS_OK"
    assert r["total_v_subscript_sites"] >= 50
    assert r["explicit_component_2_sites"] >= 1
    assert any("_step_sources.py" in s for s in r["component_2_sites"])
    assert r["dynamic_component_sites"] >= 1
    assert r["three_vector_writes"] >= 1


def test_verdict_builder_has_teeth_on_empty_tree(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    assert census(src=empty)["verdict"] == "NO_TEETH"


def test_census_separates_component_from_spatial_index(tmp_path):
    r = census(src=_fixture(tmp_path))
    assert r["explicit_component_2_sites"] == 1
    assert r["dynamic_component_sites"] == 1
    assert r["three_vector_writes"] == 1
    # v[i, j, nx-2] is one v-subscript, not a component-2 access.
    assert r["explicit_component_01_sites"] == 0


def test_census_detects_mutation_that_removes_component_two(tmp_path):
    src = _fixture(tmp_path)
    p = src / "_fake.py"
    p.write_text(p.read_text(encoding="utf-8").replace("self.v[i][2]", "self.v[i][1]"),
                 encoding="utf-8")
    r = census(src=src)
    assert r["explicit_component_2_sites"] == 0
    assert r["explicit_component_01_sites"] == 1
