"""TSG Performance 2.0, P2: persistent stage checkpoints (store mechanics + bitwise resume)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np
import pytest

from hexworld.config import Config
from hexworld.perf import checkpoints as CK


@dataclass
class FakeProject:
    config: Config
    big: np.ndarray
    view: np.ndarray
    small: np.ndarray
    extra: dict = field(default_factory=dict)


def _fake(seed=1):
    rng = np.random.default_rng(seed)
    big = rng.random((300, 400))
    return FakeProject(
        Config(seed="ckunit", width=20, height=10), big, big[:, ::3], np.arange(10), {"x": 1}
    )


@pytest.fixture()
def store(tmp_path, monkeypatch):
    src = tmp_path / "src"
    src.mkdir()
    (src / "a.py").write_text("A = 1\n")
    (src / "b.py").write_text("B = 1\n")
    monkeypatch.setattr(CK, "SRC", src)
    monkeypatch.setattr(CK, "ALWAYS", ("a.py",))
    monkeypatch.setattr(CK, "native_library", lambda: None)
    st = CK.CheckpointStore(tmp_path / "store", quota_gb=1.0)
    st.code = CK.CodeHasher({"v2": ["a.py"], "v3": ["b.py"]})
    return st


def test_save_load_roundtrip_and_dedup(store):
    p = _fake()
    world, cfg = CK.world_hash(p.config), CK.config_hash(p.config)
    store.save(p, "v2", world, cfg, {"v2": 1.0})
    store.save(p, "v3", world, cfg, {"v3": 2.0})
    saved = store.stats["saved"]
    assert saved[0]["new_bytes"] > p.big.nbytes  # the big array and its strided view
    assert saved[1]["new_bytes"] < 64 * 1024  # v3 shares every buffer with v2
    e = {x.group: x for x in store.entries()}["v3"]
    q = store.load(e)
    assert np.array_equal(q.big, p.big) and np.array_equal(q.view, p.view)
    assert np.array_equal(q.small, p.small) and q.extra == {"x": 1}
    q.big[0, 0] = -1.0  # loaded arrays are writable (later stages change them in place)


def test_corrupt_buffer_is_a_miss_and_removed(store):
    p = _fake()
    world, cfg = CK.world_hash(p.config), CK.config_hash(p.config)
    store.save(p, "v2", world, cfg, {})
    e = store.entries()[0]
    blob = store.blob_path(e.meta["blobs"][0])
    data = bytearray(blob.read_bytes())
    data[100] ^= 0xFF
    blob.write_bytes(bytes(data))
    assert store.load(e) is None
    assert store.stats["corrupt"] and store.entries() == []


def test_code_change_invalidates_only_later_groups(store):
    p = _fake()
    world, cfg = CK.world_hash(p.config), CK.config_hash(p.config)
    store.save(p, "v2", world, cfg, {"v2": 1.0})
    store.save(p, "v3", world, cfg, {"v3": 2.0})
    assert store.decide(p.config).group == "v3"
    (CK.SRC / "b.py").write_text("B = 2\n")
    store.code = CK.CodeHasher({"v2": ["a.py"], "v3": ["b.py"]})
    dec = store.decide(p.config)
    assert dec.group == "v2"
    row = {r["group"]: r for r in dec.groups}["v3"]
    assert row["action"] == "compute" and "b.py" in row["reason"]
    assert row["est_s"] == 2.0  # the time of the outdated checkpoint is still an estimate
    assert store.decide(p.config, from_group="v2").group is None  # --from forces v2 too


def test_quota_evicts_least_recently_used_and_collects_buffers(store):
    world = "w"
    for i, g in enumerate(("v2", "v3")):
        p = _fake(seed=10 + i)  # different arrays: nothing shared
        store.save(p, g, world, f"c{i}", {})
    assert len(store.entries()) == 2
    store.quota = store.total_bytes() - 1  # one checkpoint too many
    store._evict()
    left = store.entries()
    assert len(left) == 1 and left[0].group == "v3"
    blobs = [x.name for x in (store.root / "blobs").rglob("*") if x.is_file()]
    assert sorted(blobs) == sorted(left[0].meta["blobs"])


def test_manifest_records_versions_and_files(store):
    p = _fake()
    store.save(p, "v3", CK.world_hash(p.config), CK.config_hash(p.config), {"v3": 2.0})
    meta = json.loads(store.entries()[0].path.read_text())
    assert meta["schema"] == CK.SCHEMA
    assert set(meta["files"]) == {"a.py", "b.py", "<native:pmge>"}
    assert meta["config"]["seed"] == "ckunit"


def test_stage_code_map_covers_every_group():
    from hexworld.pipeline import GROUP_NAMES

    groups = CK.load_stage_code()
    assert set(groups) == set(GROUP_NAMES)
    for files in groups.values():
        for rel in files:
            assert (CK.SRC / rel).is_file(), rel


@pytest.mark.slow
def test_resume_from_checkpoint_is_bitwise_identical(tmp_path):
    from hexworld.perf import fingerprint as FP

    cfg = Config(seed="ckslow", width=24, height=16)
    ref, dec0 = CK.run_with_checkpoints(cfg, CK.CheckpointStore(tmp_path / "store"))
    assert dec0.group is None  # empty store: a fresh run, every group stored on the way
    p2, dec = CK.run_with_checkpoints(cfg, CK.CheckpointStore(tmp_path / "store"),
                                      from_group="v4")  # fmt: skip
    assert dec.group == "v46"
    assert FP.digest(FP.arrays(p2)) == FP.digest(FP.arrays(ref))
    assert p2.warnings == ref.warnings
    # SYSTEM run: hydrology only, from the checkpoint after it; nothing downstream is kept
    p3, dec = CK.run_with_checkpoints(cfg, CK.CheckpointStore(tmp_path / "store"), until="v4")
    assert dec.group == "v4"
    assert p3.hydro is not None and p3.env is None and p3.resources is None
    # the reference is hydrology as it was right after v4: v50 adds the *_hydrology lake
    # layers to it in place later (a feedback the stage graph has to keep in mind)
    st = CK.CheckpointStore(tmp_path / "store")
    after_v4 = st.load([e for e in st.entries() if e.group == "v4"][0])
    assert FP.digest(FP.arrays(p3.hydro)) == FP.digest(FP.arrays(after_v4.hydro))
    # a code change seen only by the river network: v4 is recomputed from the v46 checkpoint,
    # the world climate and the relief evolution come from the outdated run (same result)
    real = CK.CodeHasher.file_hash

    def edited(self, rel):
        h = real(self, rel)
        return "edited" + h if rel == "lakes/inventory.py" else h

    CK.CodeHasher.file_hash = edited
    try:
        st = CK.CheckpointStore(tmp_path / "store")
        plan = CK.salvage_plan(st, cfg, "v46")
        assert plan is not None and plan[1] == ["v4_climate", "v4_evolution"]
        p4, dec = CK.run_with_checkpoints(cfg, st)
        assert dec.group == "v46" and dec.salvaged == ["v4_climate", "v4_evolution"]
        assert {"v4_climate", "v4_evolution"} <= set(p4.stats["reused_stages"])
        assert "v4_network" not in p4.stats["reused_stages"]
        assert FP.digest(FP.arrays(p4)) == FP.digest(FP.arrays(ref))
        assert p4.warnings == ref.warnings
        # --from never salvages
        _p5, dec = CK.run_with_checkpoints(cfg, CK.CheckpointStore(tmp_path / "store"),
                                           from_group="v4", until="v4")  # fmt: skip
        assert dec.salvaged == []
    finally:
        CK.CodeHasher.file_hash = real
