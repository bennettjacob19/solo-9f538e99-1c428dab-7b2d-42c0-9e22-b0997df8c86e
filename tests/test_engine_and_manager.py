"""In-process tests for the deterministic engine and prefetch manager."""

import shutil
import time
from pathlib import Path

import pytest

from app.batching import (
    BadImageError,
    build_batch,
    content_hashes,
    manifest_hex,
    shuffled_order,
    total_batches,
)
from app.db import Store
from app.prefetch import (
    DatasetStructureError,
    ImageChangedError,
    PrefetchManager,
)


@pytest.fixture()
def sample_dir(tmp_path: Path) -> Path:
    src = Path(__file__).resolve().parent.parent / "samples"
    dst = tmp_path / "samples"
    shutil.copytree(src, dst)
    return dst


@pytest.fixture()
def db_path(tmp_path: Path) -> Path:
    return tmp_path / "progress.db"


@pytest.fixture()
def store(db_path: Path) -> Store:
    return Store(db_path)


def test_shuffle_is_seed_deterministic():
    a = shuffled_order(10, 42)
    b = shuffled_order(10, 42)
    c = shuffled_order(10, 7)
    assert a == b
    assert a != c
    assert sorted(a) == list(range(10))


def test_batch_bytes_deterministic_across_builds(sample_dir: Path):
    b1 = build_batch(sample_dir, seed=42, batch_size=3, batch_idx=0)
    b2 = build_batch(sample_dir, seed=42, batch_size=3, batch_idx=0)
    assert [i.filename for i in b1.items] == [i.filename for i in b2.items]
    assert b1.sha256 == b2.sha256
    for x, y in zip(b1.items, b2.items):
        assert x.png_bytes == y.png_bytes
        assert x.left == y.left and x.top == y.top
        assert x.png_bytes[:8] == b"\x89PNG\r\n\x1a\n"


def test_different_seed_changes_order_and_crops(sample_dir: Path):
    b1 = build_batch(sample_dir, seed=1, batch_size=3, batch_idx=0)
    b2 = build_batch(sample_dir, seed=2, batch_size=3, batch_idx=0)
    names1 = [i.filename for i in b1.items]
    names2 = [i.filename for i in b2.items]
    assert names1 != names2 or any(
        x.left != y.left or x.top != y.top for x, y in zip(b1.items, b2.items)
    )


def test_last_batch_is_short(sample_dir: Path):
    # 10 images, batch size 3 -> spans of 3,3,3,1
    assert total_batches(sample_dir, 3) == 4
    last = build_batch(sample_dir, seed=42, batch_size=3, batch_idx=3)
    assert len(last.items) == 1


def test_bad_image_reports_filename_and_no_partial(sample_dir: Path):
    good = sample_dir / "sample_00.png"
    bad = sample_dir / "broken.jpg"
    bad.write_bytes(b"\xff\xd8\xff\xe0not-a-real-jpeg" + b"\x00" * 50)
    # Locate the bad file's batch via the deterministic permutation,
    # without triggering a build (which would raise on the bad file).
    files = sorted(p.name for p in sample_dir.iterdir())
    order = shuffled_order(len(files), 99)
    bad_pos = order.index(files.index("broken.jpg"))
    found_idx = bad_pos // 3
    with pytest.raises(BadImageError) as exc:
        build_batch(sample_dir, seed=99, batch_size=3, batch_idx=found_idx)
    assert exc.value.filenames == ["broken.jpg"]
    assert good.exists()


def test_confirm_semantics_and_restart_resume(
    sample_dir: Path, store: Store, db_path: Path
):
    mgr = PrefetchManager(store, sample_dir)
    meta, created = mgr.get_or_create_session(seed=42, batch_size=3)
    assert created is True
    total = meta.total
    assert total == 4

    # Re-creating with same parameters returns the same session id.
    again, created2 = mgr.get_or_create_session(42, 3)
    assert again.session_id == meta.session_id and created2 is False

    batch0 = mgr.get_next_batch(meta.session_id)
    assert batch0.batch_idx == 0

    # Confirming out of order is rejected and does not move the cursor.
    status, nxt = mgr.confirm(meta.session_id, 1)
    assert status == "gap" and nxt == 0

    # Duplicate of an *unconfirmed* batch is also a gap (nothing to repeat).
    status, nxt = mgr.confirm(meta.session_id, 5)
    assert status == "gap"

    status, nxt = mgr.confirm(meta.session_id, 0)
    assert status == "ok" and nxt == 1

    # Repeated confirmation must never skip a batch.
    status, nxt = mgr.confirm(meta.session_id, 0)
    assert status == "duplicate" and nxt == 1

    # Next delivery is batch 1.
    batch1 = mgr.get_next_batch(meta.session_id)
    assert batch1.batch_idx == 1

    # Simulate restart: new manager, same DB and images.
    mgr.shutdown()
    store.close()
    store2 = Store(db_path)
    mgr2 = PrefetchManager(store2, sample_dir)
    mgr2.restore()
    meta2 = mgr2.get_meta(meta.session_id)
    assert meta2 is not None and meta2.next_batch == 1

    rebuilt = mgr2.get_next_batch(meta.session_id)
    assert rebuilt.batch_idx == 1
    assert rebuilt.sha256 == batch1.sha256
    for x, y in zip(rebuilt.items, batch1.items):
        assert x.png_bytes == y.png_bytes and x.filename == y.filename
    mgr2.shutdown()
    store2.close()
    store.close()


def test_prefetch_two_slots_and_ordering_gate(sample_dir: Path, store: Store):
    # Slow builds: a batch takes 0.15s. Two workers => batch 0 and 1 run
    # concurrently; a third slot must not exist.
    mgr = PrefetchManager(store, sample_dir, build_delay=0.15)
    meta, _ = mgr.get_or_create_session(seed=7, batch_size=2)  # 5 batches
    sid = meta.session_id

    # Wait briefly for the pool to pick up work.
    deadline = time.time() + 2
    while time.time() < deadline:
        info = mgr.debug_slots(sid)
        states = {s["batch_idx"]: s["state"] for s in info["slots"]}
        if states.get(0) in ("ready", "running") and states.get(1) in (
            "ready",
            "running",
        ):
            break
        time.sleep(0.02)
    info = mgr.debug_slots(sid)
    idxs = sorted(s["batch_idx"] for s in info["slots"])
    assert idxs == [0, 1], "only current + one prefetch slot may exist"
    assert info["next_batch"] == 0

    # Even if batch 1 finishes first, GET must deliver batch 0.
    start = time.time()
    delivered = mgr.get_next_batch(sid)
    assert delivered.batch_idx == 0
    # Both ran in parallel on 2 workers, so the first GET returns well under
    # two serial build times.
    assert time.time() - start < 0.25

    mgr.confirm(sid, 0)
    delivered2 = mgr.get_next_batch(sid)
    assert delivered2.batch_idx == 1
    mgr.shutdown()
    store.close()


def test_restore_blocks_only_session_with_changed_structure(
    sample_dir: Path, store: Store, db_path: Path
):
    # Two sessions on the same dataset.
    mgr = PrefetchManager(store, sample_dir)
    meta_a, _ = mgr.get_or_create_session(seed=4, batch_size=2)
    meta_b, _ = mgr.get_or_create_session(seed=8, batch_size=3)
    mgr.get_next_batch(meta_a.session_id)
    mgr.confirm(meta_a.session_id, 0)
    mgr.shutdown()
    store.close()

    # Remove an image: the structure changes, but startup must NOT fail —
    # only sessions that are actually fetched get a structure error.
    (sample_dir / "sample_00.png").unlink()
    store2 = Store(db_path)
    mgr2 = PrefetchManager(store2, sample_dir)
    mgr2.restore()  # no exception: the process starts
    assert mgr2.get_meta(meta_a.session_id) is not None
    assert mgr2.get_meta(meta_b.session_id) is not None
    with pytest.raises(DatasetStructureError):
        mgr2.get_next_batch(meta_a.session_id)
    with pytest.raises(DatasetStructureError):
        mgr2.get_next_batch(meta_b.session_id)
    mgr2.shutdown()
    store2.close()


def test_same_name_repair_survives_restart_with_same_session(
    sample_dir: Path, store: Store, db_path: Path
):
    from PIL import Image

    bad = sample_dir / "broken.jpg"
    bad.write_bytes(b"truncated" * 20)
    mgr = PrefetchManager(store, sample_dir)
    meta, _ = mgr.get_or_create_session(seed=11, batch_size=2)
    sid = meta.session_id
    original_id = sid

    files = sorted(p.name for p in sample_dir.iterdir())
    order = shuffled_order(len(files), 11)
    bad_idx = order.index(files.index("broken.jpg")) // 2
    for idx in range(bad_idx):
        mgr.get_next_batch(sid)
        mgr.confirm(sid, idx)

    with pytest.raises(BadImageError) as exc:
        mgr.get_next_batch(sid)
    assert exc.value.filenames == ["broken.jpg"]
    assert mgr.get_meta(sid).next_batch == bad_idx

    # Repair under the same name — note the replacement has a different size.
    Image.new("RGB", (256, 256), (10, 20, 30)).save(bad, format="PNG")
    ok = mgr.get_next_batch(sid)
    assert ok.batch_idx == bad_idx
    repaired_sig = [(i.filename, i.sha256, i.left, i.top) for i in ok.items]

    # Restart with the original SQLite file.
    mgr.shutdown()
    store.close()
    store2 = Store(db_path)
    mgr2 = PrefetchManager(store2, sample_dir)
    mgr2.restore()  # must not raise despite the size/content change
    meta2 = mgr2.get_meta(sid)
    assert meta2 is not None and meta2.session_id == original_id
    assert meta2.next_batch == bad_idx
    again = mgr2.get_next_batch(sid)
    assert again.batch_idx == bad_idx
    sig2 = [(i.filename, i.sha256, i.left, i.top) for i in again.items]
    assert sig2 == repaired_sig and again.sha256 == ok.sha256
    mgr2.shutdown()
    store2.close()


def test_unreported_same_name_swap_is_rejected_even_with_same_size(
    sample_dir: Path, store: Store
):
    from PIL import Image

    mgr = PrefetchManager(store, sample_dir)
    meta, _ = mgr.get_or_create_session(seed=23, batch_size=3)
    sid = meta.session_id

    # Pick a file that lands in batch 1 so batch 0 is unaffected.
    target = sample_dir / "sample_05.png"
    before = target.read_bytes()
    order = shuffled_order(len(sorted(sample_dir.iterdir())), 23)
    files = sorted(p.name for p in sample_dir.iterdir())
    target_pos = order.index(files.index("sample_05.png"))
    target_batch = target_pos // 3

    # Unaffected batches keep being served.
    if target_batch > 0:
        b0 = mgr.get_next_batch(sid)
        assert b0.batch_idx == 0
        assert all(i.filename != "sample_05.png" for i in b0.items)
        mgr.confirm(sid, 0)

    # Rewrite the file with different pixels but the exact same byte size.
    img = Image.new("RGB", (352, 320), (7, 7, 7))
    buf = __import__("io").BytesIO()
    img.save(buf, format="PNG", compress_level=6)
    payload = bytearray(buf.getvalue())
    if len(payload) < len(before):
        payload += b"\x00" * (len(before) - len(payload))
    target.write_bytes(bytes(payload[: len(before)]))
    assert target.stat().st_size == len(before)

    with pytest.raises(ImageChangedError) as exc:
        mgr.get_next_batch(sid)
    assert exc.value.changed == ["sample_05.png"]
    # Cursor stays at the batch that contains the swapped file.
    assert mgr.get_meta(sid).next_batch == target_batch

    # Reverting restores service at the same batch with deterministic bytes.
    target.write_bytes(before)
    rebuilt = mgr.get_next_batch(sid)
    assert rebuilt.batch_idx == target_batch
    mgr.shutdown()
    store.close()


def test_only_session_that_reported_bad_may_replace(sample_dir: Path, store: Store):
    from PIL import Image

    bad = sample_dir / "broken.jpg"
    bad.write_bytes(b"truncated" * 20)

    mgr = PrefetchManager(store, sample_dir)
    # Session A hits the bad file; session B never touches it.
    meta_a, _ = mgr.get_or_create_session(seed=11, batch_size=2)
    meta_b, _ = mgr.get_or_create_session(seed=31, batch_size=2)
    sid_a, sid_b = meta_a.session_id, meta_b.session_id

    files = sorted(p.name for p in sample_dir.iterdir())
    order_a = shuffled_order(len(files), 11)
    bad_idx_a = order_a.index(files.index("broken.jpg")) // 2
    for idx in range(bad_idx_a):
        mgr.get_next_batch(sid_a)
        mgr.confirm(sid_a, idx)
    with pytest.raises(BadImageError):
        mgr.get_next_batch(sid_a)

    order_b = shuffled_order(len(files), 31)
    bad_idx_b = order_b.index(files.index("broken.jpg")) // 2
    # Advance B to the batch containing the replaced file (all prior batches
    # are unaffected and keep serving normally).
    for idx in range(bad_idx_b):
        mgr.get_next_batch(sid_b)
        mgr.confirm(sid_b, idx)

    Image.new("RGB", (256, 256), (4, 5, 6)).save(bad, format="PNG")

    # A reported the file as bad: repair is accepted.
    ok = mgr.get_next_batch(sid_a)
    assert ok.batch_idx == bad_idx_a

    # B never reported it: the same replacement is a drift error, cursor held.
    with pytest.raises(ImageChangedError) as exc:
        mgr.get_next_batch(sid_b)
    assert exc.value.changed == ["broken.jpg"]
    assert mgr.get_meta(sid_b).next_batch == bad_idx_b
    mgr.shutdown()
    store.close()


def test_legacy_database_without_baselines_resumes(
    sample_dir: Path, db_path: Path
):
    # Hand-build a database in the pre-upgrade shape: only the two original
    # tables, with a name+size manifest and no baseline/bad-file tables.
    import sqlite3

    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE sessions (
            session_id TEXT PRIMARY KEY, seed INTEGER NOT NULL,
            batch_size INTEGER NOT NULL, manifest TEXT NOT NULL,
            next_batch INTEGER NOT NULL DEFAULT 0, total_batches INTEGER NOT NULL,
            created_at TEXT NOT NULL DEFAULT (datetime('now')));
        CREATE TABLE confirmations (
            session_id TEXT NOT NULL, batch_idx INTEGER NOT NULL,
            confirmed_at TEXT NOT NULL DEFAULT (datetime('now')),
            PRIMARY KEY (session_id, batch_idx));
        """
    )
    legacy_manifest = "legacy-name-size-hash"
    conn.execute(
        "INSERT INTO sessions VALUES ('legacysid0000000', 42, 3, ?, 1, 4, "
        "datetime('now'))",
        (legacy_manifest,),
    )
    conn.execute(
        "INSERT INTO confirmations(session_id, batch_idx) VALUES "
        "('legacysid0000000', 0)"
    )
    conn.commit()
    conn.close()

    store = Store(db_path)  # schema migration adds the new tables
    mgr = PrefetchManager(store, sample_dir)
    mgr.restore()
    meta = mgr.get_meta("legacysid0000000")
    assert meta is not None and meta.next_batch == 1
    # Manifest is upgraded in place; the original session id is retained.
    assert meta.manifest == manifest_hex(sample_dir)
    batch = mgr.get_next_batch("legacysid0000000")
    assert batch.batch_idx == 1 and len(batch.items) == 3

    # A normal, unchanged fetch afterwards must not trip any drift check.
    again = mgr.get_next_batch("legacysid0000000")
    assert again.sha256 == batch.sha256
    mgr.shutdown()
    store.close()


def test_manifest_is_name_only_and_ignores_sizes(sample_dir: Path):
    m1 = manifest_hex(sample_dir)
    target = sample_dir / "sample_00.png"
    original = target.read_bytes()
    try:
        target.write_bytes(original + b"padding-bytes-change-the-size")
        assert manifest_hex(sample_dir) == m1
        assert content_hashes(sample_dir)["sample_00.png"] != __import__(
            "hashlib"
        ).sha256(original).hexdigest()
    finally:
        target.write_bytes(original)


def test_bad_batch_retries_after_repair(sample_dir: Path, store: Store):
    bad = sample_dir / "broken.jpg"
    bad.write_bytes(b"truncated" * 20)
    mgr = PrefetchManager(store, sample_dir)
    meta, _ = mgr.get_or_create_session(seed=11, batch_size=2)
    sid = meta.session_id

    # Find the batch containing the bad file via the permutation.
    files = sorted(p.name for p in sample_dir.iterdir())
    order = shuffled_order(len(files), 11)
    bad_idx = order.index(files.index("broken.jpg")) // 2

    if bad_idx != 0:
        for idx in range(bad_idx):
            mgr.get_next_batch(sid)
            mgr.confirm(sid, idx)

    with pytest.raises(BadImageError):
        mgr.get_next_batch(sid)
    # Cursor untouched.
    assert mgr.get_meta(sid).next_batch == bad_idx

    # Repair: replace with a valid generated PNG under the same name.
    from PIL import Image

    Image.new("RGB", (256, 256), (10, 20, 30)).save(bad, format="PNG")
    ok = mgr.get_next_batch(sid)  # retry same batch
    assert ok.batch_idx == bad_idx
    assert all(i.filename != "broken.jpg" or i.png_bytes for i in ok.items)
    mgr.shutdown()
    store.close()
