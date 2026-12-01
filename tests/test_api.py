"""HTTP-level tests against the FastAPI app via Starlette TestClient."""

import base64
import shutil
from pathlib import Path

import pytest
from starlette.testclient import TestClient


@pytest.fixture()
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    samples = tmp_path / "samples"
    shutil.copytree(Path(__file__).resolve().parent.parent / "samples", samples)
    db = tmp_path / "progress.db"
    monkeypatch.setenv("IMAGE_DIR", str(samples))
    monkeypatch.setenv("DB_PATH", str(db))
    return samples, db


@pytest.fixture()
def client(env):
    # Import after env vars are set; each test gets a fresh app instance.
    import importlib

    import app.main as main

    importlib.reload(main)
    with TestClient(main.app) as c:
        yield c


def _create(client: TestClient, seed: int = 42, batch_size: int = 3) -> dict:
    r = client.post("/sessions", json={"seed": seed, "batch_size": batch_size})
    assert r.status_code == 201, r.text
    return r.json()


def test_docs_and_health(client: TestClient):
    assert client.get("/health").json()["status"] == "ok"
    assert client.get("/docs").status_code == 200
    assert client.get("/openapi.json").status_code == 200


def test_full_flow_determinism_and_confirm_rules(client: TestClient):
    sess = _create(client)
    sid = sess["session_id"]
    assert sess["total_batches"] == 4

    r1 = client.get(f"/sessions/{sid}/batches/next")
    assert r1.status_code == 200
    b1 = r1.json()
    assert b1["batch_idx"] == 0 and len(b1["items"]) == 3
    # PNG magic bytes survive base64 transport.
    raw = base64.b64decode(b1["items"][0]["png_base64"])
    assert raw[:8] == b"\x89PNG\r\n\x1a\n"

    # Re-fetch without confirming returns the same batch with the same bytes.
    r1b = client.get(f"/sessions/{sid}/batches/next").json()
    assert r1b["batch_idx"] == 0
    assert r1b["batch_sha256"] == b1["batch_sha256"]

    # Gap confirmations are refused.
    r = client.post(f"/sessions/{sid}/confirm", json={"batch_idx": 2})
    assert r.status_code == 409 and r.json()["status"] == "gap"

    # Confirm batch 0, then a duplicate confirmation must not skip.
    r = client.post(f"/sessions/{sid}/confirm", json={"batch_idx": 0})
    assert r.status_code == 200 and r.json()["next_batch"] == 1
    r = client.post(f"/sessions/{sid}/confirm", json={"batch_idx": 0})
    assert r.status_code == 409
    body = r.json()
    assert body["status"] == "duplicate" and body["next_batch"] == 1

    # Next delivery is batch 1.
    b2 = client.get(f"/sessions/{sid}/batches/next").json()
    assert b2["batch_idx"] == 1

    # Unknown session -> 404.
    assert client.get("/sessions/nope/batches/next").status_code == 404
    assert client.post("/sessions/nope/confirm", json={"batch_idx": 0}).status_code == 404


def test_restart_resumes_with_identical_bytes(env, client: TestClient):
    samples, db = env
    sess = _create(client, seed=123, batch_size=4)
    sid = sess["session_id"]
    client.get(f"/sessions/{sid}/batches/next")
    client.post(f"/sessions/{sid}/confirm", json={"batch_idx": 0})
    pending = client.get(f"/sessions/{sid}/batches/next").json()
    assert pending["batch_idx"] == 1
    captured_sha = pending["batch_sha256"]
    captured_items = [(i["filename"], i["sha256"], i["crop_left"], i["crop_top"])
                      for i in pending["items"]]

    # Restart: drop the client (lifespan shutdown) and build a fresh app
    # against the same SQLite file and sample directory.
    client.__exit__(None, None, None)
    import importlib

    import app.main as main

    importlib.reload(main)
    with TestClient(main.app) as client2:
        # Same seed/batch size must resolve to the same session id.
        sess2 = client2.post(
            "/sessions", json={"seed": 123, "batch_size": 4}
        ).json()
        assert sess2["session_id"] == sid
        assert sess2["next_batch"] == 1
        again = client2.get(f"/sessions/{sid}/batches/next").json()
        assert again["batch_idx"] == 1
        assert again["batch_sha256"] == captured_sha
        rebuilt_items = [
            (i["filename"], i["sha256"], i["crop_left"], i["crop_top"])
            for i in again["items"]
        ]
        assert rebuilt_items == captured_items


def test_bad_image_422_reports_filename_and_retries(env, client: TestClient):
    samples, _ = env
    (samples / "broken.jpg").write_bytes(b"\xff\xd8\xff\xe0garbage" * 10)

    sess = _create(client, seed=5, batch_size=2)
    sid = sess["session_id"]
    # Advance until the batch containing broken.jpg is the current one.
    while True:
        r = client.get(f"/sessions/{sid}/batches/next")
        if r.status_code == 422:
            err = r.json()
            assert err["bad_images"] == ["broken.jpg"]
            break
        idx = r.json()["batch_idx"]
        client.post(f"/sessions/{sid}/confirm", json={"batch_idx": idx})

    detail = client.get(f"/sessions/{sid}").json()
    cursor_before = detail["next_batch"]

    # Retrying still fails while the file is broken; cursor never moves.
    assert client.get(f"/sessions/{sid}/batches/next").status_code == 422
    detail = client.get(f"/sessions/{sid}").json()
    assert detail["next_batch"] == cursor_before

    # Repair the file; retry now succeeds on the same batch.
    from PIL import Image

    Image.new("RGB", (256, 256), (1, 2, 3)).save(samples / "broken.jpg", format="PNG")
    r = client.get(f"/sessions/{sid}/batches/next")
    assert r.status_code == 200
    assert r.json()["batch_idx"] == cursor_before


def test_all_batches_confirmed_returns_409(client: TestClient):
    sess = _create(client, seed=1, batch_size=3)
    sid = sess["session_id"]
    total = sess["total_batches"]
    for idx in range(total):
        r = client.get(f"/sessions/{sid}/batches/next")
        assert r.status_code == 200 and r.json()["batch_idx"] == idx
        assert client.post(
            f"/sessions/{sid}/confirm", json={"batch_idx": idx}
        ).status_code == 200
    assert client.get(f"/sessions/{sid}/batches/next").status_code == 409


def test_repaired_bad_image_restarts_with_original_session(env, client: TestClient):
    samples, db = env
    from PIL import Image

    (samples / "broken.jpg").write_bytes(b"\xff\xd8\xff\xe0garbage" * 10)
    sess = _create(client, seed=5, batch_size=2)
    sid = sess["session_id"]
    while True:
        r = client.get(f"/sessions/{sid}/batches/next")
        if r.status_code == 422:
            assert r.json()["bad_images"] == ["broken.jpg"]
            break
        idx = r.json()["batch_idx"]
        client.post(f"/sessions/{sid}/confirm", json={"batch_idx": idx})
    cursor = client.get(f"/sessions/{sid}").json()["next_batch"]

    # Replace the bad file under the same name (different byte size).
    Image.new("RGB", (256, 256), (1, 2, 3)).save(
        samples / "broken.jpg", format="PNG"
    )
    fixed = client.get(f"/sessions/{sid}/batches/next")
    assert fixed.status_code == 200 and fixed.json()["batch_idx"] == cursor
    sig = [
        (i["filename"], i["sha256"], i["crop_left"], i["crop_top"])
        for i in fixed.json()["items"]
    ]

    # Restart against the same SQLite file: no manifest failure, same session
    # id, same cursor, byte-identical rebuilt batch.
    client.__exit__(None, None, None)
    import importlib

    import app.main as main

    importlib.reload(main)
    with TestClient(main.app) as client2:
        again_sess = client2.post(
            "/sessions", json={"seed": 5, "batch_size": 2}
        ).json()
        assert again_sess["session_id"] == sid
        assert again_sess["next_batch"] == cursor
        again = client2.get(f"/sessions/{sid}/batches/next")
        assert again.status_code == 200 and again.json()["batch_idx"] == cursor
        again_sig = [
            (i["filename"], i["sha256"], i["crop_left"], i["crop_top"])
            for i in again.json()["items"]
        ]
        assert again_sig == sig
        assert again.json()["batch_sha256"] == fixed.json()["batch_sha256"]


def test_same_size_swap_of_good_image_returns_409_and_holds_cursor(
    env, client: TestClient
):
    samples, _ = env
    from app.batching import shuffled_order

    sess = _create(client, seed=23, batch_size=3)
    sid = sess["session_id"]
    files = sorted(p.name for p in samples.iterdir())
    order = shuffled_order(len(files), 23)
    target_batch = order.index(files.index("sample_05.png")) // 3
    for idx in range(target_batch):
        client.get(f"/sessions/{sid}/batches/next")
        client.post(f"/sessions/{sid}/confirm", json={"batch_idx": idx})

    target = samples / "sample_05.png"
    original = target.read_bytes()
    from PIL import Image
    import io
    buf = io.BytesIO()
    Image.new("RGB", (352, 320), (9, 9, 9)).save(buf, format="PNG", compress_level=6)
    payload = bytearray(buf.getvalue())
    if len(payload) < len(original):
        payload += b"\x00" * (len(original) - len(payload))
    target.write_bytes(bytes(payload[: len(original)]))
    assert target.stat().st_size == len(original)  # same name AND same size

    r = client.get(f"/sessions/{sid}/batches/next")
    assert r.status_code == 409
    body = r.json()
    assert body["changed_images"] == ["sample_05.png"]
    assert client.get(f"/sessions/{sid}").json()["next_batch"] == target_batch

    # Revert: the original batch becomes fetchable again.
    target.write_bytes(original)
    ok = client.get(f"/sessions/{sid}/batches/next")
    assert ok.status_code == 200 and ok.json()["batch_idx"] == target_batch


def test_other_session_unaffected_by_swap(env, client: TestClient):
    samples, _ = env
    from app.batching import shuffled_order

    # Session A will contain sample_05.png in an early batch; session B uses a
    # different seed so that same batch index reads different files.
    sess_a = _create(client, seed=23, batch_size=3)
    sess_b = _create(client, seed=77, batch_size=3)
    sid_a, sid_b = sess_a["session_id"], sess_b["session_id"]

    files = sorted(p.name for p in samples.iterdir())
    order_a = shuffled_order(len(files), 23)
    target_batch = order_a.index(files.index("sample_05.png")) // 3
    for idx in range(target_batch):
        client.get(f"/sessions/{sid_a}/batches/next")
        client.post(f"/sessions/{sid_a}/confirm", json={"batch_idx": idx})

    target = samples / "sample_05.png"
    original = target.read_bytes()
    from PIL import Image

    Image.new("RGB", (352, 320), (3, 3, 3)).save(target, format="PNG")
    try:
        # A is blocked at the affected batch...
        r_a = client.get(f"/sessions/{sid_a}/batches/next")
        assert r_a.status_code == 409
        assert r_a.json()["changed_images"] == ["sample_05.png"]
        # ...while B keeps claiming its own, unaffected batches.
        r_b = client.get(f"/sessions/{sid_b}/batches/next")
        assert r_b.status_code == 200 and r_b.json()["batch_idx"] == 0
    finally:
        target.write_bytes(original)


def test_structural_change_blocks_session_but_not_startup(env):
    samples, db = env
    from fastapi import FastAPI
    from fastapi.testclient import TestClient as TC

    import app.main as main

    def make_app() -> FastAPI:
        # A fresh app with its own manager/store pair, avoiding the module
        # global that survives importlib.reload across tests.
        app = FastAPI(lifespan=_lifespan_factory(samples, db))
        app.router.routes.extend(main.app.routes)
        return app

    with TC(make_app()) as client:
        sid = _create(client, seed=4, batch_size=2)["session_id"]
        client.get(f"/sessions/{sid}/batches/next")
        client.post(f"/sessions/{sid}/confirm", json={"batch_idx": 0})

    (samples / "sample_00.png").unlink()
    # The app still starts; the error is deferred to fetch time.
    with TC(make_app()) as client2:
        assert client2.get("/health").status_code == 200
        r = client2.get(f"/sessions/{sid}/batches/next")
        assert r.status_code == 409
        assert r.json()["removed_images"] == ["sample_00.png"]


def _lifespan_factory(samples: Path, db: Path):
    from contextlib import asynccontextmanager

    from app.db import Store
    from app.prefetch import PrefetchManager

    @asynccontextmanager
    async def lifespan(app):
        import app.main as main

        main.manager = PrefetchManager(Store(db), samples)
        main.manager.restore()
        yield
        main.manager.shutdown()

    return lifespan
