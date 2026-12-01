"""Prefetch manager.

Concurrency model
-----------------
One process-wide pool of exactly two worker threads. Per session the manager
keeps at most two prepared batches: the current (next unconfirmed) batch and
the immediately following one. Both are submitted as soon as the session is
created or a confirmation lands, so the two workers can be busy with the
current and next batch simultaneously.

Delivery ordering
------------------
A batch is only ever returned for the session's ``next_batch`` cursor. If the
following batch finishes first it simply waits in its slot: a GET keeps
returning/blocking on the current batch until the training side confirms it
and the cursor advances.

Image-set change policy
-----------------------
Two distinct kinds of on-disk change are handled differently:

* **Structural change** (files added, removed or renamed): the deterministic
  shuffle/batch plan would shift, so the affected session is blocked. The
  block is per session — unrelated sessions keep serving — and it never
  prevents the process from starting.
* **Same-name replacement** (same filenames, different bytes): allowed only
  for files this session has itself reported as bad (HTTP 422). The repaired
  file is re-based to its new sha256 and the batch retries. Replacing a file
  the session never reported as bad — even with an identical filename and
  byte size — raises :class:`ImageChangedError` on the affected batch, names
  the changed files and leaves the cursor where it was.

Restart
-------
Prepared bytes live only in memory. On startup every persisted session is
restored from SQLite and its two upcoming batches are resubmitted; because the
engine is deterministic, the rebuilt bytes match the pre-restart bytes exactly.
A repaired bad image persists as the new baseline, so a restart no longer
trips over a manifest mismatch.
"""

from __future__ import annotations

import hashlib
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field

from .batching import (
    BadImageError,
    BatchResult,
    batch_file_names,
    build_batch,
    content_hashes,
    manifest_hex,
    total_batches,
)
from .db import Store

MAX_WORKERS = 2
PREFETCH_AHEAD = 1  # current batch + one batch ahead


def make_session_id(seed: int, batch_size: int, manifest: str) -> str:
    """Derive the session id.

    ``manifest`` is the structural (filename-only) fingerprint, so replacing a
    file in place under the same name — bad-image repair — keeps the id
    stable and the training side can keep using the original session.
    """
    raw = f"{seed}|{batch_size}|{manifest}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


class DatasetStructureError(RuntimeError):
    """Files were added/removed/renamed, so the batch plan no longer applies."""

    def __init__(self, session_id: str, added: list[str], removed: list[str]):
        super().__init__(
            f"dataset structure changed for session {session_id}: "
            f"added={sorted(added)} removed={sorted(removed)}"
        )
        self.session_id = session_id
        self.added = sorted(added)
        self.removed = sorted(removed)


class ImageChangedError(RuntimeError):
    """Same-name images changed without ever having been reported as bad.

    The affected session's cursor is not advanced. Files this session did
    report as bad are *not* included here: those replacements are accepted and
    re-based instead.
    """

    def __init__(self, session_id: str, changed: list[str]):
        super().__init__(
            f"images changed for session {session_id}: {sorted(changed)}"
        )
        self.session_id = session_id
        self.changed = sorted(changed)


@dataclass
class SessionMeta:
    session_id: str
    seed: int
    batch_size: int
    manifest: str
    total: int
    next_batch: int


@dataclass
class _SessionState:
    meta: SessionMeta
    lock: threading.Lock = field(default_factory=threading.Lock)
    # batch index -> in-flight or completed build future
    slots: dict[int, Future] = field(default_factory=dict)
    # Baseline content hash per filename; updated when a repair is accepted.
    baselines: dict[str, str] = field(default_factory=dict)
    # Files this session has reported as bad; the only files replaceable
    # under the same name without an ImageChangedError.
    bad_files: set[str] = field(default_factory=set)
    # When set, every batch fetch fails with DatasetStructureError.
    structure_error: DatasetStructureError | None = None


class PrefetchManager:
    def __init__(self, store: Store, image_dir, build_delay: float = 0.0):
        self._store = store
        self._image_dir = image_dir
        self._build_delay = build_delay
        self._pool = ThreadPoolExecutor(
            max_workers=MAX_WORKERS, thread_name_prefix="batch-worker"
        )
        self._sessions: dict[str, _SessionState] = {}
        self._table_lock = threading.Lock()

    # ------------------------------------------------------------------ setup

    def restore(self) -> None:
        """Recreate in-memory state for every persisted session.

        A changed sample set never aborts startup anymore. Sessions whose file
        list no longer matches are marked blocked and only fail when the
        training side actually asks them for a batch; every other session
        resumes normally.
        """
        current_manifest = manifest_hex(self._image_dir)
        current_names = set(content_hashes(self._image_dir))
        for row in self._store.list_sessions():
            state = self._load_state(row, current_manifest, current_names)
            self._sessions[state.meta.session_id] = state
            if state.structure_error is None:
                self._ensure_prefetch(state)

    def _load_state(
        self, row, current_manifest: str, current_names: set[str]
    ) -> _SessionState:
        sid = row["session_id"]
        meta = SessionMeta(
            session_id=sid,
            seed=row["seed"],
            batch_size=row["batch_size"],
            manifest=row["manifest"],
            total=row["total_batches"],
            next_batch=row["next_batch"],
        )
        state = _SessionState(meta=meta)
        stored_names = set(self._store.get_baselines(sid))

        if not stored_names:
            # Pre-upgrade database: no per-file baselines exist yet. Adopt the
            # current on-disk content as the baseline so an unchanged legacy
            # database resumes seamlessly, and upgrade the stored manifest to
            # the filename-based form.
            state.baselines = content_hashes(self._image_dir)
            self._store.set_baselines(sid, state.baselines)
            state.meta.manifest = current_manifest
            self._store.update_manifest(sid, current_manifest)
            return state

        if row["manifest"] != current_manifest or stored_names != current_names:
            state.structure_error = DatasetStructureError(
                sid,
                added=sorted(current_names - stored_names),
                removed=sorted(stored_names - current_names),
            )
            return state

        state.baselines = self._store.get_baselines(sid)
        state.bad_files = self._store.get_bad_files(sid)
        return state

    def shutdown(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)

    # ------------------------------------------------------------- sessions API

    def get_or_create_session(self, seed: int, batch_size: int) -> tuple[SessionMeta, bool]:
        manifest = manifest_hex(self._image_dir)
        session_id = make_session_id(seed, batch_size, manifest)
        with self._table_lock:
            state = self._sessions.get(session_id)
            if state is not None:
                return state.meta, False

            # Pre-upgrade databases hold ids derived from the old name+size
            # manifest, which can no longer be recomputed. Resume such a
            # session under its original id instead of opening a duplicate.
            legacy = self._resume_legacy_session(seed, batch_size)
            if legacy is not None:
                return legacy.meta, False

            total = total_batches(self._image_dir, batch_size)
            created = self._store.create_session(
                session_id, seed, batch_size, manifest, total
            )
            if created:
                baselines = content_hashes(self._image_dir)
                self._store.set_baselines(session_id, baselines)
            else:
                # Same id already persisted (e.g. another process created it).
                baselines = self._store.get_baselines(session_id)
            row = self._store.get_session(session_id)
            meta = self._meta_from_row(row)
            state = _SessionState(meta=meta, baselines=baselines)
            state.bad_files = self._store.get_bad_files(session_id)
            self._sessions[session_id] = state
            self._ensure_prefetch(state)
            return meta, True if created else False

    def _resume_legacy_session(self, seed: int, batch_size: int) -> _SessionState | None:
        """Find an in-memory pre-upgrade session whose id cannot be recomputed."""
        for state in self._sessions.values():
            meta = state.meta
            if (
                meta.seed == seed
                and meta.batch_size == batch_size
                and make_session_id(seed, batch_size, meta.manifest) != meta.session_id
            ):
                return state
        return None

    @staticmethod
    def _meta_from_row(row) -> SessionMeta:
        return SessionMeta(
            session_id=row["session_id"],
            seed=row["seed"],
            batch_size=row["batch_size"],
            manifest=row["manifest"],
            total=row["total_batches"],
            next_batch=row["next_batch"],
        )

    def get_meta(self, session_id: str) -> SessionMeta | None:
        state = self._sessions.get(session_id)
        return state.meta if state else None

    def list_sessions(self) -> list[SessionMeta]:
        with self._table_lock:
            return [s.meta for s in self._sessions.values()]

    # ------------------------------------------------------------- batch logic

    def _submit(self, state: _SessionState, idx: int) -> Future:
        meta = state.meta
        future = self._pool.submit(
            build_batch,
            self._image_dir,
            seed=meta.seed,
            batch_size=meta.batch_size,
            batch_idx=idx,
            build_delay=self._build_delay,
        )
        state.slots[idx] = future
        return future

    def _drop_slots(self, state: _SessionState) -> None:
        """Cancel/forget every cached build (used after on-disk changes)."""
        with state.lock:
            for future in state.slots.values():
                future.cancel()
            state.slots.clear()

    def _ensure_prefetch(self, state: _SessionState) -> None:
        """Guarantee valid futures for next_batch..next_batch+PREFETCH_AHEAD."""
        with state.lock:
            meta = state.meta
            want = range(meta.next_batch, min(meta.total, meta.next_batch + 1 + PREFETCH_AHEAD))
            for idx in want:
                future = state.slots.get(idx)
                # A failed build (e.g. corrupt file) is retried: drop the
                # dead future and resubmit the same deterministic batch.
                if future is not None and future.done() and future.exception() is not None:
                    del state.slots[idx]
                    future = None
                if future is None:
                    self._submit(state, idx)
            # Slots behind the cursor are no longer deliverable.
            for stale in [i for i in state.slots if i < meta.next_batch]:
                state.slots.pop(stale, None)

    def _validate_batch_files(self, state: _SessionState, batch_idx: int) -> None:
        """Validate the on-disk files this batch is about to be built from.

        Structural change -> :class:`DatasetStructureError` (session blocked).
        Same-name replacement of a file this session reported bad -> accepted,
        baseline re-based, cached builds dropped. Any other same-name
        replacement -> :class:`ImageChangedError`; the cursor stays put.
        """
        meta = state.meta
        current = content_hashes(self._image_dir)
        current_names = set(current)

        with state.lock:
            baseline_names = set(state.baselines)
            if baseline_names != current_names:
                err = DatasetStructureError(
                    meta.session_id,
                    added=sorted(current_names - baseline_names),
                    removed=sorted(baseline_names - current_names),
                )
                state.structure_error = err
                state.slots.clear()
                raise err

            names = batch_file_names(
                self._image_dir,
                seed=meta.seed,
                batch_size=meta.batch_size,
                batch_idx=batch_idx,
            )
            changed = [
                name for name in names
                if current[name] != state.baselines[name]
            ]
            if not changed:
                return

            repaired = [name for name in changed if name in state.bad_files]
            unauthorised = [name for name in changed if name not in state.bad_files]
            if unauthorised:
                # Cached futures predate the swap; drop them so a later fetch
                # rebuilds instead of delivering stale bytes.
                for future in state.slots.values():
                    future.cancel()
                state.slots.clear()
                raise ImageChangedError(meta.session_id, unauthorised)

            # Every changed file in this batch is a previously-reported bad
            # image: accept the repair and re-base to the new bytes.
            for name in repaired:
                state.baselines[name] = current[name]
                self._store.update_baseline(meta.session_id, name, current[name])
            for future in state.slots.values():
                future.cancel()
            state.slots.clear()

    def get_next_batch(self, session_id: str) -> BatchResult:
        """Block until the current (next unconfirmed) batch is ready.

        Raises KeyError for an unknown session, DatasetStructureError when the
        file set structure changed, ImageChangedError when an unreported image
        was replaced, and BadImageError when the batch contains undecodable
        images. None of these advance the cursor; the same batch is retried
        on the next call.
        """
        state = self._sessions.get(session_id)
        if state is None:
            raise KeyError(session_id)
        meta = state.meta
        with state.lock:
            if state.structure_error is not None:
                raise state.structure_error
            if meta.next_batch >= meta.total:
                raise StopIteration(session_id)

        self._validate_batch_files(state, meta.next_batch)
        self._ensure_prefetch(state)
        with state.lock:
            future = state.slots[meta.next_batch]
        # Block outside the session lock so confirms can proceed.
        try:
            result = future.result()  # re-raises BadImageError etc.
        except BadImageError as exc:
            # Remember exactly which files this session found bad, so only
            # those files may later be swapped under the same name.
            for name in exc.filenames:
                state.bad_files.add(name)
                self._store.add_bad_file(session_id, name)
            self._drop_slots(state)
            raise
        self._ensure_prefetch(state)  # resubmit any failed prefetch slot
        return result

    def confirm(self, session_id: str, batch_idx: int) -> tuple[str, int]:
        state = self._sessions.get(session_id)
        if state is None:
            return "unknown", -1
        status, new_next = self._store.confirm_batch(session_id, batch_idx)
        if status == "ok":
            with state.lock:
                state.meta.next_batch = new_next
            self._ensure_prefetch(state)
        return status, new_next

    def debug_slots(self, session_id: str) -> dict | None:
        """Inspect prefetch state (used by the test suite and /debug)."""
        state = self._sessions.get(session_id)
        if state is None:
            return None
        with state.lock:
            slots = []
            for idx, future in sorted(state.slots.items()):
                if future.cancelled():
                    phase = "cancelled"
                elif future.running():
                    phase = "running"
                elif future.done():
                    phase = "error" if future.exception() is not None else "ready"
                else:
                    phase = "queued"
                slots.append({"batch_idx": idx, "state": phase})
            return {
                "next_batch": state.meta.next_batch,
                "total_batches": state.meta.total,
                "slots": slots,
                "structure_error": (
                    str(state.structure_error)
                    if state.structure_error is not None
                    else None
                ),
                "bad_files": sorted(state.bad_files),
            }
