"""Explicit removal of embedded cloud media from durable attempt records."""
from __future__ import annotations

import base64
import os
import sqlite3
from dataclasses import replace

from . import _durability as disk
from .domain import ErrorCode, Problem, ProviderFailure, Sha256, json_bytes
from .request_payload import recipe


def compact(store, *, vacuum=False):
    from .jobs import AttemptRecord

    before = store.database.stat().st_size
    reclaimed, count = 0, 0
    with store._transaction() as connection:
        rows = connection.execute("SELECT ordinal, id, record FROM attempts ORDER BY ordinal")
        for row in rows:
            try:
                original = row["record"]
                attempt = AttemptRecord.from_bytes(original)
                snapshot = attempt.request
                if "payload_base64" not in snapshot:
                    continue
                body = base64.b64decode(snapshot["payload_base64"], validate=True)
                if str(Sha256.of(body)) != snapshot["payload_sha256"]:
                    raise ValueError("Legacy snapshot payload digest differs")
                try:
                    saved = recipe(body, snapshot["headers"]["Content-Type"],
                                   plan=f"records/{snapshot['plan_id']}.json", chunk_id=snapshot["chunk"]["id"])
                except (KeyError, UnicodeError) as exc:
                    raise ValueError("Legacy snapshot lacks valid regeneration metadata") from exc
                request = {key: value for key, value in snapshot.items() if key != "payload_base64"}
                request.update(payload_bytes=len(body), payload_recipe=saved)
                compacted = replace(attempt, request=request, request_storage_sha256=Sha256.of(json_bytes(request)))
                encoded = compacted.to_bytes()
                reclaimed += len(original) - len(encoded)
                connection.execute("UPDATE attempts SET record=? WHERE ordinal=?", (encoded, row["ordinal"]))
                count += 1
            except sqlite3.Error as exc:
                raise ProviderFailure(Problem.make(ErrorCode.STORAGE_FAILURE,
                    f"Attempt {row['id']} could not be compacted", arguments={"attempt_id": row["id"]})) from exc
            except (ValueError, TypeError, KeyError, AttributeError) as exc:
                raise ValueError(f"Attempt {row['id']} could not be compacted: {exc}") from exc
        if count:
            connection.execute("PRAGMA user_version=2")
    if vacuum:
        with store._connection() as connection:
            connection.execute("VACUUM")
        descriptor = disk.open_regular(store._directory, "jobs.sqlite3")
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
        os.fsync(store._directory)
    with store._connection() as connection:
        page_size = connection.execute("PRAGMA page_size").fetchone()[0]
        free_pages = connection.execute("PRAGMA freelist_count").fetchone()[0]
    after = store.database.stat().st_size
    return {"schema": "ai-transcribe-job-compaction/1", "attempts_compacted": count,
            "record_bytes_reclaimed": reclaimed, "database_bytes_before": before,
            "database_bytes_after": after, "database_bytes_reclaimed": before - after,
            "free_page_bytes": free_pages * page_size, "vacuum_performed": vacuum,
            "vacuum_needed": free_pages > 0}
