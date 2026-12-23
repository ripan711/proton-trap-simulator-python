from __future__ import annotations

import pandas as pd

from bl2_trap.event_archive import EventArchiveWriter


def test_complete_event_archive_streams_all_batches_atomically(tmp_path) -> None:
    first = pd.DataFrame({"proton_id": [1, 2], "status": ["trapped", "escaped_upstream"]})
    second = pd.DataFrame({"proton_id": [3, 4, 5], "status": ["trapped"] * 3})
    writer = EventArchiveWriter(tmp_path, "run-123")
    writer.write(first)
    writer.write(second)
    assert writer.rows == 5
    path = writer.finalize()
    assert path.is_file()
    restored = pd.read_csv(path, compression="gzip")
    assert restored.to_dict(orient="records") == pd.concat(
        [first, second], ignore_index=True
    ).to_dict(orient="records")


def test_aborted_event_archive_is_not_published(tmp_path) -> None:
    writer = EventArchiveWriter(tmp_path, "failed-run")
    writer.write(pd.DataFrame({"proton_id": [1], "status": ["invalid"]}))
    writer.abort()
    assert not writer.path.exists()
    assert not writer.temporary_path.exists()
