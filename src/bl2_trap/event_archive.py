"""Incremental, complete event-table export for large Monte Carlo runs."""

from __future__ import annotations

import gzip
import os
from pathlib import Path
from typing import TextIO

import pandas as pd


class EventArchiveWriter:
    """Write every event batch to one atomic gzip-compressed CSV archive.

    Only one vector batch is resident while writing, so the interactive plotting
    sample can remain small without truncating the downloadable scientific event
    table. The temporary file is published only after a successful simulation.
    """

    def __init__(
        self,
        directory: str | Path,
        file_stem: str,
        *,
        compression_level: int = 1,
    ) -> None:
        if not 0 <= compression_level <= 9:
            raise ValueError("compression_level must lie between 0 and 9")
        safe_stem = "".join(
            character for character in file_stem if character.isalnum() or character in "-_"
        )
        if not safe_stem:
            raise ValueError("event archive file stem is empty")
        destination = Path(directory)
        destination.mkdir(parents=True, exist_ok=True)
        self.path = destination / f"{safe_stem}_events.csv.gz"
        self.temporary_path = destination / f".{safe_stem}_events.csv.gz.part"
        self._handle: TextIO = gzip.open(  # noqa: SIM115  # type: ignore[assignment]
            self.temporary_path,
            mode="wt",
            encoding="utf-8",
            newline="",
            compresslevel=compression_level,
        )
        self._columns: tuple[str, ...] | None = None
        self.rows = 0
        self._closed = False

    def write(self, frame: pd.DataFrame) -> None:
        if self._closed:
            raise RuntimeError("event archive is already closed")
        if frame.empty:
            return
        columns = tuple(str(column) for column in frame.columns)
        if self._columns is None:
            self._columns = columns
        elif columns != self._columns:
            raise ValueError("event archive columns changed between vector batches")
        frame.to_csv(self._handle, index=False, header=self.rows == 0, lineterminator="\n")
        self.rows += int(len(frame))

    def finalize(self) -> Path:
        if self._closed:
            raise RuntimeError("event archive is already closed")
        self._handle.close()
        self._closed = True
        os.replace(self.temporary_path, self.path)
        return self.path

    def abort(self) -> None:
        if not self._closed:
            self._handle.close()
            self._closed = True
        self.temporary_path.unlink(missing_ok=True)
