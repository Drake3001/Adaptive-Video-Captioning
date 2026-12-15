"""Private read snapshots of video files.

A snapshot is a path whose content cannot change while the pipeline reads
it, even if another pipeline or process publishes a new file under the same
name meanwhile (publishers replace files atomically with ``rename``).

- Preferred: a hard link (no data is copied). It shares the inode with the
  file it was taken from, so it assumes that nobody modifies published video
  files *in place* (truncating or writing into them); every writer in this
  package replaces them atomically instead.
- Where a link is impossible, a full copy is made into a new file created
  with ``O_EXCL`` and mode ``0600``; a failed copy removes only that new file.
- A file on a read-only filesystem cannot be replaced or modified at all, so
  its resolved real path is used directly and nothing is copied.

Symbolic links are always followed: a snapshot holds the file a link pointed
to when the snapshot was taken, never the link itself.
"""

from __future__ import annotations

import os
import shutil
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path

READ_PREFIX = ".read-"
"""Private read snapshots are ``.read-<random>{ext}``: hidden, short and unique."""

COPY_CHUNK = 1024 * 1024


@dataclass(frozen=True)
class Snapshot:
    path: Path
    owned: bool
    """Whether :func:`remove_snapshot` deletes ``path`` (``False`` for a read-only original)."""
    temp_dir: Path | None = None
    """Private directory holding ``path``, removed with it."""


def snapshot_name(suffix: str) -> str:
    return f"{READ_PREFIX}{uuid.uuid4().hex[:16]}{suffix}"


def private_copy(source: int, target: Path) -> None:
    """Copy the open file ``source`` (a descriptor) into the new file ``target``.

    ``target`` is created exclusively with mode ``0600`` (an existing file is
    never overwritten: ``FileExistsError``). If the copy fails, ``target`` is
    removed again; nothing else is touched.
    """
    fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "wb") as out, os.fdopen(os.dup(source), "rb") as src:
            src.seek(0)
            shutil.copyfileobj(src, out, COPY_CHUNK)
            out.flush()
            os.fsync(out.fileno())
    except BaseException:
        target.unlink(missing_ok=True)
        raise


def snapshot_of_private_file(source: Path, target: Path) -> None:
    """Make the new file ``target`` hold ``source``'s bytes: a hard link, or a
    ``0600`` copy where links are unsupported. ``source`` must be a private
    file nobody else writes (e.g. a download's temporary file)."""
    try:
        os.link(source, target)
        return
    except (FileExistsError, FileNotFoundError):
        raise
    except OSError:
        pass
    with open(source, "rb") as src:
        private_copy(src.fileno(), target)


def snapshot_for_read(source: Path, directory: Path) -> Snapshot:
    """A snapshot of the existing file ``source`` (symlinks followed) that
    needs no write access when ``directory`` (where ``source`` lives) is
    read-only.

    1. A hard link in ``directory``.
    2. If that is impossible and the file lies on a read-only filesystem, its
       real path (nothing can change it there; no copy).
    3. Otherwise a ``0600`` copy in ``directory``, or, if ``directory`` is not
       writable, in a new private temporary directory.

    Raises ``FileNotFoundError`` if ``source`` (or ``directory``) is missing.
    """
    linked = directory / snapshot_name(source.suffix)
    try:
        # The resolved file, never a symlink (``link`` does not follow it on
        # Linux). If it is replaced meanwhile, either version is a whole file.
        os.link(os.path.realpath(source), linked)
        return Snapshot(linked, owned=True)
    except FileNotFoundError:
        raise
    except OSError:
        pass

    with open(source, "rb") as src:
        opened = os.fstat(src.fileno())
        if is_read_only(src.fileno()):
            real = Path(os.path.realpath(source))
            current = os.stat(real)
            if (current.st_dev, current.st_ino) == (opened.st_dev, opened.st_ino):
                return Snapshot(real, owned=False)
        copied = directory / snapshot_name(source.suffix)
        try:
            private_copy(src.fileno(), copied)
            return Snapshot(copied, owned=True)
        except FileExistsError:
            raise
        except OSError:
            pass  # directory not writable: copy privately elsewhere
        temp_dir = Path(tempfile.mkdtemp(prefix="video-read-"))
        try:
            copied = temp_dir / snapshot_name(source.suffix)
            private_copy(src.fileno(), copied)
        except BaseException:
            shutil.rmtree(temp_dir, ignore_errors=True)
            raise
        return Snapshot(copied, owned=True, temp_dir=temp_dir)


def is_read_only(fd: int) -> bool:
    """Whether the open file ``fd`` lies on a filesystem mounted read-only."""
    try:
        return bool(os.fstatvfs(fd).f_flag & os.ST_RDONLY)
    except (OSError, AttributeError):
        return False


def remove_snapshot(snapshot: Snapshot) -> None:
    if not snapshot.owned:
        return
    snapshot.path.unlink(missing_ok=True)
    if snapshot.temp_dir is not None:
        shutil.rmtree(snapshot.temp_dir, ignore_errors=True)
