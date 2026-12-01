import json
import logging
import os
import tempfile
from pathlib import Path
from uuid import uuid4


logger = logging.getLogger(__name__)


def _is_incomplete_json(exc: json.JSONDecodeError) -> bool:
    suffix = exc.doc[exc.pos:]
    if exc.pos >= len(exc.doc.rstrip()) or exc.msg.startswith("Unterminated string"):
        return True
    if exc.msg == "Invalid \\uXXXX escape":
        return (suffix.startswith("u") and len(suffix) <= 5
                and all(char in "0123456789abcdefABCDEF" for char in suffix[1:]))
    if (exc.msg == "Expecting value"
            and suffix in ("t", "tr", "tru", "f", "fa", "fal", "fals", "n", "nu", "nul", "-")):
        return True
    return (
        exc.msg == "Expecting ',' delimiter"
        and exc.pos > 0 and exc.doc[exc.pos - 1].isdigit()
        and suffix in (".", "e", "E", "e+", "e-", "E+", "E-")
    )


def _is_incomplete_utf8_json(line: bytes, exc: UnicodeDecodeError) -> bool:
    if exc.reason != "unexpected end of data":
        return False
    try:
        prefix = line[:exc.start].decode("utf-8")
        # Check the JSON prefix with a complete character in place of the truncated bytes.
        json.loads(prefix + "\ufffd")
    except UnicodeDecodeError:
        return False
    except json.JSONDecodeError as json_exc:
        return _is_incomplete_json(json_exc)
    return False


def atomic_json(path: Path, value: dict) -> None:
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, delete=False
        ) as file:
            temporary = Path(file.name)
            json.dump(value, file, ensure_ascii=False, indent=2, allow_nan=False)
            file.write("\n")
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


class RunCheckpoint:
    def __init__(self, path: Path, manifest: dict, resume: bool, extra_paths=()):
        self.path = path
        self.manifest_path = path.with_name(path.stem + ".manifest.json")
        self.lock_path = path.with_name(path.stem + ".lock")
        self.manifest = manifest
        self.resume = resume
        self.extra_paths = tuple(extra_paths)
        self._lock_file = None
        self._tail = b""
        self._valid_size = 0
        self._needs_newline = False
        self.is_resume = False

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock_file = self.lock_path.open("a+b")
        try:
            self._lock()
        except BaseException:
            self._lock_file.close()
            self._lock_file = None
            raise
        try:
            artifacts_exist = self.path.exists() or any(
                path.exists() for path in self.extra_paths
            )
            if not self.resume and (self.manifest_path.exists() or artifacts_exist):
                raise FileExistsError("Run artifacts already exist; resume is disabled")
            if self.manifest_path.exists():
                self.is_resume = True
                try:
                    with self.manifest_path.open(encoding="utf-8") as file:
                        existing = json.load(file)
                except (ValueError, UnicodeError):
                    raise ValueError("Run manifest is malformed") from None
                if existing != self.manifest:
                    raise ValueError("Run manifest is incompatible with current execution")
                if not self.path.exists() and any(path.exists() for path in self.extra_paths):
                    raise ValueError("Run summary exists without its checkpoint")
            else:
                if artifacts_exist:
                    raise ValueError("Run checkpoint exists without a manifest")
                atomic_json(self.manifest_path, self.manifest)
            return self
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def _lock(self):
        if os.name == "nt":
            import msvcrt

            self._lock_file.seek(0)
            try:
                msvcrt.locking(self._lock_file.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError:
                raise RuntimeError("Run checkpoint is locked by another execution") from None
        else:
            import fcntl

            try:
                fcntl.flock(self._lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError("Run checkpoint is locked by another execution") from None

    def __exit__(self, exc_type, exc, traceback):
        if self._lock_file is not None:
            if os.name == "nt":
                import msvcrt

                self._lock_file.seek(0)
                msvcrt.locking(self._lock_file.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(self._lock_file.fileno(), fcntl.LOCK_UN)
            self._lock_file.close()
            self._lock_file = None

    def read_records(self) -> list[dict]:
        if not self.path.exists():
            return []
        data = self.path.read_bytes()
        lines = data.splitlines(keepends=True)
        records = []
        offset = 0
        for index, line in enumerate(lines):
            try:
                record = json.loads(line)
            except (ValueError, UnicodeError) as exc:
                incomplete = (
                    isinstance(exc, json.JSONDecodeError) and _is_incomplete_json(exc)
                ) or (
                    isinstance(exc, UnicodeDecodeError) and _is_incomplete_utf8_json(line, exc)
                )
                if (index == len(lines) - 1 and not line.endswith(b"\n")
                        and line.lstrip().startswith(b"{") and incomplete):
                    self._tail = line
                    self._valid_size = offset
                    break
                raise ValueError("Checkpoint contains malformed JSON") from None
            if not isinstance(record, dict):
                raise ValueError("Checkpoint record must be an object")
            records.append(record)
            offset += len(line)
        if lines and not self._tail and not lines[-1].endswith(b"\n"):
            self._needs_newline = True
        return records

    def prepare_append(self):
        if self._tail:
            backup = self.path.with_name(self.path.name + ".partial-" + uuid4().hex)
            with backup.open("xb") as file:
                file.write(self._tail)
                file.flush()
                os.fsync(file.fileno())
            with self.path.open("r+b") as file:
                file.truncate(self._valid_size)
                file.flush()
                os.fsync(file.fileno())
            logger.warning("Incomplete checkpoint tail preserved separately and removed")
            self._tail = b""
        if self._needs_newline:
            with self.path.open("ab") as file:
                file.write(b"\n")
                file.flush()
                os.fsync(file.fileno())
            self._needs_newline = False

    def append(self, record: dict):
        with self.path.open("a", encoding="utf-8", newline="\n") as file:
            file.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
            file.flush()
            os.fsync(file.fileno())
