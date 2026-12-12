"""Host-side lifecycle of the Rust worker: spawn, deadlines, kill and reap. Stdlib only.

`worker` is the command prefix of the worker executable, normally `(path_to_binary,)`.
The subcommand and its arguments are appended here. No shell is used.
"""

import os
import queue
import subprocess
import tempfile
import threading
from collections.abc import Sequence
from pathlib import Path

from .discard_policy import DiscardPolicy, check_model

MAX_RESPONSE = 8192


class WorkerError(RuntimeError):
    """The worker broke the protocol, exited, or exceeded a limit. Never retried."""


def _environment() -> dict[str, str]:
    # The worker reads no variables. Windows needs SYSTEMROOT to start a process.
    return {k: os.environ[k] for k in ("SYSTEMROOT",) if k in os.environ}


def _stderr_tail(file) -> str:
    file.seek(0)
    return file.read(512).decode("ascii", "replace").strip()


def _pump(stream, lines: queue.Queue) -> None:
    try:
        while True:
            line = stream.readline(MAX_RESPONSE + 1)
            lines.put(line)
            if not line.endswith(b"\n"):
                return  # EOF, or an oversized or truncated line
    except (OSError, ValueError):
        lines.put(b"")


class ScoreProcess:
    """One `score` process with one synchronous stream. Any failure kills it for good."""

    def __init__(self, worker: Sequence[str], *, timeout: float, record: bool = False):
        if not worker or timeout <= 0:
            raise ValueError("worker command and a positive timeout are required")
        self._timeout = timeout
        self._closed = False
        self.sent: list[bytes] | None = [] if record else None
        self._stderr = tempfile.TemporaryFile()
        try:
            self._proc = subprocess.Popen(
                [*worker, "score"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=self._stderr,
                env=_environment(),
            )
        except BaseException:
            self._stderr.close()
            raise
        self._lines = queue.Queue()
        self._thread = threading.Thread(
            target=_pump, args=(self._proc.stdout, self._lines), daemon=True
        )
        self._thread.start()

    @property
    def pid(self) -> int:
        return self._proc.pid

    @property
    def returncode(self) -> int | None:
        return self._proc.returncode

    def _require_open(self) -> None:
        if self._closed:
            raise WorkerError("worker stream already closed or aborted")

    def write(self, data: bytes) -> int:
        self._require_open()
        if not self._lines.empty():
            # Responses carry no request ID. A pending line could be taken as the next answer.
            self.abort()
            raise WorkerError("unsolicited worker output or exit")
        try:
            n = self._proc.stdin.write(data)
        except (OSError, ValueError) as error:
            self.abort()
            raise WorkerError("worker input closed") from error
        if self.sent is not None:
            self.sent.append(bytes(data))
        return n

    def flush(self) -> None:
        self._require_open()
        try:
            self._proc.stdin.flush()
        except (OSError, ValueError) as error:
            self.abort()
            raise WorkerError("worker input closed") from error

    def readline(self, limit: int) -> bytes:
        self._require_open()
        try:
            line = self._lines.get(timeout=self._timeout)
        except queue.Empty:
            self.abort()
            raise WorkerError("worker response deadline exceeded") from None
        if not line.endswith(b"\n") or len(line) > limit:
            self.abort()
            raise WorkerError("worker closed, or sent a truncated or oversized line")
        return line

    def _finish(self) -> None:
        for stream in (self._proc.stdin, self._proc.stdout):
            try:
                stream.close()
            except OSError:
                pass
        self._thread.join(self._timeout)
        self._stderr.close()

    def abort(self) -> None:
        """Kill and reap. Idempotent."""
        if self._closed:
            return
        self._closed = True
        if self._proc.poll() is None:
            self._proc.kill()
        self._proc.wait()
        self._finish()

    def close(self) -> None:
        """Graceful end: EOF to the worker, exit 0 within the deadline, no extra output."""
        if self._closed:
            return
        try:
            self._proc.stdin.close()
        except OSError:
            pass
        try:
            code = self._proc.wait(timeout=self._timeout)
        except subprocess.TimeoutExpired:
            self.abort()
            raise WorkerError("worker did not exit after end of input") from None
        self._thread.join(self._timeout)
        extra = []
        while not self._lines.empty():
            extra.append(self._lines.get_nowait())
        detail = _stderr_tail(self._stderr) if code else ""
        self._closed = True
        self._finish()
        if code != 0:
            raise WorkerError(f"worker exited with status {code}: {detail}")
        if extra != [b""]:
            raise WorkerError("unexpected worker output after the last response")

    def __enter__(self):
        return self

    def __exit__(self, kind, value, traceback):
        if kind is None:
            self.close()
        else:
            self.abort()


class WorkerPolicy:
    """`DiscardPolicy` over a supervised process. Errors (including the parent's) abort it."""

    def __init__(
        self,
        parent,
        model: bytes,
        expected_sha256: str,
        worker: Sequence[str],
        *,
        timeout: float,
        record: bool = False,
    ):
        check_model(model, expected_sha256)  # before spawning anything
        self.process = ScoreProcess(worker, timeout=timeout, record=record)
        try:
            self._policy = DiscardPolicy(
                parent, model, expected_sha256, self.process, self.process
            )
        except BaseException:
            self.process.abort()
            raise

    def choose_action_with_analysis(self, decision):
        self.process._require_open()
        try:
            return self._policy.choose_action_with_analysis(decision)
        except BaseException:
            self.process.abort()
            raise

    def choose_action(self, decision):
        return self.choose_action_with_analysis(decision).action

    def close(self) -> None:
        self.process.close()

    def __enter__(self):
        return self

    def __exit__(self, kind, value, traceback):
        self.process.__exit__(kind, value, traceback)


def _limits_supported(cpu_seconds: int | None, memory_bytes: int | None) -> bool:
    if (cpu_seconds, memory_bytes) == (None, None):
        return False
    try:
        import resource
    except ImportError:
        resource = None
    if not hasattr(resource, "prlimit"):
        raise OSError("process limits require Linux")
    return True


def _apply_limits(pid: int, cpu_seconds: int | None, memory_bytes: int | None):
    import resource

    if cpu_seconds is not None:
        resource.prlimit(pid, resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds))
    if memory_bytes is not None:
        resource.prlimit(pid, resource.RLIMIT_AS, (memory_bytes, memory_bytes))


def fit_model(
    worker: Sequence[str],
    rows: Sequence[bytes],
    path: Path,
    *,
    timeout: float,
    cpu_seconds: int | None = None,
    memory_bytes: int | None = None,
) -> bytes:
    """Run `fit` once on the exact rows and return the new model bytes.

    The child writes into a private directory; `path` appears only after a clean exit
    and is never replaced. CPU and address-space limits (Linux) are set on the child
    before any input is sent; the worker does no work until it reads its rows.
    """
    path = Path(path)
    if not rows or timeout <= 0:
        raise ValueError("training rows and a positive timeout are required")
    if any(not r.startswith(b"T1 ") or not r.endswith(b"\n") for r in rows):
        raise ValueError("training rows must be newline-terminated T1 rows")
    if path.exists():
        raise FileExistsError("model path already exists")
    limited = _limits_supported(cpu_seconds, memory_bytes)
    with (
        tempfile.TemporaryDirectory(dir=path.parent) as private,
        tempfile.TemporaryFile() as stderr,
    ):
        staged = Path(private, "model")
        proc = subprocess.Popen(
            [*worker, "fit", os.fspath(staged), str(len(rows))],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=stderr,
            env=_environment(),
        )
        try:
            if limited:
                _apply_limits(proc.pid, cpu_seconds, memory_bytes)
            proc.communicate(b"".join(rows), timeout=timeout)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
            raise WorkerError("fit exceeded its deadline") from None
        except BaseException:
            proc.kill()
            proc.wait()
            raise
        if proc.returncode != 0:
            raise WorkerError(
                f"fit exited with status {proc.returncode}: {_stderr_tail(stderr)}"
            )
        if not staged.is_file():
            raise WorkerError("fit exited cleanly without a model")
        model = staged.read_bytes()
        if model.count(b"\n") != 1 or not model.startswith(b"discard-linear-v1 "):
            raise WorkerError("fit produced an unexpected model encoding")
        os.link(staged, path)  # fails if path exists; never overwrites
    return model
