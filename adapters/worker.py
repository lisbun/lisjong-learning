"""Host-side lifecycle of the Rust worker: spawn, deadlines, kill and reap. Stdlib only.

`worker` is the command prefix of the worker executable, normally `(path_to_binary,)`.
The subcommand and its arguments are appended here. No shell is used.
"""

import math
import os
import queue
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Sequence
from pathlib import Path

from .discard_policy import C0, C2, C3, V1, V2, DiscardPolicy, Version, check_model

MAX_RESPONSE = 8192


class WorkerError(RuntimeError):
    """The worker broke the protocol, exited, or exceeded a limit. Never retried."""


def _environment() -> dict[str, str]:
    # The worker reads no variables. Windows needs SYSTEMROOT to start a process.
    return {k: os.environ[k] for k in ("SYSTEMROOT",) if k in os.environ}


def _stderr_tail(file) -> str:
    file.seek(0)
    return file.read(512).decode("ascii", "replace").strip()


def _kill(proc: subprocess.Popen) -> None:
    # Popen.kill() polls first and would reap the child without its resource usage.
    if proc.returncode is None:
        if hasattr(os, "wait4"):
            os.kill(proc.pid, signal.SIGKILL)
        else:
            proc.kill()


def _reap(proc: subprocess.Popen, timeout: float | None = None):
    """Wait for exit and set returncode. Return the child's own rusage (POSIX) or None."""
    if proc.returncode is not None:
        return None
    if not hasattr(os, "wait4"):
        proc.wait(timeout)
        return None
    deadline = None if timeout is None else time.monotonic() + timeout
    while True:
        pid, status, usage = os.wait4(proc.pid, 0 if deadline is None else os.WNOHANG)
        if pid:
            proc.returncode = os.waitstatus_to_exitcode(status)
            return usage
        if time.monotonic() >= deadline:
            raise subprocess.TimeoutExpired(proc.args, timeout)
        time.sleep(0.005)


def usage_summary(usage) -> dict | None:
    """CPU seconds and peak RSS bytes of one reaped worker process.

    On Linux the peak includes the host image the child was forked from before exec,
    so it is an upper bound on the worker's own memory.
    """
    if usage is None:
        return None
    scale = 1 if sys.platform == "darwin" else 1024
    return {
        "cpu_seconds": usage.ru_utime + usage.ru_stime,
        "peak_rss_bytes": usage.ru_maxrss * scale,
    }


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
        self.usage: dict | None = None  # CPU and peak RSS after exit; see usage_summary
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
        _kill(self._proc)
        self.usage = usage_summary(_reap(self._proc))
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
            self.usage = usage_summary(_reap(self._proc, self._timeout))
            code = self._proc.returncode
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
        compare_parent: bool = False,
    ):
        check_model(model, expected_sha256)  # before spawning anything
        self.process = ScoreProcess(worker, timeout=timeout, record=record)
        try:
            self._policy = DiscardPolicy(
                parent,
                model,
                expected_sha256,
                self.process,
                self.process,
                compare_parent=compare_parent,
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

    @property
    def usage(self) -> dict | None:
        """CPU seconds and peak RSS (see usage_summary), once closed or aborted."""
        return self.process.usage

    def __enter__(self):
        return self

    def __exit__(self, kind, value, traceback):
        self.process.__exit__(kind, value, traceback)


def _feed(stream, data: bytes) -> None:
    try:
        stream.write(data)
        stream.close()
    except (OSError, ValueError):
        pass  # the child exited or was killed; its status decides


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
    usage: dict | None = None,
    version: Version = V1,
    stats: dict | None = None,
) -> bytes:
    """Run `fit` once on the exact rows and return the new model bytes.

    `version` selects the subcommand, row prefix and model header (default v1, the
    initial-run contract). Rows of another version are refused before any process.

    If `usage` is a dict, it receives the child's CPU seconds and peak RSS
    (see usage_summary), also when the fit fails or is stopped.

    The batch versions C0 / C2 (Issue #19) and C3 (Issue #25) also print one `FIT1`
    record; it must be exact and, if `stats` is a dict, is stored there (iterations,
    backtracks, objective, max_gradient). v1 / v2 output stays discarded.

    The child writes into a private directory; `path` appears only after a clean exit
    and is never replaced. CPU and address-space limits (Linux) are set on the child
    before any input is sent; the worker does no work until it reads its rows.
    """
    path = Path(path)
    if not rows or timeout <= 0:
        raise ValueError("training rows and a positive timeout are required")
    if version not in (V1, V2, C0, C2, C3):
        raise ValueError("unknown worker protocol version")
    batch = version in (C0, C2, C3)
    if any(not r.startswith(version.label) or not r.endswith(b"\n") for r in rows):
        raise ValueError("training rows must be newline-terminated rows of the version")
    if path.exists():
        raise FileExistsError("model path already exists")
    limited = _limits_supported(cpu_seconds, memory_bytes)
    with (
        tempfile.TemporaryDirectory(dir=path.parent) as private,
        tempfile.TemporaryFile() as stderr,
        tempfile.TemporaryFile() as stdout,
    ):
        staged = Path(private, "model")
        proc = subprocess.Popen(
            [*worker, version.fit_command, os.fspath(staged), str(len(rows))],
            stdin=subprocess.PIPE,
            stdout=stdout if batch else subprocess.DEVNULL,
            stderr=stderr,
            env=_environment(),
        )
        writer = threading.Thread(
            target=_feed, args=(proc.stdin, b"".join(rows)), daemon=True
        )
        spent = None
        try:
            if limited:
                _apply_limits(proc.pid, cpu_seconds, memory_bytes)
            writer.start()
            spent = _reap(proc, timeout)
        except subprocess.TimeoutExpired:
            _kill(proc)
            spent = _reap(proc)
            raise WorkerError("fit exceeded its deadline") from None
        except BaseException:
            _kill(proc)
            spent = _reap(proc)
            raise
        finally:
            if usage is not None:
                usage.update(usage_summary(spent) or {})
            if writer.ident is not None:
                writer.join(timeout)
            try:
                proc.stdin.close()
            except OSError:
                pass
        if proc.returncode != 0:
            raise WorkerError(
                f"fit exited with status {proc.returncode}: {_stderr_tail(stderr)}"
            )
        if not staged.is_file():
            raise WorkerError("fit exited cleanly without a model")
        model = staged.read_bytes()
        if model.count(b"\n") != 1 or not model.startswith(version.model):
            raise WorkerError("fit produced an unexpected model encoding")
        if batch:
            stdout.seek(0)
            record = parse_fit_record(stdout.read(MAX_RESPONSE + 1))
            if stats is not None:
                stats.update(record)
        os.link(staged, path)  # fails if path exists; never overwrites
    return model


def parse_fit_record(data: bytes) -> dict:
    """The exact `FIT1` line of a batch fit; anything else is a worker error."""
    names = ("iterations", "backtracks", "objective", "max_gradient")
    fields = data.split(b" ")
    if (
        len(data) > MAX_RESPONSE
        or data.count(b"\n") != 1
        or not data.endswith(b"\n")
        or len(fields) != 5
        or fields[0] != b"FIT1"
    ):
        raise WorkerError("fit produced an unexpected record")
    record = {}
    for name, field in zip(names, fields[1:]):
        key, sep, value = field.rstrip(b"\n").decode("ascii", "replace").partition("=")
        if key != name or not sep:
            raise WorkerError("fit produced an unexpected record")
        try:
            record[name] = int(value) if name in names[:2] else float(value)
        except ValueError:
            raise WorkerError("fit produced an unexpected record") from None
        if (name in names[:2] and value != str(record[name])) or record[name] < 0:
            raise WorkerError("fit produced an unexpected record")
    if not all(map(math.isfinite, (record["objective"], record["max_gradient"]))):
        raise WorkerError("fit produced an unexpected record")
    return record
