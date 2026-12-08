"""Release the Colab VM when the training queue is finished, without the colab CLI.

The CLI login expires about 16 h after it was made, so a long queue cannot rely on
`colab stop` at its end. Instead:

* scripts/queue_finalize.sh (run by `run_queue.sh --finalize`) copies the runs to Drive, checks
  them, deletes the credentials and finally writes the sentinel file /content/work/QUEUE_DONE;
* this module runs a watcher THREAD inside the Jupyter kernel. It is started once, by a cell sent
  with `colab exec` when the queue is launched (see README, section "Tự dừng VM"), and polls for
  the sentinel. A thread in the kernel is needed because ``google.colab.runtime.unassign()``
  finishes with a call to the notebook frontend channel, which a detached bash process lacks.

When the sentinel appears the watcher tries, in this order:

1. ``google.colab.runtime.unassign()``;
2. the HTTP call that function makes first: POST http://$TBE_RUNTIME_ADDR/unassign.

Each call runs in its own helper thread with a timeout, because an unanswered frontend request
would otherwise block for ever. If neither works the watcher only logs it and leaves the GPU idle
(Colab reclaims an idle VM after a while; the credentials are deleted by then).

Launch cell (kernel, not bash):

    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "colab_autostop", "/content/work/btl_nlp/scripts/colab_autostop.py")
    autostop = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(autostop)
    autostop.start()

Everything is logged to /content/work/autostop.log.
"""

from __future__ import annotations

import importlib
import os
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from pathlib import Path

DEFAULT_SENTINEL = "/content/work/QUEUE_DONE"
DEFAULT_LOG = "/content/work/autostop.log"

Strategy = tuple[str, Callable[[], object]]

_WATCHERS: dict[str, threading.Thread] = {}


def _make_logger(log_path: str | os.PathLike | None) -> Callable[[str], None]:
    def log(message: str) -> None:
        line = f"{time.strftime('%F %T')} autostop: {message}"
        print(line, flush=True)
        if log_path:
            try:
                with open(log_path, "a", encoding="utf-8") as handle:
                    handle.write(line + "\n")
            except OSError:
                pass

    return log


def unassign_with_colab_runtime() -> None:
    """Strategy 1: the documented API."""
    runtime = importlib.import_module("google.colab.runtime")
    runtime.unassign()


def unassign_with_http_post(timeout: float = 30.0) -> None:
    """Strategy 2: the request that runtime.unassign() sends to the runtime manager."""
    address = os.environ.get("TBE_RUNTIME_ADDR")
    if not address:
        raise RuntimeError("TBE_RUNTIME_ADDR is not set")
    request = urllib.request.Request(f"http://{address}/unassign", data=b"", method="POST")
    with urllib.request.urlopen(request, timeout=timeout) as response:
        if response.status != 200:
            raise RuntimeError(f"unassign POST answered HTTP {response.status}")


DEFAULT_STRATEGIES: tuple[Strategy, ...] = (
    ("google.colab.runtime.unassign()", unassign_with_colab_runtime),
    ("POST $TBE_RUNTIME_ADDR/unassign", unassign_with_http_post),
)


def _call_with_timeout(fn: Callable[[], object], timeout: float) -> tuple[str, str]:
    """Run fn in a daemon thread; return ("ok" | "error" | "timeout", detail)."""
    result: dict[str, str] = {}

    def target() -> None:
        try:
            fn()
            result["state"] = "ok"
        except BaseException as exc:  # noqa: BLE001 - report everything, never kill the watcher
            result["state"] = "error"
            result["detail"] = f"{type(exc).__name__}: {exc}"

    helper = threading.Thread(target=target, name="autostop-call", daemon=True)
    helper.start()
    helper.join(timeout)
    if helper.is_alive():
        return "timeout", f"no answer within {timeout:g} s"
    return result.get("state", "error"), result.get("detail", "")


def watch(
    sentinel: str | os.PathLike = DEFAULT_SENTINEL,
    *,
    poll_seconds: float = 30.0,
    max_wait_seconds: float | None = None,
    settle_seconds: float = 5.0,
    call_timeout: float = 120.0,
    verify_seconds: float = 90.0,
    attempts: int = 2,
    retry_delay: float = 10.0,
    strategies: Sequence[Strategy] | None = None,
    stop_event: threading.Event | None = None,
    log_path: str | os.PathLike | None = DEFAULT_LOG,
) -> str:
    """Block until the sentinel exists, then try to release the VM.

    Returns when the VM is still alive afterwards (on success the process is killed with the VM):
      "stopped"              stop_event was set
      "deadline"             max_wait_seconds passed without a sentinel
      "unassign_failed"      every attempt of every strategy failed or timed out
      "alive_after_unassign" a call returned without error but the VM was still up verify_seconds later
    """
    log = _make_logger(log_path)
    stop_event = stop_event or threading.Event()
    sentinel = Path(sentinel)
    strategies = list(strategies if strategies is not None else DEFAULT_STRATEGIES)
    deadline = None if max_wait_seconds is None else time.monotonic() + max_wait_seconds

    log(f"watching {sentinel} every {poll_seconds:g} s")
    while not sentinel.exists():
        if stop_event.wait(poll_seconds):
            log("stopped before the sentinel appeared")
            return "stopped"
        if deadline is not None and time.monotonic() >= deadline:
            log(f"no sentinel after {max_wait_seconds:g} s: giving up, the VM is left alone")
            return "deadline"

    try:
        content = sentinel.read_text(encoding="utf-8", errors="replace").strip().replace("\n", " | ")
    except OSError:
        content = "(unreadable)"
    log(f"sentinel found ({content}); waiting {settle_seconds:g} s before releasing the VM")
    stop_event.wait(settle_seconds)

    any_returned = False
    for name, fn in strategies:
        for attempt in range(1, attempts + 1):
            log(f"calling {name} (attempt {attempt}/{attempts})")
            state, detail = _call_with_timeout(fn, call_timeout)
            if state == "ok":
                any_returned = True
                log(f"{name} returned without error; waiting {verify_seconds:g} s for the VM to go away")
                stop_event.wait(verify_seconds)
                log(f"still running {verify_seconds:g} s after {name}")
                break
            log(f"{name} {state}: {detail}")
            if attempt < attempts:
                stop_event.wait(retry_delay)
    outcome = "alive_after_unassign" if any_returned else "unassign_failed"
    log(f"outcome {outcome}: the VM could not be released from here and stays idle")
    return outcome


def start(
    sentinel: str | os.PathLike = DEFAULT_SENTINEL,
    *,
    log_path: str | os.PathLike | None = DEFAULT_LOG,
    max_wait_hours: float | None = 36.0,
    **watch_kwargs,
) -> threading.Thread:
    """Start the watcher as a daemon thread of the current process (call it from the kernel).

    A sentinel left by an earlier queue is deleted first, otherwise the VM would be released at
    once. Calling start() again for the same sentinel returns the running watcher.
    """
    key = str(sentinel)
    running = _WATCHERS.get(key)
    if running is not None and running.is_alive():
        return running

    log = _make_logger(log_path)
    path = Path(sentinel)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        log(f"removing a stale sentinel from an earlier queue: {path}")
        path.unlink()
    log(
        "armed (pid %d, TBE_RUNTIME_ADDR %s)"
        % (os.getpid(), "set" if os.environ.get("TBE_RUNTIME_ADDR") else "NOT set")
    )

    stop_event = threading.Event()
    max_wait = None if max_wait_hours is None else max_wait_hours * 3600
    thread = threading.Thread(
        target=watch,
        args=(sentinel,),
        kwargs={
            "log_path": log_path,
            "max_wait_seconds": max_wait,
            "stop_event": stop_event,
            **watch_kwargs,
        },
        name="colab-autostop",
        daemon=True,
    )
    thread.stop_event = stop_event  # type: ignore[attr-defined]
    thread.start()
    _WATCHERS[key] = thread
    return thread


if __name__ == "__main__":
    # Foreground use (debugging): blocks until the sentinel exists. In a bash process
    # google.colab.runtime.unassign() may fail on its frontend call; the POST strategy still works.
    watch()
