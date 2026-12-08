"""End-of-queue cleanup without the colab CLI: queue_finalize.sh, run_queue.sh --finalize,
sync_loop.sh and the kernel watcher colab_autostop.py.

rclone is replaced by a fake on PATH that maps ``gdrive:<path>`` to a local folder and logs every
call together with the state of the world at that moment (does the config still exist? is the sync
loop still alive?). The watcher is tested with fake strategies, a fake ``google.colab.runtime``
module and a local HTTP server standing in for the runtime manager.
"""

import http.server
import importlib.util
import os
import signal
import stat
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPTS = REPO / "scripts"

FAKE_RCLONE = r"""#!/usr/bin/env bash
# fake rclone: "gdrive:<p>" is the local folder $FAKE_DRIVE/<p>; every call is logged
map() { case "$1" in gdrive:*) echo "$FAKE_DRIVE/${1#gdrive:}" ;; *) echo "$1" ;; esac; }
cmd="$1"; shift
orig="$*"
pos=()
while [ "$#" -gt 0 ]; do
    case "$1" in
        --transfers|--checkers|--min-age|--exclude|--filter) shift 2 ;;
        -*) shift ;;
        *) pos+=("$1"); shift ;;
    esac
done
sync_alive=no   # FAKE_SYNC_PID_TEST holds the pid the test started; a zombie is not alive
st="$(ps -o stat= -p "$(cat "$FAKE_SYNC_PID_TEST" 2>/dev/null)" 2>/dev/null | tr -d ' ')"
if [ -n "$st" ] && [ "${st:0:1}" != "Z" ]; then sync_alive=yes; fi
conf=no; [ -f "$FAKE_CONF" ] && conf=yes
echo "$cmd $orig | conf=$conf sync_alive=$sync_alive" >> "$FAKE_LOG"
[ "$conf" = yes ] || { echo "fake rclone: no config" >&2; exit 1; }

counter="$FAKE_DRIVE.count.$cmd"
n=$(( $(cat "$counter" 2>/dev/null || echo 0) + 1 )); echo "$n" > "$counter"
limit_var="FAKE_FAIL_${cmd^^}_TIMES"
if [ "$n" -le "${!limit_var:-0}" ]; then echo "fake rclone: injected $cmd failure" >&2; exit 1; fi

src="$(map "${pos[0]}")"; dst="$(map "${pos[1]}")"
case "$cmd" in
    copy)
        mkdir -p "$dst"; cp -r "$src"/. "$dst"/ ;;
    copyto)
        mkdir -p "$(dirname "$dst")"; cp "$src" "$dst" ;;
    check)
        rc=0
        while IFS= read -r -d '' f; do
            rel="${f#"$src"/}"
            if [ ! -f "$dst/$rel" ] || ! cmp -s "$f" "$dst/$rel"; then echo "ERROR : $rel: missing or different"; rc=1; fi
        done < <(find "$src" -type f -not -name '*.tmp' -not -name '*.copying' -print0)
        echo "fake check finished rc=$rc"
        exit $rc ;;
esac
"""


def make_executable(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


class Vm:
    """A throw-away stand-in for the VM: work dir, runs, secrets, fake Drive, fake rclone."""

    def __init__(self, tmp_path: Path):
        self.root = tmp_path
        self.work = tmp_path / "work"
        self.runs = self.work / "runs"
        self.drive = tmp_path / "drive"
        self.home = tmp_path / "home"
        self.bin = tmp_path / "bin"
        self.log = tmp_path / "rclone_calls.log"
        self.conf = self.home / ".config" / "rclone" / "rclone.conf"
        self.hf_token = self.home / ".cache" / "huggingface" / "token"
        self.remote_dir = self.drive / "runs_btl"
        for folder in (self.runs, self.drive, self.bin, self.conf.parent, self.hf_token.parent):
            folder.mkdir(parents=True, exist_ok=True)
        make_executable(self.bin / "rclone", FAKE_RCLONE)
        self.conf.write_text("[gdrive]\ntoken = SECRET\n")
        self.hf_token.write_text("hf_SECRET")
        self.log.touch()

    @property
    def status(self) -> Path:
        return self.work / "finalize_status.txt"

    def env(self, **extra) -> dict:
        env = {
            **os.environ,
            "PATH": f"{self.bin}{os.pathsep}{os.environ['PATH']}",
            "HOME": str(self.home),
            "HF_HOME": str(self.hf_token.parent),
            "FAKE_DRIVE": str(self.drive),
            "FAKE_LOG": str(self.log),
            "FAKE_CONF": str(self.conf),
            "FAKE_SYNC_PID_TEST": str(self.work / "sync.pid.test"),
            "FINALIZE_WORK_DIR": str(self.work),
            "FINALIZE_RUNS_ROOT": str(self.runs),
            "FINALIZE_REMOTE": "gdrive:runs_btl",
            "FINALIZE_RCLONE_CONF": str(self.conf),
            "FINALIZE_RETRY_SLEEP": "0",
            "FINALIZE_DIRECT_UNASSIGN_DELAY": "0",
            "SYNC_SRC": str(self.runs),
            "SYNC_DEST": "gdrive:runs_btl",
            "SYNC_PIDFILE": str(self.work / "sync.pid"),
            "SYNC_STOP_FILE": str(self.work / "STOP_SYNC"),
            "SYNC_LOG": str(self.work / "sync.log"),
        }
        env.pop("RCLONE_CONFIG", None)
        env.pop("TBE_RUNTIME_ADDR", None)
        env.update({k: str(v) for k, v in extra.items()})
        return env

    def add_run(self, name="20261208-000000-demo", text="metrics"):
        run = self.runs / name
        run.mkdir(parents=True, exist_ok=True)
        (run / "metrics.jsonl").write_text(text)
        (run / "train.log").write_text("log line\n")
        return run

    def calls(self) -> list[str]:
        return self.log.read_text().splitlines()

    def finalize(self, **extra) -> subprocess.CompletedProcess:
        return subprocess.run(
            ["bash", str(SCRIPTS / "queue_finalize.sh")],
            capture_output=True, text=True, env=self.env(**extra), timeout=120,
        )

    def start_sync_loop(self, interval="3600") -> subprocess.Popen:
        proc = subprocess.Popen(
            ["bash", str(SCRIPTS / "sync_loop.sh")],
            env=self.env(SYNC_INTERVAL=interval), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        (self.work / "sync.pid.test").write_text(str(proc.pid))
        deadline = time.time() + 20
        while time.time() < deadline:
            if (self.work / "sync.pid").exists() and any("--min-age" in c for c in self.calls()):
                return proc
            time.sleep(0.05)
        proc.kill()
        raise AssertionError("sync loop did not start")


@pytest.fixture
def vm(tmp_path):
    return Vm(tmp_path)


def remote_status(vm: Vm) -> str:
    """The status file the finalizer uploaded (its name carries the UTC date-time)."""
    files = list(vm.remote_dir.glob("finalize_status_*.txt"))
    assert len(files) == 1, files
    return files[0].read_text()


def finalizer_calls(vm: Vm) -> list[str]:
    """rclone calls made by the finalizer (the sync loop's own calls carry --min-age or --filter)."""
    return [c for c in vm.calls() if "--min-age" not in c and "--filter" not in c]


# --------------------------------------------------------------------------- #
# syntax
# --------------------------------------------------------------------------- #


def test_new_scripts_have_valid_syntax():
    for name in ("queue_finalize.sh", "sync_loop.sh", "run_queue.sh"):
        completed = subprocess.run(["bash", "-n", str(SCRIPTS / name)], capture_output=True, text=True)
        assert completed.returncode == 0, completed.stderr


# --------------------------------------------------------------------------- #
# queue_finalize.sh
# --------------------------------------------------------------------------- #


def test_finalize_happy_path_order_and_result(vm):
    vm.add_run()
    (vm.runs / "queue_status.txt").write_text("[1/1] DONE\nqueue finished: 1 ok, 0 failed\n")
    sync = vm.start_sync_loop()
    try:
        completed = vm.finalize(FINALIZE_QUEUE_RC="0")
        assert completed.returncode == 0, completed.stdout + completed.stderr
        assert sync.wait(timeout=30) == 0  # the loop was stopped
    finally:
        if sync.poll() is None:
            sync.kill()

    # a. sync loop gone before the final copy; b. copy without --min-age; c. check; status upload
    final = finalizer_calls(vm)
    assert [c.split()[0] for c in final] == ["copy", "check", "copyto"]
    assert "--min-age" not in final[0]
    assert all("sync_alive=no" in c for c in final)
    assert all("conf=yes" in c for c in final)  # the config is still there while rclone runs
    assert not (vm.work / "sync.pid").exists()

    # everything reached Drive, with the status file
    assert (vm.remote_dir / "20261208-000000-demo" / "metrics.jsonl").read_text() == "metrics"
    assert (vm.remote_dir / "queue_status.txt").exists()
    status = remote_status(vm)
    assert "verdict: SYNC_OK" in status and "check_rc: 0" in status and "queue_exit_code: 0" in status
    assert "fake check finished rc=0" in status

    # d. secrets gone; e. sentinel written
    assert not vm.conf.exists() and not vm.hf_token.exists()
    assert (vm.work / "QUEUE_DONE").exists() and (vm.work / "QUEUE_CLEANED").exists()
    local = vm.status.read_text()
    assert "secrets_deleted: yes" in local and "rclone_conf_present: no" in local


def test_finalize_no_shutdown_cleans_but_does_not_write_the_sentinel(vm):
    vm.add_run()
    completed = vm.finalize(FINALIZE_NO_SHUTDOWN="1")
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert not vm.conf.exists() and not vm.hf_token.exists()
    assert (vm.remote_dir / "20261208-000000-demo" / "metrics.jsonl").exists()
    assert (vm.work / "QUEUE_CLEANED").exists()
    assert not (vm.work / "QUEUE_DONE").exists()
    assert "self-shutdown skipped" in completed.stdout


def test_finalize_retries_a_failed_copy(vm):
    vm.add_run()
    completed = vm.finalize(FAKE_FAIL_COPY_TIMES="1", FINALIZE_COPY_ATTEMPTS="3")
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert sum(c.startswith("copy ") for c in finalizer_calls(vm)) == 2
    assert "attempts: 2/3" in remote_status(vm)
    assert (vm.work / "QUEUE_DONE").exists()


def test_finalize_failed_sync_keeps_the_vm_but_still_deletes_secrets(vm):
    vm.add_run()
    completed = vm.finalize(FAKE_FAIL_COPY_TIMES="99", FINALIZE_COPY_ATTEMPTS="2")
    assert completed.returncode != 0
    assert not vm.conf.exists() and not vm.hf_token.exists()
    assert not (vm.work / "QUEUE_DONE").exists()  # results are only on the VM disk: do not release it
    assert "NOT releasing the VM" in completed.stdout
    assert "verdict: SYNC_INCOMPLETE" in vm.status.read_text()
    # the status file is still uploaded (the status upload does not use copy)
    assert "SYNC_INCOMPLETE" in remote_status(vm)


def test_finalize_failed_sync_can_be_forced_to_release(vm):
    vm.add_run()
    completed = vm.finalize(
        FAKE_FAIL_COPY_TIMES="99", FINALIZE_COPY_ATTEMPTS="1", FINALIZE_SHUTDOWN_ON_FAILED_SYNC="1"
    )
    assert completed.returncode != 0
    assert (vm.work / "QUEUE_DONE").exists()


def test_finalize_detects_a_check_failure(vm):
    vm.add_run()
    completed = vm.finalize(FAKE_FAIL_CHECK_TIMES="99", FINALIZE_COPY_ATTEMPTS="1")
    assert completed.returncode != 0
    status = vm.status.read_text()
    assert "verdict: SYNC_INCOMPLETE" in status and "check_rc: 1" in status
    assert not vm.conf.exists()
    assert not (vm.work / "QUEUE_DONE").exists()


def test_finalize_without_a_runs_dir_still_cleans_up(vm):
    (vm.work / "runs").rmdir()
    completed = vm.finalize()
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert not vm.conf.exists() and not vm.hf_token.exists()
    assert (vm.work / "QUEUE_DONE").exists()
    assert "nothing to copy" in completed.stdout


def test_finalize_deletes_extra_secret_files_and_survives_missing_ones(vm, tmp_path):
    extra = tmp_path / "extra_secret"
    extra.write_text("x")
    vm.hf_token.unlink()  # a VM without a token must not break anything
    completed = vm.finalize(FINALIZE_SECRET_FILES=f"{extra}:{tmp_path / 'not_there'}")
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert not extra.exists() and not vm.conf.exists()


class RuntimeManager(http.server.BaseHTTPRequestHandler):
    posts: list = []

    def do_POST(self):
        RuntimeManager.posts.append(self.path)
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"ok")

    def log_message(self, *args):
        pass


@pytest.fixture
def runtime_manager():
    RuntimeManager.posts = []
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), RuntimeManager)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


def test_finalize_posts_to_the_runtime_manager_when_still_alive(vm, runtime_manager):
    vm.add_run()
    completed = vm.finalize(FINALIZE_DIRECT_UNASSIGN_DELAY="1", TBE_RUNTIME_ADDR=runtime_manager)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert RuntimeManager.posts == ["/unassign"]
    assert "direct unassign: curl rc=0" in completed.stdout


def test_finalize_direct_post_is_skipped_without_a_shutdown(vm, runtime_manager):
    completed = vm.finalize(
        FINALIZE_DIRECT_UNASSIGN_DELAY="1", TBE_RUNTIME_ADDR=runtime_manager, FINALIZE_NO_SHUTDOWN="1"
    )
    assert completed.returncode == 0
    assert RuntimeManager.posts == []


# --------------------------------------------------------------------------- #
# sync_loop.sh
# --------------------------------------------------------------------------- #


def test_sync_loop_copies_with_min_age_and_stops_on_sigterm(vm):
    vm.add_run()
    proc = vm.start_sync_loop()
    try:
        assert int((vm.work / "sync.pid").read_text()) == proc.pid
        first = [c for c in vm.calls() if c.startswith("copy ")][0]
        assert "--min-age 2m" in first and "*.copying" in first
        # second pass: logs/metrics are copied without --min-age (they are rewritten every ~2 min)
        deadline = time.time() + 10
        while time.time() < deadline and sum(c.startswith("copy ") for c in vm.calls()) < 2:
            time.sleep(0.05)
        second = [c for c in vm.calls() if c.startswith("copy ")][1]
        assert "--min-age" not in second and "+ *.log" in second and "+ *.jsonl" in second and "- *" in second
        copied = vm.remote_dir / "20261208-000000-demo" / "metrics.jsonl"
        deadline = time.time() + 10
        while time.time() < deadline and not copied.exists():  # the call is logged before it copies
            time.sleep(0.05)
        assert copied.exists()
        started = time.time()
        proc.send_signal(signal.SIGTERM)  # it is asleep between two rounds
        assert proc.wait(timeout=10) == 0
        assert time.time() - started < 5
        assert not (vm.work / "sync.pid").exists()
    finally:
        if proc.poll() is None:
            proc.kill()


def test_sync_loop_stops_when_the_stop_file_appears(vm):
    proc = vm.start_sync_loop(interval="1")
    try:
        (vm.work / "STOP_SYNC").write_text("")
        assert proc.wait(timeout=15) == 0
    finally:
        if proc.poll() is None:
            proc.kill()


# --------------------------------------------------------------------------- #
# run_queue.sh --finalize
# --------------------------------------------------------------------------- #

STUB_PYTHON = """#!/usr/bin/env bash
script="$1"; shift
name="$(basename "${2:-none}" .yaml)"
mkdir -p "$EXTQA_RUNS_ROOT/20261208-000000-$name"
echo "stub $script $*"
if [[ "$name" == slow* ]]; then sleep 4; fi
if [[ "$name" == fail* ]]; then exit 3; fi
"""


def run_queue(vm: Vm, *args, wait=True, **extra):
    stub = make_executable(vm.root / "stub_python", STUB_PYTHON)
    command = [
        "bash", str(SCRIPTS / "run_queue.sh"), *map(str, args),
        "--output-root", str(vm.runs), "--log-dir", str(vm.work / "queue_logs"),
    ]
    proc = subprocess.Popen(
        command, env=vm.env(PYTHON_BIN=stub, EXTQA_RUNS_ROOT=vm.runs, **extra),
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=vm.root,
    )
    if not wait:
        return proc
    out, _ = proc.communicate(timeout=120)
    return proc.returncode, out


def test_run_queue_finalize_after_success(vm):
    rc, out = run_queue(vm, "configs/train/one.yaml", "--finalize")
    assert rc == 0, out
    assert "finalizing the queue (exit code 0)" in out
    status = remote_status(vm)
    assert "queue_exit_code: 0" in status and "verdict: SYNC_OK" in status
    # the final queue_status.txt line was written before the copy
    assert "queue finished: 1 ok, 0 failed" in (vm.remote_dir / "queue_status.txt").read_text()
    assert (vm.remote_dir / "20261208-000000-one" / "stdout_stderr.log").exists()
    assert not vm.conf.exists() and not vm.hf_token.exists()
    assert (vm.work / "QUEUE_DONE").exists()


def test_run_queue_finalize_after_failed_items_keeps_the_queue_exit_code(vm):
    rc, out = run_queue(vm, "configs/train/fail_me.yaml", "configs/train/ok.yaml", "--finalize")
    assert rc == 1, out
    assert "queue_exit_code: 1" in remote_status(vm)
    assert not vm.conf.exists()
    assert (vm.work / "QUEUE_DONE").exists()


def test_run_queue_finalize_after_a_set_u_abort(vm):
    # an empty item makes `${words[0]}` an unbound variable: the shell aborts with set -u
    rc, out = run_queue(vm, "", "--finalize")
    assert rc != 0 and "unbound variable" in out
    assert "finalizing the queue" in out
    assert not vm.conf.exists() and not vm.hf_token.exists()
    assert (vm.work / "QUEUE_DONE").exists()


def test_run_queue_finalize_after_sigterm(vm):
    proc = run_queue(vm, "configs/train/slow_one.yaml", "configs/train/never.yaml", "--finalize", wait=False)
    status = vm.runs / "queue_status.txt"
    deadline = time.time() + 30
    while time.time() < deadline and not (status.exists() and "RUNNING" in status.read_text()):
        time.sleep(0.05)
    assert "RUNNING" in status.read_text()
    proc.send_signal(signal.SIGTERM)
    out, _ = proc.communicate(timeout=60)
    assert proc.returncode == 143, out
    assert "INTERRUPTED" in status.read_text()
    assert "queue_exit_code: 143" in remote_status(vm)
    assert not vm.conf.exists()
    assert (vm.work / "QUEUE_DONE").exists()


def test_run_queue_no_shutdown_flag_and_env_switch(vm):
    rc, out = run_queue(vm, "configs/train/one.yaml", "--finalize", "--no-shutdown")
    assert rc == 0, out
    assert not vm.conf.exists()
    assert (vm.work / "QUEUE_CLEANED").exists() and not (vm.work / "QUEUE_DONE").exists()


def test_run_queue_finalize_can_be_enabled_by_env(vm):
    rc, out = run_queue(vm, "configs/train/one.yaml", QUEUE_FINALIZE="1")
    assert rc == 0, out
    assert not vm.conf.exists() and (vm.work / "QUEUE_DONE").exists()


def test_run_queue_without_finalize_never_touches_secrets(vm):
    rc, out = run_queue(vm, "configs/train/one.yaml")
    assert rc == 0, out
    assert vm.conf.exists() and vm.hf_token.exists()
    assert not (vm.work / "QUEUE_DONE").exists() and not (vm.work / "QUEUE_CLEANED").exists()
    assert vm.calls() == []  # no rclone call at all


# --------------------------------------------------------------------------- #
# colab_autostop.py
# --------------------------------------------------------------------------- #


@pytest.fixture
def autostop():
    """Loaded the way the launch cell loads it: from the file path."""
    spec = importlib.util.spec_from_file_location("colab_autostop_under_test", SCRIPTS / "colab_autostop.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


FAST = {"poll_seconds": 0.02, "settle_seconds": 0, "verify_seconds": 0, "retry_delay": 0, "call_timeout": 2}


def test_watch_does_nothing_until_the_sentinel_exists(autostop, tmp_path):
    calls = []
    sentinel = tmp_path / "QUEUE_DONE"
    result = autostop.watch(
        sentinel, max_wait_seconds=0.2, strategies=[("a", lambda: calls.append("a"))],
        log_path=tmp_path / "log", **FAST,
    )
    assert result == "deadline" and calls == []
    assert "giving up" in (tmp_path / "log").read_text()


def test_watch_can_be_stopped(autostop, tmp_path):
    stop = threading.Event()
    stop.set()
    assert autostop.watch(tmp_path / "x", stop_event=stop, log_path=None, **FAST) == "stopped"


def test_watch_calls_unassign_after_the_sentinel_and_logs_it(autostop, tmp_path):
    calls = []
    sentinel = tmp_path / "QUEUE_DONE"
    sentinel.write_text("verdict: SYNC_OK\n")
    result = autostop.watch(
        sentinel, strategies=[("fake unassign", lambda: calls.append("called"))],
        log_path=tmp_path / "log", **FAST,
    )
    assert calls == ["called"]
    assert result == "alive_after_unassign"  # in the test the process survives the call
    log = (tmp_path / "log").read_text()
    assert "sentinel found (verdict: SYNC_OK)" in log and "fake unassign returned without error" in log


def test_watch_falls_back_to_the_next_strategy_after_errors_and_timeouts(autostop, tmp_path):
    order = []
    blocker = threading.Event()

    def failing():
        order.append("fail")
        raise RuntimeError("no frontend")

    def hanging():
        order.append("hang")
        blocker.wait(30)

    def working():
        order.append("work")

    sentinel = tmp_path / "QUEUE_DONE"
    sentinel.write_text("")
    result = autostop.watch(
        sentinel, strategies=[("failing", failing), ("hanging", hanging), ("working", working)],
        attempts=2, log_path=tmp_path / "log", **{**FAST, "call_timeout": 0.1},
    )
    blocker.set()
    assert order == ["fail", "fail", "hang", "hang", "work"]
    assert result == "alive_after_unassign"
    log = (tmp_path / "log").read_text()
    assert "failing error: RuntimeError: no frontend" in log and "hanging timeout" in log


def test_watch_reports_failure_and_leaves_the_vm_idle(autostop, tmp_path):
    def broken():
        raise RuntimeError("boom")

    sentinel = tmp_path / "QUEUE_DONE"
    sentinel.write_text("")
    result = autostop.watch(
        sentinel, strategies=[("only", broken)], attempts=2, log_path=tmp_path / "log", **FAST
    )
    assert result == "unassign_failed"
    assert "stays idle" in (tmp_path / "log").read_text()


def test_start_runs_in_a_daemon_thread_and_ignores_a_stale_sentinel(autostop, tmp_path):
    calls = []
    sentinel = tmp_path / "work" / "QUEUE_DONE"
    sentinel.parent.mkdir()
    sentinel.write_text("left over from yesterday")
    thread = autostop.start(
        sentinel, log_path=tmp_path / "log", strategies=[("fake", lambda: calls.append(1))], **FAST
    )
    try:
        assert thread.daemon and thread.is_alive()
        assert not sentinel.exists()  # stale sentinel removed, so nothing fired yet
        time.sleep(0.2)
        assert calls == []
        assert autostop.start(sentinel, log_path=tmp_path / "log") is thread  # idempotent

        sentinel.write_text("verdict: SYNC_OK\n")
        thread.join(timeout=10)
        assert calls == [1] and not thread.is_alive()
    finally:
        thread.stop_event.set()
    log = (tmp_path / "log").read_text()
    assert "removing a stale sentinel" in log and "armed" in log


def test_default_strategy_uses_google_colab_runtime(autostop, tmp_path, monkeypatch):
    called = []

    class FakeRuntime:
        @staticmethod
        def unassign():
            called.append("runtime.unassign")

    for name in ("google", "google.colab"):
        monkeypatch.setitem(sys.modules, name, type(sys)(name))
    monkeypatch.setitem(sys.modules, "google.colab.runtime", FakeRuntime)
    sentinel = tmp_path / "QUEUE_DONE"
    sentinel.write_text("")
    autostop.watch(sentinel, strategies=autostop.DEFAULT_STRATEGIES[:1], log_path=None, **FAST)
    assert called == ["runtime.unassign"]


def test_default_strategies_fall_back_to_the_http_post(autostop, tmp_path, monkeypatch, runtime_manager):
    monkeypatch.setitem(sys.modules, "google.colab.runtime", None)  # import fails
    monkeypatch.setenv("TBE_RUNTIME_ADDR", runtime_manager)
    sentinel = tmp_path / "QUEUE_DONE"
    sentinel.write_text("")
    result = autostop.watch(sentinel, log_path=tmp_path / "log", attempts=1, **FAST)
    assert RuntimeManager.posts == ["/unassign"]
    assert result == "alive_after_unassign"
    assert "google.colab.runtime.unassign() error" in (tmp_path / "log").read_text()


def test_http_post_strategy_needs_the_runtime_address(autostop, monkeypatch):
    monkeypatch.delenv("TBE_RUNTIME_ADDR", raising=False)
    with pytest.raises(RuntimeError, match="TBE_RUNTIME_ADDR"):
        autostop.unassign_with_http_post()
