"""The Colab helpers vm_setup.sh and run_queue.sh, tested with stand-in Python and Drive folders."""

import hashlib
import os
import stat
import subprocess
import tarfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SCRIPTS = REPO / "scripts"


def make_executable(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


def run_bash(*args, env=None, cwd=REPO):
    merged = {**os.environ, **(env or {})}
    return subprocess.run(
        ["bash", *map(str, args)], capture_output=True, text=True, env=merged, cwd=cwd, timeout=120
    )


def test_shell_scripts_have_valid_syntax():
    for name in ("vm_setup.sh", "run_queue.sh", "prepare_data_vm.sh"):
        completed = run_bash("-n", SCRIPTS / name)
        assert completed.returncode == 0, completed.stderr


# --------------------------------------------------------------------------- #
# run_queue.sh
# --------------------------------------------------------------------------- #

STUB_PYTHON = """#!/usr/bin/env bash
# stands in for `python scripts/<name>.py <args>`: creates a run folder, fails when asked to
script="$1"; shift
echo "stub stdout: $script $*"
name="$(basename "${2:-none}" .yaml)"
mkdir -p "$EXTQA_RUNS_ROOT/20261207-000000-$name"
if [[ "$*" == *fail* ]]; then
    echo "boom: traceback goes to stderr" >&2
    exit 3
fi
"""


def test_run_queue_runs_all_items_continues_after_failure_and_reports(tmp_path):
    stub = make_executable(tmp_path / "stub_python", STUB_PYTHON)
    runs = tmp_path / "runs" / "btl_nlp"
    queue_file = tmp_path / "more.txt"
    queue_file.write_text("# a comment\n\nevaluate --config configs/eval/x.yaml --ckpt ck\n")

    completed = run_bash(
        SCRIPTS / "run_queue.sh",
        "configs/train/first.yaml",
        "configs/train/fail_me.yaml",
        "train --config configs/train/third.yaml --set run.seed=123",
        "--file",
        queue_file,
        "--output-root",
        runs,
        "--log-dir",
        tmp_path / "logs",
        env={"PYTHON_BIN": str(stub)},
    )
    assert completed.returncode == 1  # one item failed
    assert "queue finished: 3 ok, 1 failed" in completed.stdout

    status = (runs / "queue_status.txt").read_text()
    assert status.count("DONE rc=0") == 3 and status.count("FAILED rc=3") == 1
    assert "PENDING" not in status and "RUNNING" not in status
    assert "20261207-000000-first" in status and "queue finished: 3 ok, 1 failed" in status

    # stdout + stderr of every item were copied into the run folder it created
    first = (runs / "20261207-000000-first" / "stdout_stderr.log").read_text()
    assert "stub stdout: scripts/train.py --config configs/train/first.yaml" in first
    failed = (runs / "20261207-000000-fail_me" / "stdout_stderr.log").read_text()
    assert "boom: traceback goes to stderr" in failed
    assert (runs / "20261207-000000-third" / "stdout_stderr.log").exists()
    assert len(list((tmp_path / "logs").iterdir())) == 4  # local copies as well
    assert not list(runs.glob("*.tmp"))


def test_run_queue_default_status_file_and_success_exit_code(tmp_path):
    stub = make_executable(tmp_path / "stub_python", STUB_PYTHON)
    runs = tmp_path / "runs"
    completed = run_bash(
        SCRIPTS / "run_queue.sh",
        "configs/train/only.yaml",
        env={"PYTHON_BIN": str(stub), "EXTQA_RUNS_ROOT": str(runs)},
        cwd=tmp_path,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "DONE rc=0" in (runs / "queue_status.txt").read_text()


def test_run_queue_without_items_is_an_error(tmp_path):
    completed = run_bash(SCRIPTS / "run_queue.sh", "--output-root", tmp_path / "r")
    assert completed.returncode == 2 and "no items" in completed.stderr


# --------------------------------------------------------------------------- #
# vm_setup.sh
# --------------------------------------------------------------------------- #


def make_fake_drive(tmp_path: Path) -> tuple[Path, Path]:
    """A code folder (with a git repo, caches and egg-info) and a datasets folder with a tar."""
    code = tmp_path / "drive_code"
    (code / "scripts").mkdir(parents=True)
    (code / "src" / "extqa.egg-info").mkdir(parents=True)
    (code / "src" / "extqa.egg-info" / "PKG-INFO").write_text("stale")
    (code / "src" / "pkg" / "__pycache__").mkdir(parents=True)
    (code / "src" / "pkg" / "__pycache__" / "x.pyc").write_text("cache")
    (code / "src" / "pkg" / "module.py").write_text("VALUE = 1\n")
    (code / "requirements.txt").write_text("numpy\n")
    for name in ("prepare_data_vm.sh",):
        (code / "scripts" / name).write_text((SCRIPTS / name).read_text())
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@example.com"]
    subprocess.run(["git", "init", "-q", str(code)], check=True)
    subprocess.run([*git, "-C", str(code), "add", "-A", "-f"], check=True)
    subprocess.run([*git, "-C", str(code), "commit", "-q", "-m", "init"], check=True)

    datasets = tmp_path / "drive_datasets"
    folder = datasets / "xquad-vi-v1"
    folder.mkdir(parents=True)
    payload = tmp_path / "payload"
    payload.mkdir()
    (payload / "xquad.vi.json").write_text('{"data": []}')
    with tarfile.open(folder / "data.tar", "w") as archive:
        archive.add(payload / "xquad.vi.json", arcname="xquad.vi.json")
    digest = hashlib.sha256((folder / "data.tar").read_bytes()).hexdigest()
    (folder / "data.tar.sha256").write_text(f"{digest}  data.tar\n")
    return code, datasets


def test_vm_setup_copies_code_sets_git_and_extracts_data(tmp_path):
    code, datasets = make_fake_drive(tmp_path)
    dest, data_root = tmp_path / "vm_code", tmp_path / "vm_data"

    completed = run_bash(
        SCRIPTS / "vm_setup.sh",
        "xquad-vi-v1",
        env={
            "CODE_SRC": str(code),
            "CODE_DEST": str(dest),
            "SKIP_PIP": "1",
            "DRIVE_DATASETS": str(datasets),
            "DATA_ROOT": str(data_root),
            "PYTHON_BIN": "python3",
        },
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr

    assert (dest / "src" / "pkg" / "module.py").read_text() == "VALUE = 1\n"
    assert not (dest / "src" / "pkg" / "__pycache__").exists()
    assert not (dest / "src" / "extqa.egg-info").exists()
    assert (dest / ".git").is_dir()
    file_mode = subprocess.run(
        ["git", "-C", str(dest), "config", "core.fileMode"], capture_output=True, text=True
    )
    assert file_mode.stdout.strip() == "false"
    assert (data_root / "xquad-vi-v1" / "xquad.vi.json").exists()
    assert (
        "EXTQA_RUNS_ROOT=/content/drive/MyDrive/CaoHoc2026/WORKSPACE/runs/btl_nlp"
        in completed.stdout
    )


def test_vm_setup_installs_requirements_without_touching_torch(tmp_path):
    code, datasets = make_fake_drive(tmp_path)
    log = tmp_path / "pip_calls.log"
    stub = make_executable(
        tmp_path / "stub_python",
        """#!/usr/bin/env bash
if [ "$1" = "-" ]; then cat > /dev/null; echo "torch==9.9.9+cu999"; exit 0; fi
if [ "$1" = "-m" ] && [ "$2" = "pip" ]; then
    echo "pip: $*" >> "$STUB_LOG"
    while [ "$#" -gt 0 ]; do
        if [ "$1" = "-c" ]; then echo "constraints: $(cat "$2")" >> "$STUB_LOG"; fi
        shift
    done
fi
exit 0
""",
    )
    completed = run_bash(
        SCRIPTS / "vm_setup.sh",
        "xquad-vi-v1",
        env={
            "CODE_SRC": str(code),
            "CODE_DEST": str(tmp_path / "vm_code"),
            "DRIVE_DATASETS": str(datasets),
            "DATA_ROOT": str(tmp_path / "vm_data"),
            "PYTHON_BIN": str(stub),
            "STUB_LOG": str(log),
        },
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    calls = log.read_text()
    assert "pip: -m pip install -q -r requirements.txt -c" in calls
    assert "constraints: torch==9.9.9+cu999" in calls  # the installed torch is pinned
    assert "pip: -m pip install -q -e . --no-deps" in calls


def test_vm_setup_upgrades_protobuf_only_when_sentencepiece_cannot_import(tmp_path):
    """sentencepiece 0.2.3 + protobuf 6.33 (Colab, 2026-12): the pb2 import fails, so protobuf is upgraded."""
    code, datasets = make_fake_drive(tmp_path)

    def run(import_works: bool):
        log = tmp_path / f"pip_{import_works}.log"
        state = tmp_path / f"upgraded_{import_works}"
        stub = make_executable(
            tmp_path / f"stub_{import_works}",
            f"""#!/usr/bin/env bash
if [ "$1" = "-" ]; then cat > /dev/null; echo "torch==9.9.9"; exit 0; fi
if [ "$1" = "-m" ] && [ "$2" = "pip" ]; then
    echo "pip: $*" >> "$STUB_LOG"
    case "$*" in *protobuf*) touch "{state}" ;; esac
    exit 0
fi
if [ "$1" = "-c" ] && [[ "$2" == *sentencepiece_model_pb2* ]]; then
    if [ "{int(import_works)}" = "1" ] || [ -e "{state}" ]; then exit 0; else exit 1; fi
fi
exit 0
""",
        )
        completed = run_bash(
            SCRIPTS / "vm_setup.sh",
            "xquad-vi-v1",
            env={
                "CODE_SRC": str(code),
                "CODE_DEST": str(tmp_path / f"vm_code_{import_works}"),
                "DRIVE_DATASETS": str(datasets),
                "DATA_ROOT": str(tmp_path / f"vm_data_{import_works}"),
                "PYTHON_BIN": str(stub),
                "STUB_LOG": str(log),
            },
        )
        assert completed.returncode == 0, completed.stdout + completed.stderr
        return log.read_text(), completed.stdout

    calls, _ = run(import_works=True)
    assert "protobuf" not in calls.replace(
        "requirements", ""
    )  # nothing to repair: nothing upgraded
    calls, output = run(import_works=False)
    assert "pip: -m pip install -q -U protobuf>=7" in calls
    assert "sentencepiece_model_pb2 OK" in output or "WARNING" not in output


def test_vm_setup_fails_clearly_when_drive_is_not_mounted(tmp_path):
    completed = run_bash(
        SCRIPTS / "vm_setup.sh",
        env={
            "CODE_SRC": str(tmp_path / "missing"),
            "CODE_DEST": str(tmp_path / "dest"),
            "SKIP_PIP": "1",
        },
    )
    assert completed.returncode == 1 and "Is Google Drive mounted" in completed.stderr
