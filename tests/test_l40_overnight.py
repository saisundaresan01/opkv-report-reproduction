"""Protect workload coverage, resume integrity, and failure handling without GPUs."""

import importlib.util
import json
from pathlib import Path

import pytest


@pytest.fixture
def campaign(tmp_path):
    path = Path(__file__).resolve().parents[1] / "scripts/run_l40_overnight.py"
    spec = importlib.util.spec_from_file_location("l40_overnight_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.GPU_LOCK = tmp_path / "isolated-gpu.lock"
    return module


@pytest.mark.parametrize("batch", [2, 4, 6, 8, 10])
def test_cover_all_fifty_without_duplicates_within_batch(campaign, batch):
    groups = campaign.cohorts(50, batch)
    assert set().union(*map(set, groups)) == set(range(50))
    assert all(len(group) == len(set(group)) == batch for group in groups)
    assert sum(map(len, groups)) - 50 < batch
    if batch == 8:
        assert all(i >= 10 for group in groups[:5] for i in group)


@pytest.mark.parametrize("batch", [2, 4, 6, 8, 10])
def test_balanced_mode_has_equal_exposure(campaign, batch):
    from collections import Counter

    counts = Counter(i for group in campaign.cohorts(50, batch, True) for i in group)
    assert len(counts) == 50 and len(set(counts.values())) == 1


def test_profile_selection_includes_validated_main_dependency(campaign):
    plan = dict(
        jobs=[
            dict(id="capture", family="capture", dependencies=[]),
            dict(id="main", family="main", dependencies=["capture"]),
            dict(id="profile", family="profiles", dependencies=["main"]),
            dict(id="unrelated", family="sensitivity", dependencies=["main"]),
        ]
    )
    assert [j["id"] for j in campaign.selected_jobs(plan, ["profiles"])] == [
        "capture",
        "main",
        "profile",
    ]


def test_completed_results_reject_changed_or_missing_evidence(campaign, tmp_path):
    artifact = tmp_path / "verified.json"
    artifact.write_text("{}")
    state = dict(
        state="passed", artifact_hashes={str(artifact): campaign.digest(artifact)}
    )
    assert campaign.reusable(state)
    artifact.write_text('{"changed":true}')
    with pytest.raises(ValueError, match="changed"):
        campaign.reusable(state)
    artifact.unlink()
    with pytest.raises(FileNotFoundError):
        campaign.reusable(state)
    with pytest.raises(ValueError, match="no artifact"):
        campaign.reusable(dict(state="passed", artifact_hashes={}))


def test_resume_preserves_failed_attempt_and_skips_validated_result(
    campaign, tmp_path, monkeypatch
):
    job = dict(
        id="capture-test",
        family="main",
        kind="capture",
        dependencies=[],
        environment={},
        estimate_seconds=1,
    )
    plan = dict(
        jobs=[job], scope="test", coverage_policy="test", coverage={}, skipped=[]
    )
    campaign.write(tmp_path / "plan.json", plan)
    campaign.write(
        tmp_path / "state.json",
        dict(state="prepared", plan_sha256=campaign.digest(tmp_path / "plan.json")),
    )
    monkeypatch.setattr(campaign, "check_frozen", lambda plan: None)
    monkeypatch.setattr(campaign.subprocess, "check_output", lambda *a, **k: "")
    calls = []

    def fail(*args):
        calls.append("failure")
        raise RuntimeError("deliberate test failure")

    monkeypatch.setattr(campaign, "child", fail)
    with pytest.raises(RuntimeError, match="deliberate"):
        campaign.run(tmp_path, ["main"], None)
    state_path = tmp_path / "jobs/capture-test/state.json"
    assert campaign.read(state_path)["state"] == "failed"
    assert (state_path.parent / "attempt-001").exists()

    def succeed(command, env, log, status_path, status, timeout):
        calls.append("success")
        if "verify" in command:
            campaign.write(log.parent / "verified.json", dict(capture="test"))

    monkeypatch.setattr(campaign, "child", succeed)
    campaign.run(tmp_path, ["main"], None)
    assert campaign.read(state_path)["attempt"] == 2
    assert campaign.read(state_path)["state"] == "passed"
    assert (state_path.parent / "attempt-001/launch.json").exists()
    before = len(calls)
    campaign.run(tmp_path, ["main"], None)
    assert len(calls) == before
    assert campaign.read(tmp_path / "state.json")["state"] == "passed"


def test_time_budget_does_not_claim_campaign_complete(campaign, tmp_path, monkeypatch):
    job = dict(id="large", family="main", dependencies=[], estimate_seconds=3600)
    plan = dict(
        jobs=[job], scope="test", coverage_policy="test", coverage={}, skipped=[]
    )
    campaign.write(tmp_path / "plan.json", plan)
    campaign.write(
        tmp_path / "state.json",
        dict(state="prepared", plan_sha256=campaign.digest(tmp_path / "plan.json")),
    )
    monkeypatch.setattr(campaign, "check_frozen", lambda plan: None)
    monkeypatch.setattr(campaign, "child", lambda *a: pytest.fail("must not launch"))
    campaign.run(tmp_path, ["main"], 0.01)
    assert campaign.read(tmp_path / "state.json")["state"] == "deadline_reached"
    assert not (tmp_path / "jobs/large").exists()


def test_environment_receipt_excludes_hf_credentials(campaign):
    assert campaign.env_filter(
        dict(HF_TOKEN="secret", HF_HOME="cache", OPKV_BATCH_SIZE="8")
    ) == dict(HF_HOME="cache", OPKV_BATCH_SIZE="8")


def test_plan_mutation_is_rejected_before_launch(campaign, tmp_path):
    campaign.write(tmp_path / "plan.json", dict(jobs=[]))
    campaign.write(
        tmp_path / "state.json",
        dict(plan_sha256=campaign.digest(tmp_path / "plan.json")),
    )
    (tmp_path / "plan.json").write_text(json.dumps(dict(jobs=[], changed=True)))
    with pytest.raises(ValueError, match="plan changed"):
        campaign.run(tmp_path, ["main"], None)


@pytest.fixture
def fake_run(campaign, tmp_path, monkeypatch):
    job = dict(
        id="capture",
        family="main",
        kind="capture",
        dependencies=[],
        environment={},
        estimate_seconds=1,
    )
    plan = dict(
        jobs=[job],
        scope="fault injection",
        coverage_policy="test",
        coverage={},
        skipped=[],
    )
    campaign.write(tmp_path / "plan.json", plan)
    campaign.write(
        tmp_path / "state.json",
        dict(state="prepared", plan_sha256=campaign.digest(tmp_path / "plan.json")),
    )
    monkeypatch.setattr(campaign, "check_frozen", lambda plan: None)
    monkeypatch.setattr(campaign.subprocess, "check_output", lambda *a, **k: "")
    return tmp_path / "jobs/capture/state.json"


def test_verification_failure_and_verifier_fix_reuse_gpu(
    campaign, fake_run, tmp_path, monkeypatch
):
    calls = []
    fail_verification = True

    def execute(command, env, log, status_path, status, timeout):
        phase = "verify" if "verify" in command else "gpu"
        calls.append(phase)
        if phase == "verify" and fail_verification:
            raise RuntimeError("verifier bug")
        campaign.write(
            log.parent / ("verified.json" if phase == "verify" else "capture.json"), {}
        )

    monkeypatch.setattr(campaign, "child", execute)
    with pytest.raises(RuntimeError, match="verifier bug"):
        campaign.run(tmp_path, ["main"], None)
    assert campaign.gpu_checkpoint_valid(campaign.read(fake_run))
    failure_receipts = list((fake_run.parent / "attempt-001").glob("failure-*.json"))
    assert len(failure_receipts) == 1
    fail_verification = False
    campaign.run(tmp_path, ["main"], None)
    assert calls == ["gpu", "verify", "verify"]
    assert campaign.read(fake_run)["attempt"] == 1
    assert campaign.read(fake_run)["verification_attempt"] == 2
    assert "error" not in campaign.read(fake_run)
    assert campaign.read(failure_receipts[0])["error"] == "RuntimeError('verifier bug')"
    monkeypatch.setattr(campaign, "verifier_signature", lambda: ["fixed verifier"])
    campaign.run(tmp_path, ["main"], None)
    assert calls == ["gpu", "verify", "verify", "verify"]
    campaign.run(tmp_path, ["main"], None)
    assert len(calls) == 4


def test_orphan_attempt_directory_and_reused_pid_do_not_block(
    campaign, fake_run, tmp_path, monkeypatch
):
    import os

    (fake_run.parent / "attempt-001").mkdir(parents=True)
    campaign.write(
        fake_run,
        dict(state="running", pid=os.getpid(), pid_start="unrelated-old-process"),
    )

    def execute(command, env, log, status_path, status, timeout):
        campaign.write(log.parent / "verified.json", {})

    monkeypatch.setattr(campaign, "child", execute)
    campaign.run(tmp_path, ["main"], None)
    assert campaign.read(fake_run)["attempt"] == 2


def test_corrupt_gpu_checkpoint_is_not_reused(campaign, tmp_path):
    artifact = tmp_path / "capture.json"
    artifact.write_text("original")
    checkpoint = dict(gpu_artifact_hashes={str(artifact): campaign.digest(artifact)})
    assert campaign.gpu_checkpoint_valid(checkpoint)
    artifact.write_text("truncated")
    assert not campaign.gpu_checkpoint_valid(checkpoint)
    artifact.unlink()
    assert not campaign.gpu_checkpoint_valid(checkpoint)


def test_nested_device_traces_are_protected_by_resume_hashes(campaign, tmp_path):
    trace = tmp_path / "profile-traces" / "cpu.json.gz"
    trace.parent.mkdir()
    trace.write_bytes(b"compressed-device-evidence")
    hashes = campaign.artifact_hashes(tmp_path)
    assert str(trace) in hashes
    state = dict(state="passed", artifact_hashes=hashes)
    assert campaign.reusable(state)
    trace.write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        campaign.reusable(state)


def test_concurrent_runner_lock_refuses_launch(
    campaign, fake_run, tmp_path, monkeypatch
):
    import fcntl

    monkeypatch.setattr(campaign, "child", lambda *a: pytest.fail("must not launch"))
    with (tmp_path / "run.lock").open("w") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(BlockingIOError):
            campaign.run(tmp_path, ["main"], None)
    assert campaign.read(tmp_path / "state.json")["state"] == "prepared"


@pytest.mark.parametrize("leader_exit", [True, False])
def test_child_failure_or_timeout_kills_descendants(campaign, tmp_path, leader_exit):
    import os
    import sys
    import time

    pid_file = tmp_path / "grandchild.pid"
    code = (
        "import subprocess,sys,time; from pathlib import Path; "
        "p=subprocess.Popen([sys.executable,'-c','import time; time.sleep(120)']); "
        f"Path({str(pid_file)!r}).write_text(str(p.pid)); "
        + ("sys.exit(7)" if leader_exit else "time.sleep(120)")
    )
    status = {}
    with pytest.raises(RuntimeError if leader_exit else TimeoutError):
        campaign.child(
            [sys.executable, "-c", code],
            os.environ.copy(),
            tmp_path / "child.log",
            tmp_path / "state.json",
            status,
            1,
        )
    assert "pid" not in campaign.read(tmp_path / "state.json")
    pid = int(pid_file.read_text())
    deadline = time.monotonic() + 2
    while campaign.process_identity(pid) is not None and time.monotonic() < deadline:
        time.sleep(0.01)
    assert campaign.process_identity(pid) is None


def test_recovery_retry_is_finite_and_retains_deadline(campaign, tmp_path, monkeypatch):
    calls = []
    clock = iter([100, 100, 160])
    monkeypatch.setattr(campaign.time, "monotonic", lambda: next(clock))

    def fail(output, families, hours):
        calls.append(hours)
        raise RuntimeError("repeated failure")

    monkeypatch.setattr(campaign, "run", fail)
    with pytest.raises(RuntimeError, match="repeated failure"):
        campaign.run_with_recovery(tmp_path, ["main"], 1, retries=1)
    assert calls == [1, pytest.approx(59 / 60)]


def test_user_stop_is_never_retried(campaign, tmp_path, monkeypatch):
    calls = []

    def stop(*args):
        calls.append(1)
        raise KeyboardInterrupt()

    monkeypatch.setattr(campaign, "run", stop)
    with pytest.raises(KeyboardInterrupt):
        campaign.run_with_recovery(tmp_path, ["main"], None)
    assert len(calls) == 1


def test_sigterm_cleans_up_running_child(campaign, tmp_path):
    import os
    import signal
    import subprocess
    import sys
    import time

    status_path = tmp_path / "state.json"
    code = f"""
import sys, signal, os
from pathlib import Path
sys.path.insert(0, {str(Path(campaign.__file__).parent)!r})
import run_l40_overnight as c

def terminate(*args):
    raise KeyboardInterrupt("test stop")

signal.signal(signal.SIGTERM, terminate)
c.child([sys.executable, "-c", "import time; time.sleep(120)"],
        os.environ.copy(), Path({str(tmp_path / "child.log")!r}),
        Path({str(status_path)!r}), {{}}, 120)
"""
    with (tmp_path / "parent.log").open("w") as log:
        parent = subprocess.Popen([sys.executable, "-c", code], stdout=log, stderr=log)
        try:
            deadline = time.monotonic() + 10
            while not status_path.exists() and time.monotonic() < deadline:
                time.sleep(0.01)
            pid = campaign.read(status_path)["pid"]
            os.kill(parent.pid, signal.SIGTERM)
            parent.wait(timeout=15)
            assert parent.returncode != 0
            assert campaign.process_identity(pid) is None
            assert "pid" not in campaign.read(status_path)
        finally:
            if parent.poll() is None:
                parent.kill()
                parent.wait()


def test_portable_prepare_freezes_local_assets_without_launching_gpu(
    campaign, tmp_path, monkeypatch
):
    root = tmp_path / "checkout"
    root.mkdir()
    original_root = campaign.ROOT
    config = campaign.read(original_root / "configs/report.json")
    campaign.write(root / "configs/report.json", config)
    for key in config["path_settings"]:
        path = root / config["environment"][key]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("native build placeholder")
    campaign.write(
        root / "data/sharegpt-opt-1920.json",
        dict(
            requests=[
                dict(source_id=i, token_sha256=str(i), prompt_token_ids=[i])
                for i in range(50)
            ]
        ),
    )
    campaign.write(
        root / "data/stock-infini-warmup.json",
        dict(
            requests=[
                dict(
                    source_id="calibration",
                    token_sha256="separate",
                    prompt_token_ids=[100],
                )
            ]
        ),
    )
    for name in ("configs/sources.json", "pyproject.toml", "uv.lock"):
        (root / name).write_text("placeholder")
    (root / "src").mkdir()
    (root / "scripts").mkdir()
    for name in ("benchmark_decode.py", "capture_dense_selections.py", "provenance.py"):
        (root / "scripts" / name).write_text("pass\n")
    monkeypatch.setattr(campaign, "ROOT", root)
    monkeypatch.setattr(
        campaign.subprocess,
        "run",
        lambda *a, **k: pytest.fail("prepare must not launch"),
    )
    output = root / "results/campaign"
    plan = campaign.prepare(output)
    assert len(plan["jobs"]) == 233
    for job in plan["jobs"]:
        env = job["environment"]
        assert env["PYTHONPATH"] == str(root / "src")
        assert env["OPKV_AGGREGATION"] == "stock_layer_max"
        assert env["OPKV_EVICTION_POLICY"] == "global_fifo"
        assert env["OPKV_PARTIAL_RATIO"] == ".2"
        assert env["OPKV_OUTPUT_TOKENS"] == "128"
        for key in config["path_settings"]:
            assert Path(env[key]).is_relative_to(root)
    campaign.check_frozen(plan)
    (root / "results/native/pack/host-pack.so").write_text("changed")
    with pytest.raises(ValueError, match="frozen asset changed"):
        campaign.check_frozen(plan)
