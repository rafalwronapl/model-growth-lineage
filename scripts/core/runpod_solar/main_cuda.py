"""Canonical, budgeted E3b SOLAR CUDA run with the frozen scientific stages."""
import functools
import gc
import json
import os
from pathlib import Path
import signal
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = ROOT / "runs/SOLAR_E3B_CUDA_MAIN"
ADMIT = ROOT / "runs/SOLAR_E3B_CUDA_ADMISSION"
PILOT = ADMIT / "pilot"
CAP = 20_000_000   # one logical forward = one row through one decoder layer
MAX_SECONDS = 10_800


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def canonical_token():
    lock = read(ROOT / "operations/research_worker.lock")
    snapshot = read(ADMIT / "snapshot.json")
    if lock["snapshot_sha256"] != snapshot["snapshot_sha256"]:
        raise RuntimeError("Use the reviewed canonical launcher")
    return lock["token"]


def main():
    token = canonical_token()
    if OUT.exists() and any(OUT.iterdir()):
        raise RuntimeError("MAIN requires an empty output tree")
    timing = read(PILOT / "pilot_E3.json")
    env = read(PILOT / "cuda_environment.json")
    if not (timing["PASS"] and 0 < timing["eta_h"] <= 2
            and (PILOT / "exit.txt").read_text().strip() == "0"):
        raise RuntimeError("The accepted pilot is required")

    os.environ.pop("E3_TEST_CFG", None)
    os.environ.pop("E3_DRY", None)
    os.environ.pop("E3_STOP_AFTER_UNITS", None)
    os.environ.update(E3S_OUT=str(OUT), ATLAS_WEIGHTS_NOMMAP="1",
                      STREAM_CHUNK_ROWS="1536", ATLAS_THREADS="3",
                      HF_HUB_OFFLINE="1")
    sys.path[:0] = [str(HERE), str(HERE.parent)]

    import torch
    from device_stream import DeviceStream, use_fp32
    import run_e3b_solar as solar
    import run as cpu_reference

    if not torch.cuda.is_available() or (
        torch.__version__ != env["torch"]
        or torch.version.cuda != env["cuda"]
        or torch.cuda.get_device_name() != env["gpu"]
    ):
        raise RuntimeError("GPU and software must match the accepted pilot")
    use_fp32("cuda")
    runner = solar.install()
    runner.check_code("all")
    runner.lowprio()
    torch.cuda.reset_peak_memory_stats()
    batches = 0
    work = 0
    stage = "initializing"

    def charge(x):
        nonlocal batches, work
        next_work = work + len(x)
        if next_work > CAP:
            raise RuntimeError("Reviewed row-layer budget exhausted")
        batches += 1
        work = next_work

    def save_accounting():
        runner.jdump(OUT / "accounting.json", dict(
            token=token, stage=stage, batches=batches, row_layers=work, cap=CAP,
            peak_reserved_vram_bytes=torch.cuda.max_memory_reserved(),
        ))

    class CountedStream(DeviceStream):
        def step_full(self, x):
            charge(x)
            return super().step_full(x)

        def step_last(self, x, *args, **kwargs):
            charge(x)
            return super().step_last(x, *args, **kwargs)

    def stream(model):
        if model not in runner._S:
            runner._S.clear()
            runner._WD.clear()
            gc.collect()
            torch.cuda.empty_cache()
            runner._S[model] = CountedStream(runner.MODEL_DIR[model], "cuda")
        return runner._S[model]

    runner.stream = stream
    old_parity = cpu_reference.parity_stream_atlas

    @functools.wraps(old_parity)
    def measured_parity(reference, rows, targets, mine):
        step = reference.step

        def counted(x):
            charge(x)
            return step(x)

        reference.step = counted
        return old_parity(reference, rows, targets, mine)

    cpu_reference.parity_stream_atlas = measured_parity

    def timeout(signum, frame):
        raise TimeoutError("Reviewed three-hour wall limit reached")

    def require_freeze(number):
        import subprocess
        marker = read(OUT / f"FROZEN_Z{number}_E3.json")
        tag = subprocess.check_output(
            ["git", "rev-list", "-n", "1", solar.ZTAG[number]], text=True
        ).strip()
        if not tag or marker.get("commit") != tag:
            raise RuntimeError(f"Missing committed Z{number} freeze")

    def validate_checks():
        if "skipped" in read(OUT / "parent_records.json"):
            return
        checks = read(OUT / "checks.json")
        if not (checks["dummy_pass"] and checks["stream_atlas_parity"]["pass_"]):
            raise RuntimeError("Real-model sham or CPU/CUDA reference parity failed")

    OUT.mkdir(parents=True, exist_ok=True)
    signal.signal(signal.SIGALRM, timeout)
    signal.alarm(MAX_SECONDS)
    save_accounting()
    try:
        for stage in ("tasks", "gate", "parent", "z2", "checks", "c1", "z3", "c2"):
            print(f"CUDA MAIN stage {stage}", flush=True)
            solar.main(runner, stage)
            if stage == "tasks" and read(OUT / "tasks_E3_Yi.json") != read(PILOT / "tasks_E3_Yi.json"):
                raise RuntimeError("Task preflight differs from the CUDA pilot")
            if stage in ("z2", "z3"):
                require_freeze(int(stage[1]))
            if stage == "checks":
                validate_checks()
            save_accounting()
        if runner._an().need_valid2(OUT):
            stage = "valid2"
            solar.main(runner, stage)
        stage = "analyze"
        solar.main(runner, stage)
        stage = "done"
    finally:
        signal.alarm(0)
        save_accounting()


if __name__ == "__main__":
    main()
