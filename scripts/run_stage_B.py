"""Stage B (27 classes) - run the 9 trainings one after another on the laptop, with a
temperature guard. Team decision, 4 Dec 2026: Stage B is trained on the laptop
(faster than Colab for this job, no cost), unattended.

Example:
    .venv\\Scripts\\python.exe scripts\\run_stage_B.py

Trainings (same settings as step 4B.3b, "4B2"), in this order so the most important
results come first: MobileNetV2 (the app's model) x seeds 42, 43, 44, then
EfficientNet-B0 x 3, then the simple CNN (up to 60 epochs) x 3.

Restartable: a training whose config.json exists (train.py writes it at the very end)
is finished and skipped. An unfinished one starts again from the beginning.

Temperature guard: every --check seconds the GPU temperature (nvidia-smi) and the
laptop's thermal zones (Windows sensors) are read. If one is too hot, every process of
the training (main + photo loader workers) is PAUSED (suspended, nothing is lost);
when everything has cooled down it is resumed. The laptop's own protection
(slowing down / switching off) still works underneath; this guard acts earlier.

Outputs:
    results/runs/stage_B_4B2/log_<model>_seed<seed>.txt   what train.py printed
    results/runs/stage_B_4B2/status.txt                   current job, temperatures, state
    results/runs/stage_B_4B2/temperatures.csv             every reading (for the report)
    + train.py's usual outputs (history.csv, config.json, curves.png, best.pt)
"""

import argparse
import csv
import ctypes
import json
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PYTHON = PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"
OUT = PROJECT_ROOT / "results" / "runs" / "stage_B_4B2"
COMMON = ["--stage", "B", "--tag", "4B2", "--real-sets", "plantdoc", "potato", "--select-by", "average",
          "--plantdoc-share", "0.30", "--paste", "0.65", "--augment", "strong", "--patience", "8"]
JOBS = ([("mobilenet_v2", s, ["--pretrained"]) for s in (42, 43, 44)]
        + [("efficientnet_b0", s, ["--pretrained"]) for s in (42, 43, 44)]
        + [("simple_cnn", s, ["--epochs", "60"]) for s in (42, 43, 44)])


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run the Stage B trainings with a temperature guard.")
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--gpu-max", type=float, default=85, help="pause above this GPU temperature (C)")
    p.add_argument("--zone-max", type=float, default=90, help="pause above this thermal zone temperature (C)")
    p.add_argument("--gpu-resume", type=float, default=72, help="resume when the GPU is at or below this")
    p.add_argument("--zone-resume", type=float, default=78, help="resume when every zone is at or below this")
    p.add_argument("--check", type=float, default=20, help="seconds between temperature readings")
    p.add_argument("--dry-run", action="store_true", help="only list the jobs and read the temperatures once")
    return p.parse_args()


# ---- temperatures -------------------------------------------------------------
def gpu_temp() -> float | None:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=20).stdout
        return float(out.strip().splitlines()[0])
    except Exception:
        return None


def zone_temps() -> dict[str, float]:
    """Windows thermal zones (degrees C). Empty if Windows does not give them."""
    cmd = ("Get-CimInstance -Namespace root/cimv2 -ClassName "
           "Win32_PerfFormattedData_Counters_ThermalZoneInformation | "
           "ForEach-Object { $_.Name + '=' + ($_.HighPrecisionTemperature / 10 - 273.15) }")
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command", cmd],
                             capture_output=True, text=True, timeout=30).stdout
        return {k: round(float(v.replace(",", ".")), 1)
                for k, v in (line.rsplit("=", 1) for line in out.splitlines() if "=" in line)}
    except Exception:
        return {}


# ---- pausing every process of a training -----------------------------------------
PROCESS_SUSPEND_RESUME = 0x0800


def process_tree(pid: int) -> list[int]:
    """The training process and all processes started by it (photo loader workers)."""
    cmd = "Get-CimInstance Win32_Process | ForEach-Object { \"$($_.ProcessId) $($_.ParentProcessId)\" }"
    out = subprocess.run(["powershell", "-NoProfile", "-Command", cmd], capture_output=True, text=True,
                         timeout=30).stdout
    children: dict[int, list[int]] = {}
    pairs = [tuple(map(int, l.split())) for l in out.splitlines() if len(l.split()) == 2]
    for p, parent in pairs:
        children.setdefault(parent, []).append(p)
    tree, todo = [], [pid]
    while todo:
        p = todo.pop()
        tree.append(p)
        todo += children.get(p, [])
    return tree


def set_paused(pids: list[int], pause: bool) -> None:
    ntdll, kernel32 = ctypes.WinDLL("ntdll"), ctypes.WinDLL("kernel32")
    for pid in pids:
        h = kernel32.OpenProcess(PROCESS_SUSPEND_RESUME, False, pid)
        if h:
            (ntdll.NtSuspendProcess if pause else ntdll.NtResumeProcess)(h)
            kernel32.CloseHandle(h)


# ---- main ----------------------------------------------------------------------
class Guard(threading.Thread):
    """Reads temperatures, pauses / resumes the current training, writes status files."""

    def __init__(self, args):
        super().__init__(daemon=True)
        self.args, self.proc, self.job, self.paused = args, None, "-", False
        self.pause_count, self.paused_seconds, self.stop = 0, 0.0, False
        self.csv = (OUT / "temperatures.csv").open("a", newline="", encoding="utf-8")
        self.writer = csv.writer(self.csv)

    def run(self):
        while not self.stop:
            g, z = gpu_temp(), zone_temps()
            hot = (g is not None and g > self.args.gpu_max) or any(v > self.args.zone_max for v in z.values())
            cool = (g is None or g <= self.args.gpu_resume) and all(v <= self.args.zone_resume for v in z.values())
            proc = self.proc
            if proc and proc.poll() is None:
                if hot and not self.paused:
                    set_paused(process_tree(proc.pid), True)
                    self.paused, self.pause_count, self.paused_since = True, self.pause_count + 1, time.time()
                elif self.paused and cool:
                    set_paused(process_tree(proc.pid), False)
                    self.paused, self.paused_seconds = False, self.paused_seconds + time.time() - self.paused_since
            now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            self.writer.writerow([now, self.job, g, json.dumps(z), "paused" if self.paused else "running"])
            self.csv.flush()
            (OUT / "status.txt").write_text(
                f"{now} | job {self.job} | GPU {g} C | zones {z} | "
                f"{'PAUSED (too hot)' if self.paused else 'running'} | pauses so far {self.pause_count}, "
                f"{self.paused_seconds / 60:.1f} min\n", encoding="utf-8")
            time.sleep(self.args.check)


def finished(model: str, seed: int) -> bool:
    return (OUT / f"{model}_seed{seed}" / "config.json").exists()


def main() -> None:
    args = parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    todo = [j for j in JOBS if not finished(j[0], j[1])]
    print(f"{len(JOBS) - len(todo)} of {len(JOBS)} trainings already finished; to do: "
          + ", ".join(f"{m} seed {s}" for m, s, _ in todo))
    print(f"now: GPU {gpu_temp()} C, zones {zone_temps()}")
    if args.dry_run:
        return
    guard = Guard(args)
    guard.start()
    for model, seed, extra in todo:
        guard.job = f"{model} seed {seed}"
        cmd = [str(PYTHON), "-X", "utf8", str(PROJECT_ROOT / "scripts" / "train.py"), "--model", model,
               "--seed", str(seed), "--workers", str(args.workers), *COMMON, *extra]
        log = OUT / f"log_{model}_seed{seed}.txt"
        print(f"{datetime.now():%H:%M} start {model} seed {seed} -> {log.name}", flush=True)
        with log.open("w", encoding="utf-8") as f:
            guard.proc = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=PROJECT_ROOT)
            code = guard.proc.wait()
        print(f"{datetime.now():%H:%M} end   {model} seed {seed}: "
              f"{'finished' if code == 0 and finished(model, seed) else f'FAILED (exit code {code}), see log'}",
              flush=True)
    guard.stop = True
    (OUT / "status.txt").write_text(f"{datetime.now():%Y-%m-%d %H:%M:%S} | ALL DONE | "
                                    f"{sum(finished(m, s) for m, s, _ in JOBS)} of {len(JOBS)} finished | "
                                    f"pauses {guard.pause_count}\n", encoding="utf-8")
    print("all done")


if __name__ == "__main__":
    main()
