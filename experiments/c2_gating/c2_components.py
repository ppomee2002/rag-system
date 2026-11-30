"""c2_gating 구성요소: T5 runner / generator engine (실제 또는 mock), GPU 샘플러."""

from __future__ import annotations

import os
import shutil
import subprocess
import threading
import time
from pathlib import Path

from rag.crag_official.t5_service import MockPairRunner, T5PairRunner


# ---------------------------------------------------------------- components
class MockEngine:
    """로컬 smoke 용 generator. prompt 의 함수 (같은 prompt -> 같은 출력). latency 는 sleep."""

    name, model = "mock", "mock-generator"

    def __init__(self, rewrite_s: float = 0.02, generate_s: float = 0.02):
        self.rewrite_s, self.generate_s = rewrite_s, generate_s
        self.lock = threading.Lock()
        self.active = self.max_active = 0

    def complete(self, request):
        from rag.llm.engine import LLMResponse

        with self.lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        t0 = time.perf_counter()
        time.sleep(self.rewrite_s if request.kind == "rewrite" else self.generate_s)
        if request.kind == "rewrite":
            q = request.prompt.rsplit("question: ", 1)[-1].split("\n")[0]
            text = f" {q}, keyword\n"
        else:
            doc = request.prompt.split("Documents: ", 1)[-1][:40]
            text = f" ans:{doc}"
        with self.lock:
            self.active -= 1
        return LLMResponse(
            text,
            self.name,
            self.model,
            prompt_tokens=len(request.prompt.split()),
            completion_tokens=len(text.split()),
            finish_reason="stop",
            t_start=t0,
            t_end=time.perf_counter(),
        )

    def describe(self):
        return {"engine": self.name, "note": "mock — 결과를 성능·정확도로 쓰지 않음"}


def mock_score(text: str) -> float:
    """합성 데이터용: 문서에 GOOD -> 1.0 (flag2), MID -> 0.0 (flag1), 그 외 -2.0 (flag0)."""
    p = text.split(" [SEP] ", 1)[-1]
    return 1.0 if "GOOD" in p else (0.0 if "MID" in p else -2.0)


def build_runner(cfg: dict):
    ev = cfg["evaluator"]
    if ev.get("backend") == "mock":
        m = cfg.get("mock") or {}
        return MockPairRunner(
            mock_score, m.get("t5_seconds_per_pair", 0.005), m.get("t5_seconds_per_batch", 0.0)
        )
    from rag.crag_official.evaluator import build_backend

    if ev.get("backend") != "t5":
        raise SystemExit(
            "c2_gating 은 evaluator.backend=t5 (실제 GPU 실행) 또는 mock 만 지원 "
            "(cache 는 T5 시간을 재현하지 않음)"
        )
    return T5PairRunner(build_backend(ev))


def build_engine(cfg: dict):
    if cfg["llm"].get("provider") == "mock":
        m = cfg.get("mock") or {}
        return MockEngine(m.get("rewrite_s", 0.02), m.get("generate_s", 0.02))
    from rag.crag_official.completion_engine import build_generator_engine

    return build_generator_engine(cfg["llm"])


class GpuSampler:
    """nvidia-smi -lms 로 GPU 사용률·메모리 샘플 (없으면 기록하지 않음)."""

    def __init__(self, path: Path, interval_ms: int):
        self.path, self.interval_ms = path, interval_ms
        self.proc = None

    def start(self):
        if self.interval_ms <= 0 or shutil.which("nvidia-smi") is None:
            return self
        self.f = open(self.path, "w", encoding="utf-8")  # noqa: SIM115
        self.proc = subprocess.Popen(
            [
                "nvidia-smi",
                "--query-gpu=timestamp,index,utilization.gpu,memory.used",
                "--format=csv,noheader,nounits",
                f"-lms={self.interval_ms}",
            ],
            stdout=self.f,
            stderr=subprocess.DEVNULL,
        )
        return self

    def stop(self) -> dict | None:
        if self.proc is None:
            return None
        self.proc.terminate()
        self.proc.wait(10)
        self.f.close()
        per: dict[str, list[float]] = {}
        for line in self.path.read_text(encoding="utf-8").splitlines():
            parts = [x.strip() for x in line.split(",")]
            if len(parts) == 4:
                try:
                    per.setdefault(parts[1], []).append(float(parts[2]))
                except ValueError:
                    pass
        return {
            f"gpu{k}": {
                "n": len(v),
                "util_mean": sum(v) / len(v) if v else None,
                "util_busy_frac": sum(x > 0 for x in v) / len(v) if v else None,
            }
            for k, v in sorted(per.items())
        }


# ---------------------------------------------------------------- host (CPU / 메모리) 샘플러
HOST_COLS = (
    "t",
    "sys_busy_frac",
    "procs_running",
    "load1",
    "mem_avail_mib",
    "swap_used_mib",
    "own_cpu_cores",
    "own_threads",
    "vllm_cpu_cores",
    "ctxt_per_s",
)


def _read(path: str) -> str | None:
    try:
        with open(path, encoding="utf-8") as f:
            return f.read()
    except OSError:
        return None


def _proc_cpu_ticks(pid: str) -> tuple[int, int] | None:
    """(/proc/<pid>/stat utime+stime, num_threads).

    comm 에 공백·괄호가 있어도 되게 ')' 뒤를 자른다."""
    s = _read(f"/proc/{pid}/stat")
    if not s:
        return None
    f = s[s.rfind(")") + 2 :].split()
    return int(f[11]) + int(f[12]), int(f[17])


class HostSampler:
    """/proc 으로 host CPU·run queue·메모리·swap, 이 프로세스와 vLLM 프로세스의 CPU 사용
    (core 수 단위)
    을 샘플한다 (Linux 전용, 없으면 기록하지 않음). t = perf_counter - t0 (job 시각과 같은 기준).
    GPU 분리 뒤에도 grading 지연이 남을 때 CPU 포화 / GIL / 메모리 압박을 구분하기 위한
    보조 지표."""

    def __init__(self, path: Path, interval_ms: int, t0: float):
        self.path, self.interval_ms, self.t0 = path, interval_ms, t0
        self.thread: threading.Thread | None = None
        self.stop_ev = threading.Event()
        self.rows: list[tuple] = []

    @staticmethod
    def available() -> bool:
        return _read("/proc/stat") is not None

    def _vllm_pids(self) -> list[str]:
        own = str(os.getpid())
        out = []
        for p in os.listdir("/proc"):
            if not p.isdigit() or p == own:
                continue
            cmd = _read(f"/proc/{p}/cmdline")
            if cmd and "vllm" in cmd:
                out.append(p)
        return out

    def _snap(self) -> dict:
        st = (_read("/proc/stat") or "").splitlines()
        cpu = [int(x) for x in st[0].split()[1:]] if st else []
        kv = {ln.split()[0]: ln.split()[1:] for ln in st[1:] if ln}
        mem = {
            ln.split(":")[0]: int(ln.split()[1])
            for ln in (_read("/proc/meminfo") or "").splitlines()
            if ":" in ln and len(ln.split()) >= 2
        }
        own = _proc_cpu_ticks("self") or (0, 0)
        vt = 0
        for p in self._vllm_pids():
            x = _proc_cpu_ticks(p)
            vt += x[0] if x else 0
        return {
            "t": time.perf_counter(),
            "total": sum(cpu),
            "idle": (cpu[3] + cpu[4]) if len(cpu) > 4 else 0,  # idle + iowait
            "running": int((kv.get("procs_running") or [0])[0]),
            "ctxt": int((kv.get("ctxt") or [0])[0]),
            "load1": float(((_read("/proc/loadavg") or "0").split() or ["0"])[0]),
            "mem_avail_mib": mem.get("MemAvailable", 0) / 1024,
            "swap_used_mib": (mem.get("SwapTotal", 0) - mem.get("SwapFree", 0)) / 1024,
            "own_ticks": own[0],
            "own_threads": own[1],
            "vllm_ticks": vt,
        }

    def _loop(self):
        hz = os.sysconf("SC_CLK_TCK") if hasattr(os, "sysconf") else 100
        prev = self._snap()
        with open(self.path, "w", encoding="utf-8") as f:
            f.write(",".join(HOST_COLS) + "\n")
            while not self.stop_ev.wait(self.interval_ms / 1000):
                cur = self._snap()
                dt = max(cur["t"] - prev["t"], 1e-9)
                dtot = max(cur["total"] - prev["total"], 1)
                row = (
                    cur["t"] - self.t0,
                    1 - (cur["idle"] - prev["idle"]) / dtot,
                    cur["running"],
                    cur["load1"],
                    cur["mem_avail_mib"],
                    cur["swap_used_mib"],
                    (cur["own_ticks"] - prev["own_ticks"]) / hz / dt,
                    cur["own_threads"],
                    max(0, cur["vllm_ticks"] - prev["vllm_ticks"]) / hz / dt,
                    (cur["ctxt"] - prev["ctxt"]) / dt,
                )
                self.rows.append(row)
                f.write(",".join(f"{x:.6g}" for x in row) + "\n")
                f.flush()
                prev = cur

    def start(self):
        if self.interval_ms <= 0 or not self.available():
            return self
        self.thread = threading.Thread(target=self._loop, name="host-sampler", daemon=True)
        self.thread.start()
        return self

    def stop(self) -> dict | None:
        if self.thread is None:
            return None
        self.stop_ev.set()
        self.thread.join(10)
        rows = self.rows
        if not rows:
            return {"n": 0}

        def col(k):
            i = HOST_COLS.index(k)
            return [r[i] for r in rows]

        def mm(xs):
            return {"mean": sum(xs) / len(xs), "max": max(xs)}

        return {
            "n": len(rows),
            "n_cpu": os.cpu_count(),
            "sys_busy_frac": mm(col("sys_busy_frac")),
            "frac_samples_sys_busy_ge_0.9": sum(x >= 0.9 for x in col("sys_busy_frac")) / len(rows),
            "procs_running": mm(col("procs_running")),
            "own_cpu_cores": mm(col("own_cpu_cores")),
            "vllm_cpu_cores": mm(col("vllm_cpu_cores")),
            "mem_avail_mib_min": min(col("mem_avail_mib")),
            "swap_used_mib_max": max(col("swap_used_mib")),
        }


# ---------------------------------------------------------------- GPU 배치 메타데이터
def _cmd(args: list[str]) -> str | None:
    if shutil.which(args[0]) is None:
        return None
    try:
        return subprocess.run(args, capture_output=True, text=True, timeout=20).stdout
    except (OSError, subprocess.SubprocessError):
        return None


def _gpu_set(v) -> list[str] | None:
    if v in (None, ""):
        return None
    return [x.strip() for x in str(v).split(",") if x.strip()]


def placement_info(vllm_launch: dict | None, label: str | None = None) -> dict:
    """T5 (이 프로세스) 와 vLLM 의 물리 GPU, 배치 (shared / separated), topology, host 사양.

    T5 GPU = 이 프로세스의 CUDA_VISIBLE_DEVICES (evaluator.device 는 그 안의 cuda:0),
    vLLM GPU = launch 기록의 cuda_visible_devices. 둘 다 인덱스일 때만 판정한다."""
    t5 = _gpu_set(os.environ.get("CUDA_VISIBLE_DEVICES"))
    vl = _gpu_set((vllm_launch or {}).get("cuda_visible_devices"))
    if t5 is None or vl is None:
        derived = "unknown"
    else:
        derived = "shared" if set(t5) & set(vl) else "separated"
    mem = {
        ln.split(":")[0]: int(ln.split()[1])
        for ln in (_read("/proc/meminfo") or "").splitlines()
        if ":" in ln and len(ln.split()) >= 2
    }
    out = {
        "t5_cuda_visible_devices": t5,
        "vllm_cuda_visible_devices": vl,
        "placement_derived": derived,
        "placement_label": label,
        "label_matches_derived": None if label is None else label == derived,
        "nvidia_smi_L": _cmd(["nvidia-smi", "-L"]),
        "nvidia_smi_topo": _cmd(["nvidia-smi", "topo", "-m"]),
        "gpu_compute_apps": _cmd(
            [
                "nvidia-smi",
                "--query-compute-apps=gpu_uuid,pid,process_name,used_memory",
                "--format=csv,noheader",
            ]
        ),
        "n_cpu": os.cpu_count(),
        "mem_total_mib": mem.get("MemTotal", 0) / 1024 or None,
        "swap_total_mib": mem.get("SwapTotal", 0) / 1024 if mem else None,
    }
    return out
