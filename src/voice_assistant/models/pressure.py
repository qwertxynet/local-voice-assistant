"""Memory-pressure and PSI monitor for dynamic 3591 -> 3520 offloading with hysteresis."""
from __future__ import annotations

from pathlib import Path
import time


def read_memory_pressure(
    meminfo_path: Path = Path("/proc/meminfo"),
    psi_path: Path = Path("/proc/pressure/memory"),
) -> tuple[float, float, float]:
    """Return (avail_gb, total_gb, psi_some_avg10)."""
    total_kb = 0
    avail_kb = 0
    try:
        for line in meminfo_path.read_text(encoding="utf-8").splitlines():
            k, _, v = line.partition(":")
            if k == "MemTotal":
                total_kb = int(v.strip().split()[0])
            elif k == "MemAvailable":
                avail_kb = int(v.strip().split()[0])
    except (OSError, ValueError):
        pass

    psi_avg10 = 0.0
    try:
        for line in psi_path.read_text(encoding="utf-8").splitlines():
            if line.startswith("some "):
                for tok in line.split():
                    if tok.startswith("avg10="):
                        psi_avg10 = float(tok.split("=", 1)[1])
                        break
                break
    except (OSError, ValueError):
        pass

    return avail_kb / (1024 * 1024), total_kb / (1024 * 1024), psi_avg10


class MemoryPressureMonitor:
    """Hysteresis-based memory pressure detector for offloading heavy tasks off 3591."""

    def __init__(
        self,
        low_avail_pct: float = 0.15,
        recover_avail_pct: float = 0.25,
        high_psi_avg10: float = 10.0,
        recover_psi_avg10: float = 2.0,
        recover_hold_s: float = 30.0,
    ):
        self.low_avail_pct = low_avail_pct
        self.recover_avail_pct = recover_avail_pct
        self.high_psi_avg10 = high_psi_avg10
        self.recover_psi_avg10 = recover_psi_avg10
        self.recover_hold_s = recover_hold_s
        self.offloading = False
        self._healthy_since: float | None = None

    def update(self, avail_gb: float, total_gb: float, psi_avg10: float, now: float | None = None) -> bool:
        now = time.monotonic() if now is None else now
        avail_pct = (avail_gb / total_gb) if total_gb > 0 else 1.0
        stressed = (avail_pct < self.low_avail_pct) or (psi_avg10 > self.high_psi_avg10)
        healthy = (avail_pct >= self.recover_avail_pct) and (psi_avg10 <= self.recover_psi_avg10)

        if stressed:
            self.offloading = True
            self._healthy_since = None
        elif self.offloading:
            if healthy:
                if self._healthy_since is None:
                    self._healthy_since = now
                elif now - self._healthy_since >= self.recover_hold_s:
                    self.offloading = False
                    self._healthy_since = None
            else:
                self._healthy_since = None
        return self.offloading

    def should_offload(self) -> bool:
        avail, total, psi = read_memory_pressure()
        return self.update(avail, total, psi)
