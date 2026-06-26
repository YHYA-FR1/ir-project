"""Internal phase timers for index cache warm/cold diagnostics."""

from __future__ import annotations

import time
from dataclasses import dataclass, field


@dataclass
class PhaseTimer:
    """Accumulate monotonic timings for warm-start audit phases."""

    phases: dict[str, float] = field(default_factory=dict)
    _stack: list[tuple[str, float]] = field(default_factory=list, repr=False)

    def start(self, name: str) -> None:
        self._stack.append((name, time.monotonic()))

    def stop(self, name: str | None = None) -> float:
        if not self._stack:
            return 0.0
        label, t0 = self._stack.pop()
        if name is not None and name != label:
            raise ValueError(f"PhaseTimer stop mismatch: expected {label!r}, got {name!r}")
        elapsed = time.monotonic() - t0
        self.phases[label] = self.phases.get(label, 0.0) + elapsed
        return elapsed

    def record(self, name: str, seconds: float) -> None:
        self.phases[name] = self.phases.get(name, 0.0) + seconds

    def total(self) -> float:
        return sum(self.phases.values())

    def format_report(self, *, title: str = "Warm-start phase timings") -> str:
        lines = [title, ""]
        width = max((len(name) for name in self.phases), default=10)
        for name, seconds in self.phases.items():
            lines.append(f"{name.ljust(width)} .......... {seconds:.3f} s")
        lines.append("")
        lines.append(f"{'TOTAL'.ljust(width)} .......... {self.total():.3f} s")
        return "\n".join(lines)
