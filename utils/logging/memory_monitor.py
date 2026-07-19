import os

import psutil


class MemoryMonitor:
    """Tracks memory usage of the current process."""

    def __init__(self):
        self.process = psutil.Process(os.getpid())
        self.start_memory = self._get_current_memory_mb()
        self.peak_memory = self.start_memory

    def _get_current_memory_mb(self) -> float:
        info = self.process.memory_info()
        return info.rss / (1024 * 1024)

    def check_memory(self) -> dict[str, float]:
        current = self._get_current_memory_mb()
        if current > self.peak_memory:
            self.peak_memory = current

        increase = current - self.start_memory

        return {
            "current_memory_mb": round(current, 2),
            "peak_memory_mb": round(self.peak_memory, 2),
            "memory_increase_mb": round(increase, 2),
            "cpu_percent": psutil.cpu_percent(),
        }
