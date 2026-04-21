"""
Benchmarks for once overhead.

Two measurements:

1. Hot-path overhead: steady-state cost of calling @once after the first
   successful execution. Reported as median to avoid lock-jitter outliers
   that inflate the mean. Run in a tight single-threaded loop to isolate
   the coordination cost from OS scheduling noise.

2. Contention throughput: wall time for N threads to all receive a result
   where the guarded function takes T seconds. Demonstrates that @once
   scales linearly with execution time, not with caller count.

Run with: python benchmarks/bench.py
"""

import statistics
import threading
import time

from once import once


def _median_ns(fn, n: int = 200_000) -> tuple[float, float]:
    """
    Return (median_ns, p99_ns) over n calls.

    Uses median - not mean - to avoid outliers from OS scheduler
    preemption and lock contention on unrelated resources.
    """
    times = []
    for _ in range(n):
        t0 = time.perf_counter_ns()
        fn()
        times.append(time.perf_counter_ns() - t0)
    times.sort()
    median = times[len(times) // 2]
    p99 = times[int(len(times) * 0.99)]
    return float(median), float(p99)


def bench_hot_path() -> None:
    """
    Measure the incremental cost of @once over a raw function call.

    The hot path (after first execution) is: acquire lock, check int,
    release lock, return cached value. On modern hardware this is a
    single uncontended mutex round-trip.
    """

    def raw() -> int:
        return 42

    @once
    def guarded() -> int:
        return 42

    guarded()  # warm up - ensure we're on the fast path

    # Discard first 1000 calls (JIT warm-up equivalent for CPython)
    for _ in range(1000):
        raw()
        guarded()

    raw_med, raw_p99 = _median_ns(raw)
    once_med, once_p99 = _median_ns(guarded)
    overhead_med = once_med - raw_med

    print("\n--- Hot-path overhead (single thread, post-execution) ---")
    print(f"  raw call     median={raw_med:6.0f}ns  p99={raw_p99:6.0f}ns")
    print(f"  @once (hot)  median={once_med:6.0f}ns  p99={once_p99:6.0f}ns")
    print(f"  overhead     median={overhead_med:+.0f}ns")
    print()


def bench_contention(n_threads: int, execution_ms: float = 50.0) -> None:
    """
    Measure how well @once scales under concurrent callers.

    If coordination were perfect, wall time ≈ execution_ms regardless of
    thread count. In practice, thread scheduling adds a small constant.
    The key metric is "speedup vs serial" - how much faster than if every
    thread ran the function independently.
    """
    execution_s = execution_ms / 1000.0

    @once
    def guarded_init() -> str:
        time.sleep(execution_s)
        return "ready"

    results: list[str] = []
    lock = threading.Lock()

    def worker() -> None:
        val = guarded_init()
        with lock:
            results.append(val)

    threads = [threading.Thread(target=worker) for _ in range(n_threads)]

    t0 = time.perf_counter()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    elapsed_ms = (time.perf_counter() - t0) * 1000

    serial_ms = execution_ms * n_threads
    speedup = serial_ms / elapsed_ms
    overhead_ms = elapsed_ms - execution_ms

    print(f"--- Contention: {n_threads} threads, {execution_ms:.0f}ms execution ---")
    print(f"  serial cost (no coordination):  {serial_ms:>8.0f}ms")
    print(f"  actual wall time:               {elapsed_ms:>8.0f}ms")
    print(f"  coordination overhead:          {overhead_ms:>8.0f}ms")
    print(f"  speedup vs serial:              {speedup:>8.1f}×")
    print(f"  all {n_threads} results correct: {all(r == 'ready' for r in results)}")
    print()


if __name__ == "__main__":
    bench_hot_path()
    bench_contention(n_threads=10)
    bench_contention(n_threads=50)
    bench_contention(n_threads=200)
