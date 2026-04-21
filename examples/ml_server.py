"""
Example: ML inference server startup

A common pattern in ML serving: multiple worker threads or async request
handlers all need the same model, but the model should only load once.
Without coordination, the first N concurrent requests each try to load a
4GB model simultaneously - OOMing the machine and taking 30 seconds each.

This example shows three variants:
  1. Sync (threaded workers, e.g. gunicorn with multiple threads)
  2. Async (async framework, e.g. FastAPI / aiohttp)
  3. Per-model keyed loading (serving multiple models)

Run with: python examples/ml_server.py
"""

import asyncio
import threading
import time
from once import once, async_once, KeyedOnce


# ---------------------------------------------------------------------------
# 1. Sync: threaded workers
# ---------------------------------------------------------------------------

@once
def load_model():
    """
    Simulate loading a large model from disk.
    In production: torch.load(), transformers.from_pretrained(), etc.
    """
    print("  [model] loading... (this runs exactly once)")
    time.sleep(0.1)  # simulate 30-second load in a real system
    return {"weights": "loaded", "version": "resnet50-v2"}


def handle_request(request_id: int) -> dict:
    model = load_model()  # safe from any thread
    return {"request": request_id, "model_version": model["version"]}


def demo_threaded():
    print("\n--- Threaded workers (gunicorn-style) ---")
    results = []
    lock = threading.Lock()

    def worker(i):
        result = handle_request(i)
        with lock:
            results.append(result)

    # Simulate 20 concurrent requests arriving at startup.
    threads = [threading.Thread(target=worker, args=(i,)) for i in range(20)]
    t0 = time.monotonic()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    elapsed = time.monotonic() - t0

    print(f"  {len(results)} requests handled in {elapsed:.2f}s")
    print(f"  All got version: {results[0]['model_version']!r}")
    assert len(set(r["model_version"] for r in results)) == 1


# ---------------------------------------------------------------------------
# 2. Async: concurrent request handlers
# ---------------------------------------------------------------------------

@async_once
async def load_model_async():
    print("  [async model] loading... (this runs exactly once)")
    await asyncio.sleep(0.1)
    return {"weights": "loaded", "version": "gpt2-medium"}


async def handle_async_request(request_id: int) -> dict:
    model = await load_model_async()
    return {"request": request_id, "model_version": model["version"]}


async def demo_async():
    print("\n--- Async handlers (FastAPI-style) ---")
    t0 = time.monotonic()
    results = await asyncio.gather(
        *[handle_async_request(i) for i in range(50)]
    )
    elapsed = time.monotonic() - t0

    print(f"  {len(results)} requests handled in {elapsed:.2f}s")
    print(f"  All got version: {results[0]['model_version']!r}")
    assert len(set(r["model_version"] for r in results)) == 1


# ---------------------------------------------------------------------------
# 3. Per-model: keyed loading
# ---------------------------------------------------------------------------

_model_registry = KeyedOnce()

def _load_model_by_name(name: str) -> dict:
    print(f"  [keyed] loading model {name!r}...")
    time.sleep(0.05)
    return {"name": name, "version": "1.0"}

def get_model(name: str) -> dict:
    """Load model `name` exactly once, regardless of concurrent requests."""
    return _model_registry.call(name, _load_model_by_name, (name,), {})


def demo_keyed():
    print("\n--- Per-model keyed loading ---")
    results = {}
    lock = threading.Lock()

    def worker(model_name, request_id):
        model = get_model(model_name)
        with lock:
            results[(model_name, request_id)] = model

    # 10 threads each for 3 different models = 30 threads total.
    # Each model loads exactly once; different models load in parallel.
    threads = []
    for model in ("resnet50", "bert-base", "gpt2"):
        for i in range(10):
            threads.append(threading.Thread(target=worker, args=(model, i)))

    t0 = time.monotonic()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    elapsed = time.monotonic() - t0

    for model in ("resnet50", "bert-base", "gpt2"):
        versions = {r["version"] for (m, _), r in results.items() if m == model}
        print(f"  {model}: {len(versions)} unique version(s) loaded")
        assert versions == {"1.0"}

    print(f"  30 requests across 3 models handled in {elapsed:.2f}s")
    print(f"  (3 loads in parallel ≈ {0.05:.2f}s, not 30 × 0.05 = {30*0.05:.2f}s)")


if __name__ == "__main__":
    demo_threaded()
    asyncio.run(demo_async())
    demo_keyed()
    print("\nAll examples passed.")
