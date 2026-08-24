"""
Anyon GPU-tier worker.

Pulls jobs from a Redis list, runs the simulation (GPU via cupy if present,
CPU numpy fallback otherwise), writes the result to a Redis key with a TTL,
and updates a status key the Node backend can poll.

Run:
    python3 worker.py

Environment:
    REDIS_URL      default redis://localhost:6379/0
    QUEUE_KEY      default anyon:gpu:jobs
    RESULT_TTL_SEC default 3600
"""
import json
import os
import time
import traceback

import redis

from engine import simulate, sample, GPU_BACKEND

REDIS_URL = os.environ.get("REDIS_URL", "redis://localhost:6379/0")
QUEUE_KEY = os.environ.get("QUEUE_KEY", "anyon:gpu:jobs")
RESULT_TTL_SEC = int(os.environ.get("RESULT_TTL_SEC", "3600"))

# socket_timeout must exceed the BRPOP blocking timeout below, or the
# client's own socket read timeout fires first and looks like a dropped
# connection. socket_timeout=None (block indefinitely) is simplest and
# correct here since BRPOP's timeout already bounds each call.
r = redis.Redis.from_url(REDIS_URL, decode_responses=True, socket_timeout=None)


def status_key(job_id):
    return f"anyon:gpu:status:{job_id}"


def result_key(job_id):
    return f"anyon:gpu:result:{job_id}"


def process_job(job):
    job_id = job["jobId"]
    r.set(status_key(job_id), "running", ex=RESULT_TTL_SEC)
    try:
        circuit = job["circuit"]
        num_qubits = job["numQubits"]
        shots = job.get("shots")

        result = simulate(circuit, num_qubits)
        payload = {
            "probabilities": result["probabilities"].tolist(),
            "phases": result["phases"].tolist(),
            "ms": result["ms"],
            "numStates": result["numStates"],
            "backend": result["backend"],
            "tier": "gpu" if GPU_BACKEND else "gpu-tier-cpu-fallback",
        }
        if shots:
            payload["counts"] = sample(result["probabilities"], shots)

        r.set(result_key(job_id), json.dumps(payload), ex=RESULT_TTL_SEC)
        r.set(status_key(job_id), "done", ex=RESULT_TTL_SEC)
    except Exception as e:
        r.set(result_key(job_id), json.dumps({"error": str(e)}), ex=RESULT_TTL_SEC)
        r.set(status_key(job_id), "error", ex=RESULT_TTL_SEC)
        traceback.print_exc()


def main():
    print(f"[anyon-gpu-worker] backend={'cupy/gpu' if GPU_BACKEND else 'numpy/cpu-fallback'} "
          f"listening on queue '{QUEUE_KEY}' via {REDIS_URL}")
    while True:
        try:
            item = r.brpop(QUEUE_KEY, timeout=5)
        except redis.exceptions.ConnectionError as e:
            print(f"[anyon-gpu-worker] redis connection error, retrying in 2s: {e}")
            time.sleep(2)
            continue
        if item is None:
            continue
        _, raw = item
        try:
            job = json.loads(raw)
        except json.JSONDecodeError:
            print("[anyon-gpu-worker] dropped malformed job payload")
            continue
        t0 = time.time()
        try:
            process_job(job)
            print(f"[anyon-gpu-worker] job {job.get('jobId')} done in {time.time()-t0:.3f}s wall")
        except Exception as e:
            # process_job already writes an error status/result; this guards
            # the loop itself so one bad job can't take the worker down.
            print(f"[anyon-gpu-worker] job {job.get('jobId')} raised: {e}")


if __name__ == "__main__":
    main()
