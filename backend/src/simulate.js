const express = require('express');
const crypto = require('crypto');
const { requireAuth } = require('./middleware/auth');
const { simulate, sample, MAX_QUBITS } = require('./lib/quantumEngine');
const gpuQueue = require('./gpuQueue');

// Circuits at or below this qubit count run inline (sub-second, no queue).
// Above it, they're handed off to the GPU-tier worker via Redis — same
// endpoint, same request shape, the client just gets a jobId to poll instead
// of an immediate result. See docs/ARCHITECTURE.md and docs/GPU_TIER.md.
const GPU_HANDOFF_THRESHOLD = parseInt(process.env.GPU_HANDOFF_THRESHOLD || '20', 10);

function simulateRouter() {
  const router = express.Router();
  router.use(requireAuth);

  router.post('/', async (req, res) => {
    const { circuit, numQubits, shots } = req.body || {};
    if (!circuit || !numQubits) {
      return res.status(400).json({ error: 'circuit and numQubits are required' });
    }
    if (numQubits < 1 || numQubits > MAX_QUBITS) {
      return res.status(400).json({ error: `numQubits must be between 1 and ${MAX_QUBITS}` });
    }

    // ---- small circuit: run inline, respond immediately ----
    if (numQubits <= GPU_HANDOFF_THRESHOLD) {
      try {
        const result = simulate(circuit, numQubits);
        const response = {
          status: 'done',
          probabilities: result.probabilities,
          phases: result.phases,
          ms: result.ms,
          numStates: result.numStates,
          tier: 'dense-cpu',
        };
        if (shots && Number.isInteger(shots) && shots > 0) {
          const counts = {};
          for (let i = 0; i < shots; i++) {
            const outcome = sample(result.probabilities).toString(2).padStart(numQubits, '0');
            counts[outcome] = (counts[outcome] || 0) + 1;
          }
          response.counts = counts;
        }
        return res.json(response);
      } catch (err) {
        return res.status(400).json({ error: err.message });
      }
    }

    // ---- large circuit: hand off to the GPU-tier worker ----
    const jobId = crypto.randomUUID();
    try {
      await gpuQueue.enqueueJob({
        jobId, circuit, numQubits, shots: shots || null,
        submittedAt: new Date().toISOString(), ownerId: req.userId,
      });
      return res.status(202).json({ status: 'queued', jobId, tier: 'gpu-handoff' });
    } catch (err) {
      return res.status(503).json({
        error: 'GPU-tier queue unavailable (is Redis and the worker running?)',
        detail: err.message,
      });
    }
  });

  // Poll a queued job's status/result
  router.get('/jobs/:jobId', async (req, res) => {
    try {
      const status = await gpuQueue.getStatus(req.params.jobId);
      if (!status) return res.status(404).json({ error: 'Unknown or expired job' });
      if (status !== 'done' && status !== 'error') {
        return res.json({ status });
      }
      const result = await gpuQueue.getResult(req.params.jobId);
      res.json({ status, ...result });
    } catch (err) {
      res.status(503).json({ error: 'GPU-tier queue unavailable', detail: err.message });
    }
  });

  return router;
}

module.exports = { simulateRouter };
