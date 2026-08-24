const express = require('express');
const { requireAuth } = require('./middleware/auth');
const { MAX_QUBITS } = require('./lib/quantumEngine');

function circuitsRouter(prisma) {
  const router = express.Router();
  router.use(requireAuth);

  // List current user's saved circuits (summary only, not full gate data)
  router.get('/', async (req, res) => {
    const circuits = await prisma.circuit.findMany({
      where: { ownerId: req.userId },
      orderBy: { updatedAt: 'desc' },
      select: { id: true, name: true, numQubits: true, createdAt: true, updatedAt: true },
    });
    res.json({ circuits });
  });

  // Save a new circuit
  router.post('/', async (req, res) => {
    const { name, numQubits, data } = req.body || {};
    if (!name || !numQubits || !data) {
      return res.status(400).json({ error: 'name, numQubits, and data are required' });
    }
    if (numQubits < 1 || numQubits > MAX_QUBITS) {
      return res.status(400).json({ error: `numQubits must be between 1 and ${MAX_QUBITS}` });
    }
    const circuit = await prisma.circuit.create({
      data: { name, numQubits, data: JSON.stringify(data), ownerId: req.userId },
    });
    res.status(201).json({ id: circuit.id, name: circuit.name, numQubits: circuit.numQubits });
  });

  // Load one circuit (full gate data)
  router.get('/:id', async (req, res) => {
    const circuit = await prisma.circuit.findFirst({
      where: { id: req.params.id, ownerId: req.userId },
    });
    if (!circuit) return res.status(404).json({ error: 'Circuit not found' });
    res.json({
      id: circuit.id,
      name: circuit.name,
      numQubits: circuit.numQubits,
      data: JSON.parse(circuit.data),
      updatedAt: circuit.updatedAt,
    });
  });

  // Update an existing circuit
  router.put('/:id', async (req, res) => {
    const existing = await prisma.circuit.findFirst({ where: { id: req.params.id, ownerId: req.userId } });
    if (!existing) return res.status(404).json({ error: 'Circuit not found' });
    const { name, numQubits, data } = req.body || {};
    const updated = await prisma.circuit.update({
      where: { id: existing.id },
      data: {
        name: name ?? existing.name,
        numQubits: numQubits ?? existing.numQubits,
        data: data ? JSON.stringify(data) : existing.data,
      },
    });
    res.json({ id: updated.id, name: updated.name, numQubits: updated.numQubits });
  });

  // Delete a circuit
  router.delete('/:id', async (req, res) => {
    const existing = await prisma.circuit.findFirst({ where: { id: req.params.id, ownerId: req.userId } });
    if (!existing) return res.status(404).json({ error: 'Circuit not found' });
    await prisma.circuit.delete({ where: { id: existing.id } });
    res.status(204).send();
  });

  return router;
}

module.exports = { circuitsRouter };
