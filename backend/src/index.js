require('dotenv').config();
const express = require('express');
const cors = require('cors');
const path = require('path');
const { PrismaClient } = require('@prisma/client');

const { authRouter } = require('./auth');
const { circuitsRouter } = require('./circuits');
const { simulateRouter } = require('./simulate');

const prisma = new PrismaClient();
const app = express();

app.use(cors({ origin: process.env.CORS_ORIGIN || '*' }));
app.use(express.json({ limit: '2mb' }));

app.get('/api/health', (req, res) => res.json({ status: 'ok', service: 'anyon-backend' }));
app.use('/api/auth', authRouter(prisma));
app.use('/api/circuits', circuitsRouter(prisma));
app.use('/api/simulate', simulateRouter());

// Serve the built frontend if present (optional, for single-server deploys)
const frontendDist = path.join(__dirname, '..', '..', 'frontend', 'dist');
app.use(express.static(frontendDist));

app.use((err, req, res, next) => {
  console.error(err);
  res.status(500).json({ error: 'Internal server error' });
});

const PORT = process.env.PORT || 4000;
app.listen(PORT, () => {
  console.log(`Anyon backend listening on http://localhost:${PORT}`);
});

module.exports = { app };
