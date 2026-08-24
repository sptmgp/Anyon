require('dotenv').config();
const express = require('express');
const cors = require('cors');
const { makeFakePrisma } = require('./fakePrisma');
const { authRouter } = require('../src/auth');
const { simulateRouter } = require('../src/simulate');

const prisma = makeFakePrisma();
const app = express();
app.use(cors());
app.use(express.json());
app.use('/api/auth', authRouter(prisma));
app.use('/api/simulate', simulateRouter());

const PORT = 4321;
const server = app.listen(PORT, async () => {
  const base = `http://localhost:${PORT}`;
  try {
    let r = await fetch(`${base}/api/auth/signup`, {
      method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({ email:'grover@anyon.dev', password:'amplitude99' })
    });
    const { token } = await r.json();
    console.log('SIGNUP', r.status);

    // small circuit -> should run inline (threshold set to 3 below)
    const bell = [[{type:'H'},null],[{type:'ctrl',pairRow:1,kind:'cnot'},{type:'target',pairRow:0}]];
    r = await fetch(`${base}/api/simulate`, {
      method:'POST', headers:{'Content-Type':'application/json', Authorization:`Bearer ${token}`},
      body: JSON.stringify({ circuit: bell, numQubits: 2 })
    });
    let j = await r.json();
    console.log('SMALL CIRCUIT (inline) ->', r.status, 'status:', j.status, 'tier:', j.tier, 'probs:', j.probabilities?.map(p=>+p.toFixed(2)));

    // large circuit (above threshold=3) -> should hand off to GPU worker via queue
    const ghz5 = [
      [{type:'H'}, null, null, null, null],
      [{type:'ctrl',pairRow:1,kind:'cnot'},{type:'target',pairRow:0}, null, null, null],
      [null, {type:'ctrl',pairRow:2,kind:'cnot'}, {type:'target',pairRow:1}, null, null],
      [null, null, {type:'ctrl',pairRow:3,kind:'cnot'}, {type:'target',pairRow:2}, null],
      [null, null, null, {type:'ctrl',pairRow:4,kind:'cnot'}, {type:'target',pairRow:3}],
    ];
    r = await fetch(`${base}/api/simulate`, {
      method:'POST', headers:{'Content-Type':'application/json', Authorization:`Bearer ${token}`},
      body: JSON.stringify({ circuit: ghz5, numQubits: 5, shots: 200 })
    });
    j = await r.json();
    console.log('LARGE CIRCUIT (handoff) ->', r.status, j);
    const jobId = j.jobId;

    // poll until done
    let result;
    for (let i = 0; i < 20; i++) {
      await new Promise(res => setTimeout(res, 300));
      r = await fetch(`${base}/api/simulate/jobs/${jobId}`, { headers:{ Authorization:`Bearer ${token}` }});
      result = await r.json();
      console.log('POLL', i, '->', result.status);
      if (result.status === 'done' || result.status === 'error') break;
    }
    console.log('FINAL RESULT:', JSON.stringify({
      status: result.status, backend: result.backend, tier: result.tier, ms: result.ms,
      probs: result.probabilities?.map(p=>+p.toFixed(3)),
      counts: result.counts,
    }, null, 2));

    console.log('\\n5-QUBIT GHZ EXPECTED: 0.5 probability at index 0 (00000) and index 31 (11111)');
  } catch (e) {
    console.error('GPU SMOKE TEST FAILED', e);
    process.exitCode = 1;
  } finally {
    server.close();
    process.exit();
  }
});
