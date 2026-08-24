require('dotenv').config();
const express = require('express');
const cors = require('cors');
const { makeFakePrisma } = require('./fakePrisma');
const { authRouter } = require('../src/auth');
const { circuitsRouter } = require('../src/circuits');
const { simulateRouter } = require('../src/simulate');

const prisma = makeFakePrisma();
const app = express();
app.use(cors());
app.use(express.json());
app.use('/api/auth', authRouter(prisma));
app.use('/api/circuits', circuitsRouter(prisma));
app.use('/api/simulate', simulateRouter());

const PORT = 4123;
const server = app.listen(PORT, async () => {
  const base = `http://localhost:${PORT}`;
  try {
    // 1. signup
    let r = await fetch(`${base}/api/auth/signup`, {
      method: 'POST', headers: {'Content-Type':'application/json'},
      body: JSON.stringify({ email: 'ada@anyon.dev', password: 'lovelace123', displayName: 'Ada' })
    });
    let j = await r.json();
    console.log('SIGNUP', r.status, JSON.stringify(j).slice(0,120));
    const token = j.token;

    // 2. login
    r = await fetch(`${base}/api/auth/login`, {
      method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({ email:'ada@anyon.dev', password:'lovelace123' })
    });
    console.log('LOGIN', r.status);

    // 3. wrong password rejected
    r = await fetch(`${base}/api/auth/login`, {
      method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({ email:'ada@anyon.dev', password:'wrongpass' })
    });
    console.log('LOGIN (wrong pw) ->', r.status, '(expect 401)');

    // 4. no-token access rejected
    r = await fetch(`${base}/api/circuits`);
    console.log('CIRCUITS no-token ->', r.status, '(expect 401)');

    // 5. save a circuit (Bell pair)
    const bellCircuit = [
      [{type:'H'}, null],
      [{type:'ctrl', pairRow:1, kind:'cnot'}, {type:'target', pairRow:0}],
    ];
    r = await fetch(`${base}/api/circuits`, {
      method:'POST', headers:{'Content-Type':'application/json', Authorization:`Bearer ${token}`},
      body: JSON.stringify({ name:'Bell pair', numQubits:2, data: bellCircuit })
    });
    j = await r.json();
    console.log('SAVE CIRCUIT', r.status, JSON.stringify(j));
    const circuitId = j.id;

    // 6. list circuits
    r = await fetch(`${base}/api/circuits`, { headers:{ Authorization:`Bearer ${token}` }});
    j = await r.json();
    console.log('LIST CIRCUITS', r.status, JSON.stringify(j));

    // 7. load circuit by id
    r = await fetch(`${base}/api/circuits/${circuitId}`, { headers:{ Authorization:`Bearer ${token}` }});
    j = await r.json();
    console.log('LOAD CIRCUIT', r.status, JSON.stringify(j).slice(0,150));

    // 8. simulate that same circuit directly (not-saved path) with shots
    r = await fetch(`${base}/api/simulate`, {
      method:'POST', headers:{'Content-Type':'application/json', Authorization:`Bearer ${token}`},
      body: JSON.stringify({ circuit: bellCircuit, numQubits: 2, shots: 200 })
    });
    j = await r.json();
    console.log('SIMULATE', r.status, 'probs=', j.probabilities.map(p=>+p.toFixed(3)), 'ms=', j.ms.toFixed(3), 'tier=', j.tier);
    console.log('SHOT COUNTS (should cluster on 00 and 11):', j.counts);

    // 9. delete circuit
    r = await fetch(`${base}/api/circuits/${circuitId}`, { method:'DELETE', headers:{ Authorization:`Bearer ${token}` }});
    console.log('DELETE CIRCUIT ->', r.status, '(expect 204)');

    r = await fetch(`${base}/api/circuits/${circuitId}`, { headers:{ Authorization:`Bearer ${token}` }});
    console.log('LOAD AFTER DELETE ->', r.status, '(expect 404)');

    console.log('\\nALL SMOKE TESTS COMPLETED');
  } catch (e) {
    console.error('SMOKE TEST FAILED', e);
    process.exitCode = 1;
  } finally {
    server.close();
  }
});
