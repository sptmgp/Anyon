// Anyon — quantum state-vector simulation engine
// Pure JS complex-number state vector simulator. No external deps so it runs
// anywhere (client bundle or server) with identical results.

const cx = (re, im = 0) => ({ re, im });
const cadd = (a, b) => ({ re: a.re + b.re, im: a.im + b.im });
const cmul = (a, b) => ({ re: a.re * b.re - a.im * b.im, im: a.re * b.im + a.im * b.re });
const cexp = (theta) => cx(Math.cos(theta), Math.sin(theta)); // e^{i*theta}

function matHR(theta) {
  // RX(theta)
  const c = Math.cos(theta / 2), s = Math.sin(theta / 2);
  return [[cx(c), cx(0, -s)], [cx(0, -s), cx(c)]];
}
function matRY(theta) {
  const c = Math.cos(theta / 2), s = Math.sin(theta / 2);
  return [[cx(c), cx(-s)], [cx(s), cx(c)]];
}
function matRZ(theta) {
  return [[cexp(-theta / 2), cx(0)], [cx(0), cexp(theta / 2)]];
}

const FIXED_GATES = {
  H: [[cx(1 / Math.SQRT2), cx(1 / Math.SQRT2)], [cx(1 / Math.SQRT2), cx(-1 / Math.SQRT2)]],
  X: [[cx(0), cx(1)], [cx(1), cx(0)]],
  Y: [[cx(0), cx(0, -1)], [cx(0, 1), cx(0)]],
  Z: [[cx(1), cx(0)], [cx(0), cx(-1)]],
  S: [[cx(1), cx(0)], [cx(0), cx(0, 1)]],
  SDG: [[cx(1), cx(0)], [cx(0), cx(0, -1)]],
  T: [[cx(1), cx(0)], [cx(0), cexp(Math.PI / 4)]],
  TDG: [[cx(1), cx(0)], [cx(0), cexp(-Math.PI / 4)]],
};

function gateMatrix(gate) {
  if (FIXED_GATES[gate.type]) return FIXED_GATES[gate.type];
  if (gate.type === 'RX') return matHR(gate.theta ?? Math.PI / 2);
  if (gate.type === 'RY') return matRY(gate.theta ?? Math.PI / 2);
  if (gate.type === 'RZ') return matRZ(gate.theta ?? Math.PI / 2);
  throw new Error(`Unknown gate type: ${gate.type}`);
}

// All three gate-application functions mutate `state` in place and return
// it, rather than allocating a fresh full-size array per gate. Every index
// is touched by exactly one of the two branches in the single-qubit case
// (and CNOT/CZ only ever touch the subset actually affected), so a
// throwaway full copy was pure overhead — at 24+ qubits that's the
// difference between one state vector in memory and two. See
// gpu-worker/engine.py for the same fix applied on the Python/GPU side,
// where it matters even more (VRAM is the scarce resource there).
function applySingleQubitGate(state, matrix, qubit) {
  const size = state.length;
  const stride = 1 << qubit;
  for (let i = 0; i < size; i++) {
    if ((i & stride) === 0) {
      const j = i | stride;
      const a = state[i], b = state[j];
      state[i] = cadd(cmul(matrix[0][0], a), cmul(matrix[0][1], b));
      state[j] = cadd(cmul(matrix[1][0], a), cmul(matrix[1][1], b));
    }
  }
  return state;
}

function applyCNOT(state, ctrlQubit, targetQubit) {
  const size = state.length;
  const cMask = 1 << ctrlQubit;
  const tMask = 1 << targetQubit;
  for (let i = 0; i < size; i++) {
    if ((i & cMask) !== 0) {
      const j = i ^ tMask;
      if (i < j) { const tmp = state[i]; state[i] = state[j]; state[j] = tmp; }
    }
  }
  return state;
}

function applyCZ(state, qubitA, qubitB) {
  const size = state.length;
  const maskA = 1 << qubitA, maskB = 1 << qubitB;
  for (let i = 0; i < size; i++) {
    if ((i & maskA) !== 0 && (i & maskB) !== 0) {
      state[i] = cx(-state[i].re, -state[i].im);
    }
  }
  return state;
}

const MAX_QUBITS = 24; // server-side ceiling for the dense state-vector tier (~256MB @ 24 qubits)

/**
 * circuit format: array of columns; each column is array (len = numQubits) of cell or null.
 * cell shapes:
 *   { type: 'H'|'X'|'Y'|'Z'|'S'|'SDG'|'T'|'TDG'|'RX'|'RY'|'RZ', theta? }
 *   { type: 'ctrl', pairRow, kind: 'cnot'|'cz' }
 *   { type: 'target', pairRow }
 */
function simulate(circuit, numQubits) {
  if (numQubits < 1 || numQubits > MAX_QUBITS) {
    throw new Error(`numQubits must be between 1 and ${MAX_QUBITS}`);
  }
  const t0 = process.hrtime.bigint();
  const size = 1 << numQubits;
  let state = Array.from({ length: size }, (_, i) => (i === 0 ? cx(1) : cx(0)));

  for (const column of circuit) {
    const handled = new Set();
    for (let row = 0; row < numQubits; row++) {
      const cell = column[row];
      if (!cell || handled.has(row)) continue;
      if (cell.type === 'ctrl') {
        if (cell.kind === 'cz') state = applyCZ(state, row, cell.pairRow);
        else state = applyCNOT(state, row, cell.pairRow);
        handled.add(row); handled.add(cell.pairRow);
      } else if (cell.type === 'target') {
        if (!handled.has(row)) {
          state = applyCNOT(state, cell.pairRow, row);
          handled.add(row); handled.add(cell.pairRow);
        }
      } else {
        state = applySingleQubitGate(state, gateMatrix(cell), row);
        handled.add(row);
      }
    }
  }
  const t1 = process.hrtime.bigint();
  const ms = Number(t1 - t0) / 1e6;

  const probabilities = state.map((c) => c.re * c.re + c.im * c.im);
  const phases = state.map((c) => Math.atan2(c.im, c.re));
  return { amplitudes: state, probabilities, phases, ms, numStates: size };
}

function sample(probabilities) {
  const r = Math.random();
  let acc = 0;
  for (let i = 0; i < probabilities.length; i++) {
    acc += probabilities[i];
    if (r <= acc) return i;
  }
  return probabilities.length - 1;
}

module.exports = { simulate, sample, MAX_QUBITS, FIXED_GATES };
