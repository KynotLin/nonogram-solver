// Nonogram solver entry: line propagation (exact DP per line) + depth-first search
// with per-node probing. Deterministic: no clock, no randomness; every decision is
// driven by a work counter, so two runs on the same input write identical bytes.
// Only Node built-ins; runs as `node /bot/main.ts` with MAKEFUN_INPUT_DIR /
// MAKEFUN_OUTPUT_DIR (defaults /input, /output).
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

type Puzzle = { width: number; height: number; rows: number[][]; cols: number[][] };

// ---- exact line solver -----------------------------------------------------
// For one line (cells) against its clue, writes into `out` the cells every
// placement agrees on, or returns false when no placement fits.
// DP: fwd[j][i] = blocks 0..j-1 fit in cells [0..i); bwd[j][i] = blocks j..k-1
// fit in cells [i..L). A cell can be empty iff some split point works; it can be
// filled iff some block placement covers it. Scratch buffers are reused.
type Scratch = {
  fwd: Uint8Array;
  bwd: Uint8Array;
  pe: Int32Array;
  pf: Int32Array;
  canE: Uint8Array;
  mark: Int32Array;
};

function makeScratch(): Scratch {
  return {
    fwd: new Uint8Array(0),
    bwd: new Uint8Array(0),
    pe: new Int32Array(0),
    pf: new Int32Array(0),
    canE: new Uint8Array(0),
    mark: new Int32Array(0),
  };
}

function solveLine(line: Int8Array, clue: number[], out: Int8Array, s: Scratch): boolean {
  const L = line.length;
  const k = clue.length;
  const W1 = L + 1;
  const W2 = L + 2;
  if (s.fwd.length < (k + 1) * W1) s.fwd = new Uint8Array((k + 1) * W1);
  if (s.bwd.length < (k + 1) * W2) s.bwd = new Uint8Array((k + 1) * W2);
  if (s.pe.length < L + 1) {
    s.pe = new Int32Array(L + 1);
    s.pf = new Int32Array(L + 1);
  }
  if (s.canE.length < L) {
    s.canE = new Uint8Array(L);
    s.mark = new Int32Array(L + 1);
  }
  const fwd = s.fwd;
  const bwd = s.bwd;
  const pe = s.pe;
  const pf = s.pf;
  // Zero the regions this call uses: fwd[j][0] (j>=1) and bwd[j][L] (j<k) are
  // never written by the recurrences below, so stale bytes from a reused
  // scratch buffer would corrupt the DP.
  fwd.fill(0, 0, (k + 1) * W1);
  bwd.fill(0, 0, (k + 1) * W2);
  pe[0] = 0;
  pf[0] = 0;
  for (let i = 0; i < L; i++) {
    pe[i + 1] = pe[i] + (line[i] === EMPTY ? 1 : 0);
    pf[i + 1] = pf[i] + (line[i] === FILLED ? 1 : 0);
  }
  for (let i = 0; i <= L; i++) fwd[i] = pf[i] === 0 ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    const base = j * W1;
    const prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let ok = fwd[base + i - 1] === 1 && line[i - 1] !== FILLED;
      if (!ok) {
        const st = i - len;
        if (st >= 0 && pe[i] - pe[st] === 0) {
          ok = j === 1 ? fwd[st] === 1 : st >= 1 && line[st - 1] !== FILLED && fwd[prev + st - 1] === 1;
        }
      }
      fwd[base + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return false;
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = pf[L] - pf[i] === 0 ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j]!;
    const base = j * W2;
    const next = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[base + i + 1] === 1;
      if (!ok) {
        const e = i + len;
        if (e <= L && pe[e] - pe[i] === 0) {
          ok = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
        }
      }
      bwd[base + i] = ok ? 1 : 0;
    }
  }
  const canE = s.canE;
  for (let c = 0; c < L; c++) {
    let e = 0;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
        e = 1;
        break;
      }
    }
    canE[c] = e;
  }
  const mark = s.mark;
  for (let i = 0; i <= L; i++) mark[i] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j]!;
    const prev = j * W1;
    const next = (j + 1) * W2;
    for (let st = 0; st + len <= L; st++) {
      if (pe[st + len] - pe[st] !== 0) continue;
      const left = j === 0 ? fwd[st] === 1 : st >= 1 && line[st - 1] !== FILLED && fwd[prev + st - 1] === 1;
      if (!left) continue;
      const e = st + len;
      const right =
        j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
      if (!right) continue;
      mark[st]++;
      mark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += mark[c]!;
    const f = run > 0;
    const e = canE[c] === 1;
    // Already-decided cells stay decided (a FILLED cell must be coverable by
    // a block and an EMPTY cell by an empty split, else contradiction).
    if (line[c] === FILLED) {
      if (!f) return false;
      out[c] = FILLED;
    } else if (line[c] === EMPTY) {
      if (!e) return false;
      out[c] = EMPTY;
    } else {
      if (!f && !e) return false;
      out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
    }
  }
  return true;
}

// ---- puzzle solver ---------------------------------------------------------

// propagate status
const SOLVED = 0;
const STUCK = 1;
const CONTRA = 2;

function lineRuns(line: Int8Array, clue: number[]): boolean {
  let bi = 0;
  let run = 0;
  const L = line.length;
  for (let i = 0; i <= L; i++) {
    const filled = i < L && line[i] === FILLED;
    if (filled) run++;
    else if (run > 0) {
      if (bi >= clue.length || clue[bi] !== run) return false;
      bi++;
      run = 0;
    }
  }
  return bi === clue.length;
}

export class Solver {
  p: Puzzle;
  W: number;
  H: number;
  scratch: Scratch = makeScratch();
  work = 0; // line solves spent
  limit: number;
  over = false;
  rowBuf: Int8Array;
  rowOut: Int8Array;
  colBuf: Int8Array;
  colOut: Int8Array;
  rowDirty: Uint8Array;
  colDirty: Uint8Array;

  constructor(p: Puzzle, limit: number) {
    this.p = p;
    this.W = p.width;
    this.H = p.height;
    this.limit = limit;
    this.rowBuf = new Int8Array(p.width);
    this.rowOut = new Int8Array(p.width);
    this.colBuf = new Int8Array(p.height);
    this.colOut = new Int8Array(p.height);
    this.rowDirty = new Uint8Array(p.height);
    this.colDirty = new Uint8Array(p.width);
  }

  // Propagate `grid` to a fixed point. dirtyR/dirtyC restrict the first pass;
  // null means all lines dirty. Returns SOLVED / STUCK / CONTRA.
  propagate(grid: Int8Array, dirtyR: Uint8Array | null, dirtyC: Uint8Array | null): number {
    const { W, H, p } = this;
    const rd = this.rowDirty;
    const cd = this.colDirty;
    rd.fill(0);
    cd.fill(0);
    if (dirtyR) rd.set(dirtyR);
    else rd.fill(1);
    if (dirtyC) cd.set(dirtyC);
    else cd.fill(1);
    for (let changed = true; changed; ) {
      changed = false;
      for (let y = 0; y < H; y++) {
        if (!rd[y]) continue;
        rd[y] = 0;
        let unknown = 0;
        for (let x = 0; x < W; x++) {
          const v = grid[y * W + x]!;
          this.rowBuf[x] = v;
          if (v === UNKNOWN) unknown++;
        }
        if (unknown === 0) {
          if (!lineRuns(this.rowBuf, p.rows[y]!)) return CONTRA;
          continue;
        }
        if (++this.work > this.limit) {
          this.over = true;
          return STUCK;
        }
        if (!solveLine(this.rowBuf, p.rows[y]!, this.rowOut, this.scratch)) return CONTRA;
        for (let x = 0; x < W; x++) {
          if (this.rowOut[x] !== this.rowBuf[x]) {
            grid[y * W + x] = this.rowOut[x]!;
            cd[x] = 1;
            changed = true;
          }
        }
      }
      for (let x = 0; x < W; x++) {
        if (!cd[x]) continue;
        cd[x] = 0;
        let unknown = 0;
        for (let y = 0; y < H; y++) {
          const v = grid[y * W + x]!;
          this.colBuf[y] = v;
          if (v === UNKNOWN) unknown++;
        }
        if (unknown === 0) {
          if (!lineRuns(this.colBuf, p.cols[x]!)) return CONTRA;
          continue;
        }
        if (++this.work > this.limit) {
          this.over = true;
          return STUCK;
        }
        if (!solveLine(this.colBuf, p.cols[x]!, this.colOut, this.scratch)) return CONTRA;
        for (let y = 0; y < H; y++) {
          if (this.colOut[y] !== this.colBuf[y]) {
            grid[y * W + x] = this.colOut[y]!;
            rd[y] = 1;
            changed = true;
          }
        }
      }
    }
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return STUCK;
    return this.verify(grid) ? SOLVED : CONTRA;
  }

  verify(grid: Int8Array): boolean {
    const { W, H, p } = this;
    for (let y = 0; y < H; y++) {
      if (!lineRuns(grid.subarray(y * W, (y + 1) * W), p.rows[y]!)) return false;
    }
    const col = new Int8Array(H);
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) col[y] = grid[y * W + x]!;
      if (!lineRuns(col, p.cols[x]!)) return false;
    }
    return true;
  }

  // Branch cell: unknown cell whose row + column have the fewest unknowns.
  chooseCell(grid: Int8Array): number {
    const { W, H } = this;
    const ru = new Int32Array(H);
    const cu = new Int32Array(W);
    for (let y = 0; y < H; y++) {
      let n = 0;
      for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) n++;
      ru[y] = n;
    }
    for (let x = 0; x < W; x++) {
      let n = 0;
      for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) n++;
      cu[x] = n;
    }
    let best = -1;
    let bestScore = Infinity;
    for (let y = 0; y < H; y++) {
      if (ru[y] === 0) continue;
      for (let x = 0; x < W; x++) {
        if (grid[y * W + x] !== UNKNOWN) continue;
        const s = ru[y]! + cu[x]!;
        if (s < bestScore) {
          bestScore = s;
          best = y * W + x;
        }
      }
    }
    return best;
  }

  // Trial: copy of `grid` with `cell` set to `value`, propagated from that
  // cell's row/column only. `buf` is a reusable scratch grid.
  trial(grid: Int8Array, cell: number, value: number, buf: Int8Array): number {
    const { W, H } = this;
    buf.set(grid);
    buf[cell] = value;
    const dr = new Uint8Array(H);
    const dc = new Uint8Array(W);
    dr[(cell / W) | 0] = 1;
    dc[cell % W] = 1;
    return this.propagate(buf, dr, dc);
  }

  // Full probing on a propagated-but-stuck `grid` (changed in place): every
  // unknown cell tried filled and empty; a value that contradicts is ruled
  // out, the cells both trials agree on are set, until a full pass moves
  // nothing. Returns SOLVED / STUCK / CONTRA (or STUCK with over=true).
  probe(grid: Int8Array): number {
    const { W, H } = this;
    const n = grid.length;
    const tA = new Int8Array(n);
    const tB = new Int8Array(n);
    for (let moved = true; moved; ) {
      moved = false;
      for (let cell = 0; cell < n; cell++) {
        if (this.over) return STUCK;
        if (grid[cell] !== UNKNOWN) continue;
        const a = this.trial(grid, cell, FILLED, tA);
        if (this.over) return STUCK;
        if (a === SOLVED) {
          grid.set(tA);
          return SOLVED;
        }
        const b = this.trial(grid, cell, EMPTY, tB);
        if (this.over) return STUCK;
        if (b === SOLVED && a === CONTRA) {
          grid.set(tB);
          return SOLVED;
        }
        if (a === CONTRA && b === CONTRA) return CONTRA;
        let changed = false;
        if (a === CONTRA) {
          grid.set(tB);
          changed = true;
        } else if (b === CONTRA) {
          grid.set(tA);
          changed = true;
        } else {
          const cr = new Uint8Array(H);
          const cc = new Uint8Array(W);
          for (let i = 0; i < n; i++) {
            if (grid[i] === UNKNOWN && tA[i] !== UNKNOWN && tA[i] === tB[i]) {
              grid[i] = tA[i]!;
              cr[(i / W) | 0] = 1;
              cc[i % W] = 1;
              changed = true;
            }
          }
          if (changed) {
            const s = this.propagate(grid, cr, cc);
            if (this.over) return STUCK;
            if (s !== STUCK) return s;
          }
        }
        if (changed) moved = true;
      }
    }
    return STUCK;
  }

  // Settle a grid: line propagation, then full probing if stuck.
  settle(grid: Int8Array): number {
    const st = this.propagate(grid, null, null);
    if (st !== STUCK || this.over) return st;
    return this.probe(grid);
  }

  // One branch child, settled: { code: 0 solved, 1 stuck, 2 contradiction,
  // 3 aborted }, with the settled grid when code is 0 or 1.
  tryChild(parent: Int8Array, cell: number, value: number): { code: number; grid: Int8Array | null } {
    const g = parent.slice();
    g[cell] = value;
    const st = this.settle(g);
    if (st === SOLVED) return { code: 0, grid: g };
    if (st === CONTRA) return { code: 2, grid: null };
    if (this.over) return { code: 3, grid: null };
    return { code: 1, grid: g };
  }

  // Depth-first search (iterative). Returns a solved grid, or null.
  search(): Int8Array | null {
    return this.searchFrom(new Int8Array(this.W * this.H));
  }

  // Depth-first search starting from a partially decided grid (cells already
  // FILLED/EMPTY are kept; UNKNOWN cells are branched on). Returns a solved
  // grid extending the start, or null when none exists / budget exhausted.
  searchFrom(start: Int8Array): Int8Array | null {
    const { W, H } = this;
    const root = start.slice();
    const st = this.settle(root);
    if (this.over) return null;
    if (st === SOLVED) return root;
    if (st === CONTRA) return null;
    type Frame = { grid: Int8Array; c1: Int8Array | null; c2: Int8Array | null; stage: number };
    const stack: Frame[] = [{ grid: root, c1: null, c2: null, stage: 0 }];
    while (stack.length > 0) {
      const f = stack[stack.length - 1]!;
      if (f.stage === 0) {
        f.stage = 1;
        const cell = this.chooseCell(f.grid);
        if (cell < 0) {
          stack.pop();
          continue;
        }
        const r1 = this.tryChild(f.grid, cell, FILLED);
        if (r1.code === 0) return r1.grid;
        if (r1.code === 3) return null;
        const r2 = this.tryChild(f.grid, cell, EMPTY);
        if (r2.code === 0) return r2.grid;
        if (r2.code === 3) return null;
        f.c1 = r1.grid;
        f.c2 = r2.grid;
        if (f.c1) stack.push({ grid: f.c1, c1: null, c2: null, stage: 0 });
        else f.stage = 2;
      } else if (f.stage === 1) {
        f.stage = 2;
        if (f.c2) stack.push({ grid: f.c2, c1: null, c2: null, stage: 0 });
      } else {
        stack.pop();
      }
    }
    return null;
  }
}

export function solvePuzzle(p: Puzzle, limit: number): { grid: Int8Array | null; work: number } {
  const s = new Solver(p, limit);
  const grid = s.search();
  return { grid, work: s.work };
}

// Line solving alone (no search) on an empty grid: SOLVED / STUCK / CONTRA.
// Used by the test generator to keep only puzzles line solving cannot finish.
export function lineOnlyStatus(p: Puzzle): number {
  const s = new Solver(p, 1000000000);
  const g = new Int8Array(p.width * p.height);
  return s.propagate(g, null, null);
}

// ---- stochastic fallback (annealing + iterated local search) --------------
// Used only when the exact solver fails (the 60-70 puzzles, where line
// propagation decides almost nothing). Deterministic: a seeded RNG and
// fixed iteration counts, no clock, no Date, so two runs write identical
// bytes. Objective: total min-flip distance of all rows + columns to their
// clues (0 = solved). Single-cell flips, geometric cooling, and kicks from
// the best grid between cycles (iterated local search).

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// Min flips to turn `line` (length L) into a pattern matching `clue`.
// DP over blocks: prev/curr are reused scratch rows, pref is a prefix sum
// of filled cells (also scratch). Same recurrence as the exact line solver
// uses for distances; here we need the distance only, not the pattern.
function minFlipCost(
  line: Uint8Array,
  L: number,
  clue: number[],
  pref: Int32Array,
  dpA: Int32Array,
  dpB: Int32Array
): number {
  let prev = dpA;
  let curr = dpB;
  const k = clue.length;
  pref[0] = 0;
  for (let i = 0; i < L; i++) pref[i + 1] = pref[i]! + line[i]!;
  for (let i = 0; i <= L; i++) prev[i] = pref[i]!;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    curr[0] = 1e9;
    for (let i = 1; i <= L; i++) {
      let best = curr[i - 1]! + line[i - 1]!;
      const s = i - len;
      if (s >= 0) {
        const fill = len - (pref[i]! - pref[s]!);
        let pre: number;
        if (j === 1) pre = pref[s]!;
        else if (s >= 1) pre = prev[s - 1]! + line[s - 1]!;
        else pre = 1e9;
        const cand = pre + fill;
        if (cand < best) best = cand;
      }
      curr[i] = best;
    }
    const tmp = prev;
    prev = curr;
    curr = tmp;
  }
  return prev[L]!;
}

type AnnealResult = { grid: Uint8Array; cost: number };

// Anneal `p` from a random grid. `itersPerCycle` annealing iterations per
// ILS cycle, `cycles` cycles. Returns the best grid seen and its cost.
function annealPuzzle(p: Puzzle, seed: number, itersPerCycle: number, cycles: number): AnnealResult {
  const W = p.width;
  const H = p.height;
  const n = W * H;
  const maxL = Math.max(W, H);
  const rand = mulberry32(seed);
  const grid = new Uint8Array(n);
  for (let i = 0; i < n; i++) grid[i] = rand() < 0.5 ? 1 : 0;
  const pref = new Int32Array(maxL + 1);
  const dpA = new Int32Array(maxL + 1);
  const dpB = new Int32Array(maxL + 1);
  const rowBuf = new Uint8Array(maxL);
  const colBuf = new Uint8Array(maxL);
  const rowCost = (y: number): number => {
    for (let x = 0; x < W; x++) rowBuf[x] = grid[y * W + x]!;
    return minFlipCost(rowBuf, W, p.rows[y]!, pref, dpA, dpB);
  };
  const colCost = (x: number): number => {
    for (let y = 0; y < H; y++) colBuf[y] = grid[y * W + x]!;
    return minFlipCost(colBuf, H, p.cols[x]!, pref, dpA, dpB);
  };
  const totalCost = (): number => {
    let t = 0;
    for (let y = 0; y < H; y++) t += rowCost(y);
    for (let x = 0; x < W; x++) t += colCost(x);
    return t;
  };
  let best = totalCost();
  let bestGrid = grid.slice();
  const rc = new Int32Array(H);
  const cc = new Int32Array(W);
  for (let cycle = 0; cycle < cycles; cycle++) {
    // (re)build per-line costs for the current grid
    let total = 0;
    for (let y = 0; y < H; y++) {
      rc[y] = rowCost(y);
      total += rc[y]!;
    }
    for (let x = 0; x < W; x++) {
      cc[x] = colCost(x);
      total += cc[x]!;
    }
    if (total < best) {
      best = total;
      bestGrid = grid.slice();
    }
    if (total === 0) break;
    const T0 = cycle === 0 ? 2.0 : 0.6;
    const T1 = 0.02;
    let sinceBest = 0;
    let localBest = total;
    for (let it = 0; it < itersPerCycle; it++) {
      if (total === 0) break;
      const T = T0 * Math.pow(T1 / T0, it / itersPerCycle);
      const y = (rand() * H) | 0;
      const x = (rand() * W) | 0;
      grid[y * W + x]! ^= 1;
      const nrc = rowCost(y);
      const ncc = colCost(x);
      const d = nrc - rc[y]! + ncc - cc[x]!;
      if (d <= 0 || rand() < Math.exp(-d / T)) {
        rc[y] = nrc;
        cc[x] = ncc;
        total += d;
        if (total < localBest) {
          localBest = total;
          sinceBest = 0;
        } else sinceBest++;
      } else {
        grid[y * W + x]! ^= 1;
        sinceBest++;
      }
      if (sinceBest > 150000) break;
    }
    if (total < best) {
      best = total;
      bestGrid = grid.slice();
    }
    if (total === 0 || cycle === cycles - 1) break;
    // Kick: restart from the best grid with ~1.5% of cells flipped.
    grid.set(bestGrid);
    const kicks = Math.max(1, Math.floor(n * 0.015));
    for (let k = 0; k < kicks; k++) {
      const i = (rand() * n) | 0;
      grid[i]! ^= 1;
    }
  }
  return { grid: bestGrid, cost: best };
}

// ---- belief propagation + decimation + DFS finish --------------------------
// Loopy belief propagation over the row/column factors, cavity-corrected
// and damped. Each line's messages come from a weighted counting DP (the
// number of valid placements, weighted by the perpendicular messages).
// After BP settles, cells with extreme beliefs are fixed, propagation
// runs, and the loop repeats; the small remainder is finished by exact
// DFS. Deterministic: fixed sweeps/thresholds, work-bounded search.

function weightedMarginals(
  line: Int8Array,
  clue: number[],
  alpha: Float64Array,
  beta: Float64Array
): Float64Array | null {
  const L = line.length;
  const k = clue.length;
  const W1 = L + 1;
  const W2 = L + 2;
  const F = new Float64Array((k + 1) * W1);
  const B = new Float64Array((k + 1) * W2);
  F[0] = 1;
  for (let i = 1; i <= L; i++) F[i] = line[i - 1] === FILLED ? 0 : F[i - 1]! * beta[i - 1]!;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    const base = j * W1;
    const prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let tot = 0;
      if (line[i - 1] !== FILLED) tot += F[base + i - 1]! * beta[i - 1]!;
      const s = i - len;
      if (s >= 0) {
        let ok = true;
        let prod = 1;
        for (let t = s; t < i; t++) {
          if (line[t] === EMPTY) {
            ok = false;
            break;
          }
          prod *= alpha[t]!;
        }
        if (ok) {
          if (s === 0) tot += j === 1 ? prod : 0;
          else if (line[s - 1] !== FILLED) tot += F[prev + s - 1]! * beta[s - 1]! * prod;
        }
      }
      F[base + i] = tot;
    }
  }
  const total = F[k * W1 + L]!;
  if (total === 0 || !isFinite(total)) return null;
  B[k * W2 + L] = 1;
  for (let i = L - 1; i >= 0; i--) B[k * W2 + i] = line[i] === FILLED ? 0 : B[k * W2 + i + 1]! * beta[i]!;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j]!;
    const base = j * W2;
    const next = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let tot = 0;
      if (line[i] !== FILLED) tot += B[base + i + 1]! * beta[i]!;
      const e = i + len;
      if (e <= L) {
        let ok = true;
        let prod = 1;
        for (let t = i; t < e; t++) {
          if (line[t] === EMPTY) {
            ok = false;
            break;
          }
          prod *= alpha[t]!;
        }
        if (ok) {
          if (e === L) tot += j === k - 1 ? prod : 0;
          else if (line[e] !== FILLED) tot += B[next + e + 1]! * beta[e]! * prod;
        }
      }
      B[base + i] = tot;
    }
  }
  const diff = new Float64Array(L + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j]!;
    for (let s = 0; s + len <= L; s++) {
      let ok = true;
      let prod = 1;
      for (let t = s; t < s + len; t++) {
        if (line[t] === EMPTY) {
          ok = false;
          break;
        }
        prod *= alpha[t]!;
      }
      if (!ok) continue;
      let pre: number;
      if (s === 0) pre = j === 0 ? 1 : 0;
      else if (line[s - 1] !== FILLED) pre = F[j * W1 + s - 1]! * beta[s - 1]!;
      else pre = 0;
      if (pre === 0) continue;
      const e = s + len;
      let suf: number;
      if (e === L) suf = j === k - 1 ? 1 : 0;
      else if (line[e] !== FILLED) suf = B[(j + 1) * W2 + e + 1]! * beta[e]!;
      else suf = 0;
      if (suf === 0) continue;
      const w = pre * prod * suf;
      diff[s] = diff[s]! + w;
      diff[e] = diff[e]! - w;
    }
  }
  const marg = new Float64Array(L);
  let run = 0;
  for (let i = 0; i < L; i++) {
    run += diff[i]!;
    marg[i] = run / total;
  }
  return marg;
}

// BP decimation + exact DFS finish. Returns a solved grid, or null.
// Messages persist (warm-started) across decimation rounds.
function solveWithBP(p: Puzzle): Int8Array | null {
  const W = p.width;
  const H = p.height;
  const n = W * H;
  const solver = new Solver(p, 100000000);
  const grid = new Int8Array(n);
  const R = new Float64Array(n);
  const C = new Float64Array(n);
  const rowBuf = new Int8Array(W);
  const colBuf = new Int8Array(H);
  const alpha = new Float64Array(Math.max(W, H));
  const beta = new Float64Array(Math.max(W, H));
  const clamp = (v: number): number => Math.min(1 - 1e-9, Math.max(1e-9, v));
  const SWEEPS = 60;
  const LAMBDA = 0.5;
  const THRESH = 0.99;
  for (let y = 0; y < H; y++) {
    const d = p.rows[y]!.reduce((a, b) => a + b, 0) / W;
    for (let x = 0; x < W; x++) R[y * W + x] = d;
  }
  for (let x = 0; x < W; x++) {
    const d = p.cols[x]!.reduce((a, b) => a + b, 0) / H;
    for (let y = 0; y < H; y++) C[y * W + x] = d;
  }
  const belief = (i: number): number => {
    const r = R[i]!;
    const c = C[i]!;
    const num = r * c;
    const den = num + (1 - r) * (1 - c);
    return den === 0 ? 0.5 : num / den;
  };
  // One BP run (sweeps over all rows then columns), cavity-corrected and
  // damped. Returns false when a line has no valid placement.
  const runBP = (): boolean => {
    for (let s = 0; s < SWEEPS; s++) {
      let maxDelta = 0;
      for (let y = 0; y < H; y++) {
        for (let x = 0; x < W; x++) {
          rowBuf[x] = grid[y * W + x]!;
          const c = clamp(C[y * W + x]!);
          alpha[x] = c;
          beta[x] = 1 - c;
        }
        const m = weightedMarginals(rowBuf, p.rows[y]!, alpha, beta);
        if (!m) return false;
        for (let x = 0; x < W; x++) {
          const i = y * W + x;
          const a = clamp(C[i]!);
          const mf = m[x]! / a;
          const me = (1 - m[x]!) / (1 - a);
          const denom = mf + me;
          const rNew = denom > 0 && isFinite(denom) ? mf / denom : R[i]!;
          const nv = (1 - LAMBDA) * R[i]! + LAMBDA * clamp(rNew);
          const d = Math.abs(nv - R[i]!);
          if (d > maxDelta) maxDelta = d;
          R[i] = nv;
        }
      }
      for (let x = 0; x < W; x++) {
        for (let y = 0; y < H; y++) {
          colBuf[y] = grid[y * W + x]!;
          const r = clamp(R[y * W + x]!);
          alpha[y] = r;
          beta[y] = 1 - r;
        }
        const m = weightedMarginals(colBuf, p.cols[x]!, alpha, beta);
        if (!m) return false;
        for (let y = 0; y < H; y++) {
          const i = y * W + x;
          const a = clamp(R[i]!);
          const mf = m[y]! / a;
          const me = (1 - m[y]!) / (1 - a);
          const denom = mf + me;
          const cNew = denom > 0 && isFinite(denom) ? mf / denom : C[i]!;
          const nv = (1 - LAMBDA) * C[i]! + LAMBDA * clamp(cNew);
          const d = Math.abs(nv - C[i]!);
          if (d > maxDelta) maxDelta = d;
          C[i] = nv;
        }
      }
      if (maxDelta < 1e-3) break;
    }
    return true;
  };
  for (let round = 0; round < 200; round++) {
    const st = solver.propagate(grid, null, null);
    if (st === SOLVED) return grid;
    if (st === CONTRA) return null;
    if (!runBP()) return null;
    const toFix: [number, number][] = [];
    for (let i = 0; i < n; i++) {
      if (grid[i] !== UNKNOWN) continue;
      const b = belief(i);
      if (b >= THRESH) toFix.push([i, FILLED]);
      else if (b <= 1 - THRESH) toFix.push([i, EMPTY]);
    }
    if (toFix.length === 0) break;
    for (const [i, v] of toFix) grid[i] = v;
  }
  const fin = new Solver(p, 5000000);
  return fin.searchFrom(grid);
}

// ---- entry I/O -------------------------------------------------------------

function readPuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0]!.trim().split(/\s+/).map(Number);
  const clue = (l: string): number[] => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = lines.slice(1, 1 + height!).map(clue);
  const cols = lines.slice(1 + height!, 1 + height! + width!).map(clue);
  return { width: width!, height: height!, rows, cols };
}

function gridText(p: Puzzle, grid: Int8Array): string {
  const out: string[] = [];
  for (let y = 0; y < p.height; y++) {
    let row = '';
    for (let x = 0; x < p.width; x++) row += grid[y * p.width + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

const INPUT = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Work budget per puzzle, in line solves (deterministic, no clock). Large
// puzzles get a small exact budget: propagation decides almost nothing on
// them, so exact search is hopeless and the budget would only burn time
// before the stochastic fallback. The fallback then gets the time instead.
function budgetFor(p: Puzzle): number {
  const cells = p.width * p.height;
  if (cells >= 2500) return 30000;
  return 40000 + cells * 60;
}

// Stochastic budget for a large puzzle that the exact solver could not
// finish: annealing iterations per ILS cycle and number of cycles.
// Deterministic (fixed counts), so output bytes are identical across runs.
const STOCH_ITERS_PER_CYCLE = 100000;
const STOCH_CYCLES = 1;

function main(): void {
  const ids = readdirSync(INPUT).sort();
  for (let idx = 0; idx < ids.length; idx++) {
    const id = ids[idx]!;
    const p = readPuzzle(readFileSync(join(INPUT, id, 'puzzle.txt'), 'utf8'));
    let out: Int8Array | null = solvePuzzle(p, budgetFor(p)).grid;
    if (!out) {
      // Exact search could not finish it: belief propagation + decimation,
      // finished by exact DFS. This is what solves the 60-70 puzzles (and
      // any medium puzzle the exact search stalls on).
      out = solveWithBP(p);
    }
    if (!out && p.width * p.height >= 2500) {
      // Last resort for a large puzzle nothing else could finish:
      // deterministic annealing best-effort. A wrong answer scores the
      // same 0 as a missing one, but a file must exist for every instance.
      const seed = (0x9e3779b9 ^ (p.width * 131 + p.height * 17 + idx * 1013)) >>> 0;
      const r = annealPuzzle(p, seed, STOCH_ITERS_PER_CYCLE, STOCH_CYCLES);
      const g = new Int8Array(p.width * p.height);
      for (let i = 0; i < g.length; i++) g[i] = r.grid[i]! === 1 ? FILLED : EMPTY;
      out = g;
    }
    const finalOut: Int8Array = out ?? new Int8Array(p.width * p.height);
    mkdirSync(join(OUTPUT, id), { recursive: true });
    writeFileSync(join(OUTPUT, id, 'solution.txt'), gridText(p, finalOut));
  }
}

if (process.argv[1] === fileURLToPath(import.meta.url)) main();
