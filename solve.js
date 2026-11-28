// A fast drop-in for makefun-diff 1.0.0: run(input) returns, for input { old, new }, exactly the patch string
// makefun-diff's diffPatch returns, byte for byte, computed with a leaner engine.
//
// How it matches the reference, rule for rule (the reference's header states the same):
// - Lines are cut after every "\n" (a "\r" stays part of its line); a last line with no "\n" is a line too, and
//   two lines are equal only as whole code-unit strings, newline or its absence included. Here each distinct
//   line content is interned to an integer id through one Map for both texts; a text's bare last line (no
//   "\n") takes the odd twin of its content's id, so id equality is exactly line equality.
// - The common prefix of the lines is kept, then the common suffix of what is left. Between them runs Myers's
//   greedy search with the reference's choices: on each diagonal the path reaching furthest into the old text,
//   the deletion when a deletion and an insertion reach the same point, no move past either text's end, no
//   edge-diagonal pruning, every snake followed fully, and the first path to reach both ends wins.
// - The patch (header line, hunks with 3 lines of context, change runs merged across at most 6 kept lines,
//   deletions before insertions inside a run, "%" after a line written without its newline) is formatted by
//   the same arithmetic as the reference.
//
// Where the speed comes from: the reference carries a linked list of path objects for every (edits, diagonal)
// pair it visits. This engine runs the same search in two flat passes over typed arrays. The forward pass keeps
// only the furthest reach per diagonal (two Int32Arrays) and records, per visited pair, the winning step's
// pre-snake reach and its kind in two growable flat arrays; the backward pass then replays those records from
// the winning end point, walking each snake back over the interned ids, and merges the steps into runs. No
// object is allocated per search step, lines are compared as integers, and line strings are only materialised
// for the lines a hunk actually prints.

/** Run kinds in the edit script. */
const KEEP = 0;
const DEL = 1;
const INS = 2;

/** Lines of context a hunk shows around a change run (the patch format's). */
const CONTEXT = 3;

/**
 * The edit runs of the middle slices A[a0, a1) and B[b0, b1) (interned line ids), as two parallel arrays
 * (kinds, counts) in order. Both slices are non-empty here unless one run settles it.
 */
function middleRuns(A, a0, a1, B, b0, b1, kinds, counts) {
  const N = a1 - a0;
  const M = b1 - b0;
  if (N === 0) {
    if (M > 0) { kinds.push(INS); counts.push(M); }
    return;
  }
  if (M === 0) { kinds.push(DEL); counts.push(N); return; }

  const As = A.subarray(a0, a1);
  const Bs = B.subarray(b0, b1);
  const maxD = N + M;
  const OFF = maxD + 1;
  let Vp = new Int32Array(2 * maxD + 3).fill(-1); // furthest reach per diagonal, previous level; -1: no path
  let Vc = new Int32Array(2 * maxD + 3).fill(-1); // this level
  // The d = 0 path: the snake from the first lines.
  let x = 0;
  while (x < N && x < M && As[x] === Bs[x]) x++;
  Vp[OFF] = x;
  if (x === N && x === M) { kinds.push(KEEP); counts.push(N); return; }

  // The step records: slot (d, k) sits at base(d) + (k + d) / 2, base(d) = (d - 1)(d + 2) / 2.
  let cap = 1 << 15;
  let stepX = new Int32Array(cap); // the winning step's reach into the old text before its snake
  let stepDel = new Uint8Array(cap); // 1 when the winning step is a deletion, 0 an insertion
  let D = -1;
  let endK = 0;
  outer: for (let d = 1; d <= maxD; d++) {
    const base = ((d - 1) * (d + 2)) / 2;
    if (base + d + 1 > cap) {
      let ncap = cap;
      while (base + d + 1 > ncap) ncap *= 2;
      const nx = new Int32Array(ncap);
      nx.set(stepX);
      stepX = nx;
      const nk = new Uint8Array(ncap);
      nk.set(stepDel);
      stepDel = nk;
      cap = ncap;
    }
    let idx = OFF - d;
    for (let k = -d; k <= d; k += 2, idx += 2) {
      const delFrom = Vp[idx - 1]; // the (d - 1)-path on diagonal k - 1, extended by a deletion
      const insFrom = Vp[idx + 1]; // the (d - 1)-path on diagonal k + 1, extended by an insertion
      const canDel = delFrom >= 0 && delFrom < N;
      const canIns = insFrom >= 0 && insFrom - k - 1 < M;
      if (!canDel && !canIns) { Vc[idx] = -1; continue; }
      // The candidate further into the old text wins; on a tie the deletion (delFrom + 1 >= insFrom is
      // the reference's oldPos comparison, shifted by one on both sides).
      let sx;
      let isDel;
      if (canDel && (!canIns || delFrom + 1 >= insFrom)) { sx = delFrom + 1; isDel = 1; } else { sx = insFrom; isDel = 0; }
      stepX[base + ((k + d) >> 1)] = sx;
      stepDel[base + ((k + d) >> 1)] = isDel;
      let cx = sx;
      let cy = sx - k;
      while (cx < N && cy < M && As[cx] === Bs[cy]) { cx++; cy++; }
      Vc[idx] = cx;
      if (cx === N && cy === M) { D = d; endK = k; break outer; }
    }
    const t = Vp;
    Vp = Vc;
    Vc = t;
  }
  if (D < 0) throw new Error('makefun-diff: the search ended without reaching both ends');

  // Replay backwards from the winning end point: each level's snake (its length off the recorded pre-snake
  // reach), then its step; the d = 0 snake closes the walk. Segments land in reverse, then merge forward.
  const rk = [];
  const rc = [];
  let bx = N;
  let bk = endK;
  for (let d = D; d >= 1; d--) {
    const slot = ((d - 1) * (d + 2)) / 2 + ((bk + d) >> 1);
    const sx = stepX[slot];
    if (bx > sx) { rk.push(KEEP); rc.push(bx - sx); }
    if (stepDel[slot] === 1) { rk.push(DEL); rc.push(1); bx = sx - 1; bk -= 1; } else { rk.push(INS); rc.push(1); bx = sx; bk += 1; }
  }
  if (bx > 0) { rk.push(KEEP); rc.push(bx); }
  for (let i = rk.length - 1; i >= 0; i--) {
    const kind = rk[i];
    if (kinds.length > 0 && kinds[kinds.length - 1] === kind) counts[counts.length - 1] += rc[i];
    else { kinds.push(kind); counts.push(rc[i]); }
  }
}

/** makefun-diff 1.0.0's answer for one case's input { old, new }: its patch of the two texts, as one string. */
export function run(input) {
  if (input === null || typeof input !== 'object' || typeof input.old !== 'string' || typeof input.new !== 'string') {
    throw new TypeError('makefun-diff: the input is { old, new }, two strings');
  }
  const aParts = input.old.split('\n');
  const bParts = input.new.split('\n');
  const aBare = aParts[aParts.length - 1] !== ''; // the old text's last line has no "\n"
  const bBare = bParts[bParts.length - 1] !== '';
  const n = aParts.length - 1 + (aBare ? 1 : 0);
  const m = bParts.length - 1 + (bBare ? 1 : 0);

  // Intern every line of both texts to an integer id (see the header): content id doubled, plus one for a
  // bare last line, so ids are equal exactly when lines are.
  const intern = new Map();
  let nextId = 0;
  const A = new Int32Array(n);
  for (let i = 0; i < n; i++) {
    const s = aParts[i];
    let id = intern.get(s);
    if (id === undefined) { id = nextId++; intern.set(s, id); }
    A[i] = 2 * id + (aBare && i === n - 1 ? 1 : 0);
  }
  const B = new Int32Array(m);
  for (let i = 0; i < m; i++) {
    const s = bParts[i];
    let id = intern.get(s);
    if (id === undefined) { id = nextId++; intern.set(s, id); }
    B[i] = 2 * id + (bBare && i === m - 1 ? 1 : 0);
  }

  // The common prefix, then the common suffix of what is left.
  let prefix = 0;
  const pLim = n < m ? n : m;
  while (prefix < pLim && A[prefix] === B[prefix]) prefix++;
  let suffix = 0;
  while (suffix < n - prefix && suffix < m - prefix && A[n - 1 - suffix] === B[m - 1 - suffix]) suffix++;

  // The full edit script as runs: the kept prefix, the middle's runs, the kept suffix.
  const kinds = [];
  const counts = [];
  if (prefix > 0) { kinds.push(KEEP); counts.push(prefix); }
  middleRuns(A, prefix, n - suffix, B, prefix, m - suffix, kinds, counts);
  if (suffix > 0) {
    if (kinds.length > 0 && kinds[kinds.length - 1] === KEEP) counts[counts.length - 1] += suffix;
    else { kinds.push(KEEP); counts.push(suffix); }
  }

  // The change runs: each a stretch of deletions and insertions between two kept lines, at old line o and
  // new line p (the reference's grouping of the runs, unchanged).
  const changes = [];
  let o = 0;
  let p = 0;
  let deleted = 0;
  let inserted = 0;
  for (let r = 0; r < kinds.length; r++) {
    const kind = kinds[r];
    const count = counts[r];
    if (kind === KEEP) { o += count; p += count; continue; }
    let c = changes[changes.length - 1];
    if (c === undefined || c.o + c.dels !== o || c.p + c.ins !== p) {
      c = { o, p, dels: 0, ins: 0 };
      changes.push(c);
    }
    if (kind === DEL) { c.dels += count; o += count; deleted += count; } else { c.ins += count; p += count; inserted += count; }
  }

  // The hunks: change runs at most 2 * CONTEXT kept lines apart share one.
  const hunks = [];
  for (const c of changes) {
    const h = hunks[hunks.length - 1];
    const prev = h !== undefined ? h[h.length - 1] : undefined;
    if (prev !== undefined && c.o - (prev.o + prev.dels) <= 2 * CONTEXT) h.push(c);
    else hunks.push([c]);
  }

  // One line as the patch writes it: its op, the line's content, a newline, and a "%" line of its own when
  // the line is its text's bare last line (written with a newline it does not have).
  const written = (op, parts, bare, last, i) =>
    bare && i === last ? `${op}${parts[i]}\n%\n` : `${op}${parts[i]}\n`;

  const out = [`makefun-diff/1 old=${n} new=${m} hunks=${hunks.length} deleted=${deleted} inserted=${inserted}\n`];
  const aLast = n - 1;
  const bLast = m - 1;
  for (const h of hunks) {
    const first = h[0];
    const last = h[h.length - 1];
    const oldStart = Math.max(0, first.o - CONTEXT);
    const newStart = first.p - (first.o - oldStart);
    const after = Math.min(CONTEXT, n - (last.o + last.dels));
    const oldEnd = last.o + last.dels + after;
    const newEnd = last.p + last.ins + after;
    out.push(`@ ${oldStart + 1} ${oldEnd - oldStart} ${newStart + 1} ${newEnd - newStart}\n`);
    let at = oldStart;
    for (const c of h) {
      for (; at < c.o; at++) out.push(written('=', aParts, aBare, aLast, at));
      for (let i = 0; i < c.dels; i++) out.push(written('-', aParts, aBare, aLast, c.o + i));
      for (let i = 0; i < c.ins; i++) out.push(written('+', bParts, bBare, bLast, c.p + i));
      at = c.o + c.dels;
    }
    for (; at < oldEnd; at++) out.push(written('=', aParts, aBare, aLast, at));
  }
  return out.join('');
}
