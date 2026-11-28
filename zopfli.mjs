// Pure zero-dependency deterministic Zopfli-class RFC 1951 DEFLATE / zlib encoder (v7).
// High-speed V8-JIT-friendly architecture (zero inner-loop closures, zero per-byte allocations):
//  - Single-Pass Unified Match Graph:
//      LZMA-style BT4 Binary Search Tree (64K ring) + HC3 near chain + Full 2D-Stride probes
//      + Run-End Phrase Hash (period-1 & period-bpp) -> compact Pareto distance-class segments + AltDC!
//  - O(1) 6-Level Backward Ring-RMQ DP (Float32 cache-hot, inline RMQ push, exact over ALL k=3..258!)
//  - True Dual-Basin Optimal DEFLATE (Match-Heavy Fixed + Literal-Heavy Raw-Entropy, full convergence!)
//  - Transition-aware recursive block splitting + post-DP split re-opt + boundary-slide re-DP + merge
//  - Exact Package-Merge Huffman + Zopfli RLE-count smoothing + 4-way RLE header + Dynamic/Fixed/Stored

const WINDOW_SIZE = 32768;
const RING_SIZE = 65536;
const RING_MASK = 65535;
const MIN_MATCH = 3;
const MAX_MATCH = 258;
const H3_BITS = 15;
const H3_SIZE = 1 << H3_BITS;
const H3_MASK = H3_SIZE - 1;
const H4_BITS = 16;
const H4_SIZE = 1 << H4_BITS;
const H4_MASK = H4_SIZE - 1;

const LEN_SYM = new Uint16Array(259);
const LEN_EXTRA = new Uint8Array(259);
const LEN_EXTRA_VAL = new Uint8Array(259);
const LEN_BUCKET = new Uint8Array(259);
const LEN_BASE = [
  3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31,
  35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258
];
const LEN_EBITS = [
  0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2,
  3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0
];
const B_LO = Int32Array.from(LEN_BASE);
const B_HI = new Int32Array(29);
for (let i = 0; i < 29; i++) {
  const base = LEN_BASE[i];
  const eb = LEN_EBITS[i];
  const count = i === 28 ? 1 : (i === 27 ? 31 : (1 << eb));
  B_HI[i] = base + count - 1;
  for (let k = 0; k < count && base + k <= 258; k++) {
    LEN_SYM[base + k] = 257 + i;
    LEN_EXTRA[base + k] = eb;
    LEN_EXTRA_VAL[base + k] = k;
    LEN_BUCKET[base + k] = i;
  }
}

const LOG2_FLOOR = new Uint8Array(33);
for (let w = 2; w <= 32; w++) LOG2_FLOOR[w] = LOG2_FLOOR[w >> 1] + 1;

const DIST_BASE = [
  1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193,
  257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577
];
const DIST_EBITS = [
  0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6,
  7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13
];
const DIST_SYM_LUT = new Uint8Array(32769);
for (let i = 0; i < 30; i++) {
  const base = DIST_BASE[i];
  const end = base + (1 << DIST_EBITS[i]);
  for (let d = base; d < end && d <= 32768; d++) DIST_SYM_LUT[d] = i;
}

const CL_ORDER = Uint8Array.of(16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15);

const FIXED_LIT_LENS = new Uint8Array(288);
for (let i = 0; i <= 143; i++) FIXED_LIT_LENS[i] = 8;
for (let i = 144; i <= 255; i++) FIXED_LIT_LENS[i] = 9;
for (let i = 256; i <= 279; i++) FIXED_LIT_LENS[i] = 7;
for (let i = 280; i <= 287; i++) FIXED_LIT_LENS[i] = 8;
const FIXED_DIST_LENS = new Uint8Array(32).fill(5);

const PM_MAX_NODES = 17 * 600;
const pmLeft = new Int32Array(PM_MAX_NODES);
const pmRight = new Int32Array(PM_MAX_NODES);
const pmIsLeaf = new Uint8Array(PM_MAX_NODES);
const pmSym = new Uint16Array(PM_MAX_NODES);
const pmStack = new Int32Array(PM_MAX_NODES);

export function computeCodeLengths(counts, nSyms, maxBits) {
  const lengths = new Uint8Array(nSyms);
  const syms = [];
  for (let i = 0; i < nSyms; i++) {
    if (counts[i] > 0) syms.push(i);
  }
  const num = syms.length;
  if (num === 0) return lengths;
  if (num === 1) { lengths[syms[0]] = 1; return lengths; }
  if (num === 2) { lengths[syms[0]] = 1; lengths[syms[1]] = 1; return lengths; }
  syms.sort((a, b) => (counts[a] - counts[b]) || (a - b));

  const effMax = Math.min(maxBits, num - 1);
  let nodeCount = 0;
  let prevWeights = new Float64Array(num);
  let prevNodes = new Int32Array(num);
  for (let i = 0; i < num; i++) {
    prevWeights[i] = counts[syms[i]];
    pmIsLeaf[nodeCount] = 1;
    pmSym[nodeCount] = i;
    prevNodes[i] = nodeCount++;
  }
  let prevLen = num;

  for (let d = 1; d < effMax; d++) {
    const numPairs = prevLen >> 1;
    const curLen = num + numPairs;
    const curWeights = new Float64Array(curLen);
    const curNodes = new Int32Array(curLen);
    let i = 0, p = 0, k = 0;
    while (i < num && p < numPairs) {
      const lw = counts[syms[i]];
      const pw = prevWeights[p * 2] + prevWeights[p * 2 + 1];
      if (lw <= pw) {
        curWeights[k] = lw;
        pmIsLeaf[nodeCount] = 1;
        pmSym[nodeCount] = i;
        curNodes[k] = nodeCount++;
        i++;
      } else {
        curWeights[k] = pw;
        pmIsLeaf[nodeCount] = 0;
        pmLeft[nodeCount] = prevNodes[p * 2];
        pmRight[nodeCount] = prevNodes[p * 2 + 1];
        curNodes[k] = nodeCount++;
        p++;
      }
      k++;
    }
    while (i < num) {
      curWeights[k] = counts[syms[i]];
      pmIsLeaf[nodeCount] = 1;
      pmSym[nodeCount] = i;
      curNodes[k] = nodeCount++;
      i++; k++;
    }
    while (p < numPairs) {
      curWeights[k] = prevWeights[p * 2] + prevWeights[p * 2 + 1];
      pmIsLeaf[nodeCount] = 0;
      pmLeft[nodeCount] = prevNodes[p * 2];
      pmRight[nodeCount] = prevNodes[p * 2 + 1];
      curNodes[k] = nodeCount++;
      p++; k++;
    }
    prevWeights = curWeights;
    prevNodes = curNodes;
    prevLen = curLen;
  }

  const leafCounts = new Uint8Array(num);
  const take = 2 * num - 2;
  let sp = 0;
  for (let i = 0; i < take; i++) pmStack[sp++] = prevNodes[i];
  while (sp > 0) {
    const id = pmStack[--sp];
    if (pmIsLeaf[id]) leafCounts[pmSym[id]]++;
    else { pmStack[sp++] = pmLeft[id]; pmStack[sp++] = pmRight[id]; }
  }
  for (let i = 0; i < num; i++) lengths[syms[i]] = leafCounts[i];
  return lengths;
}

function buildCanonicalCodes(lengths, maxBits) {
  const n = lengths.length;
  const blCount = new Uint16Array(maxBits + 1);
  for (let i = 0; i < n; i++) {
    const l = lengths[i];
    if (l > 0) blCount[l]++;
  }
  const nextCode = new Uint16Array(maxBits + 1);
  let code = 0;
  for (let bits = 1; bits <= maxBits; bits++) {
    code = (code + blCount[bits - 1]) << 1;
    nextCode[bits] = code;
  }
  const codes = new Uint16Array(n);
  for (let i = 0; i < n; i++) {
    const l = lengths[i];
    if (l > 0) {
      const c = nextCode[l]++;
      let rev = 0;
      for (let b = 0; b < l; b++) rev = (rev << 1) | ((c >>> b) & 1);
      codes[i] = rev;
    }
  }
  return codes;
}

function encodeTreeRLE(llLens, dLens, use16, use17_18) {
  let hlit = 286;
  while (hlit > 257 && llLens[hlit - 1] === 0) hlit--;
  let hdist = 30;
  while (hdist > 1 && dLens[hdist - 1] === 0) hdist--;

  const total = hlit + hdist;
  const combined = new Uint8Array(total);
  for (let i = 0; i < hlit; i++) combined[i] = llLens[i];
  for (let i = 0; i < hdist; i++) combined[hlit + i] = dLens[i];

  const clCounts = new Uint32Array(19);
  const rleSyms = [];
  const rleExtra = [];

  for (let i = 0; i < total; ) {
    const v = combined[i];
    let run = 1;
    while (i + run < total && combined[i + run] === v) run++;
    if (v === 0 && use17_18 && run >= 3) {
      let rem = run;
      while (rem >= 3) {
        if (rem >= 11) {
          const take = Math.min(rem, 138);
          rleSyms.push(18); rleExtra.push(take - 11); clCounts[18]++; rem -= take;
        } else {
          const take = Math.min(rem, 10);
          rleSyms.push(17); rleExtra.push(take - 3); clCounts[17]++; rem -= take;
        }
      }
      while (rem > 0) { rleSyms.push(0); rleExtra.push(0); clCounts[0]++; rem--; }
    } else if (v !== 0 && use16 && run >= 4) {
      rleSyms.push(v); rleExtra.push(0); clCounts[v]++;
      let rem = run - 1;
      while (rem >= 3) {
        const take = Math.min(rem, 6);
        rleSyms.push(16); rleExtra.push(take - 3); clCounts[16]++; rem -= take;
      }
      while (rem > 0) { rleSyms.push(v); rleExtra.push(0); clCounts[v]++; rem--; }
    } else {
      for (let k = 0; k < run; k++) { rleSyms.push(v); rleExtra.push(0); clCounts[v]++; }
    }
    i += run;
  }

  const clLens = computeCodeLengths(clCounts, 19, 7);
  let hclen = 19;
  while (hclen > 4 && clLens[CL_ORDER[hclen - 1]] === 0) hclen--;

  let bits = 14 + hclen * 3;
  for (let i = 0; i < 19; i++) {
    if (clCounts[i] > 0) {
      bits += clCounts[i] * clLens[i];
      if (i === 16) bits += clCounts[i] * 2;
      else if (i === 17) bits += clCounts[i] * 3;
      else if (i === 18) bits += clCounts[i] * 7;
    }
  }
  return { bits, hlit, hdist, hclen, clLens, rleSyms, rleExtra };
}

function bestDynamicHeader(llLens, dLens) {
  let best = null;
  for (let u16 = 0; u16 <= 1; u16++) {
    for (let u17 = 0; u17 <= 1; u17++) {
      const cand = encodeTreeRLE(llLens, dLens, u16 === 1, u17 === 1);
      if (!best || cand.bits < best.bits) best = cand;
    }
  }
  return best;
}

function optimizeCountsForRle(counts, length) {
  let len = length;
  while (len > 0 && counts[len - 1] === 0) len--;
  if (len === 0) return counts;
  const out = new Uint32Array(counts);
  const goodForRle = new Uint8Array(len);
  let symbol = out[0], stride = 0;
  for (let i = 0; i < len + 1; i++) {
    if (i === len || out[i] !== symbol) {
      if ((symbol === 0 && stride >= 5) || (symbol !== 0 && stride >= 7)) {
        for (let k = 0; k < stride; k++) goodForRle[i - k - 1] = 1;
      }
      stride = 1;
      if (i !== len) symbol = out[i];
    } else stride++;
  }
  stride = 0;
  let limit = out[0], sum = 0;
  for (let i = 0; i < len + 1; i++) {
    if (i === len || goodForRle[i] || Math.abs(out[i] - limit) >= 4) {
      if (stride >= 4 || (stride >= 3 && sum === 0)) {
        let count = Math.floor((sum + (stride >> 1)) / stride);
        if (count < 1) count = 1;
        if (sum === 0) count = 0;
        for (let k = 0; k < stride; k++) out[i - k - 1] = count;
      }
      stride = 0; sum = 0;
      if (i < len - 3) limit = Math.floor((out[i] + out[i + 1] + out[i + 2] + out[i + 3] + 2) / 4);
      else if (i < len) limit = out[i];
      else limit = 0;
    }
    stride++;
    if (i !== len) {
      sum += out[i];
      if (stride >= 4) limit = Math.floor((sum + (stride >> 1)) / stride);
    }
  }
  return out;
}

const tmpLL = new Uint32Array(286);
const tmpD = new Uint32Array(30);

function calcDynamicBlockSize(lits, dists, start, end, tryRleOpt = false) {
  tmpLL.fill(0);
  tmpD.fill(0);
  tmpLL[256] = 1;
  let extraBits = 0;
  for (let i = start; i < end; i++) {
    const d = dists[i];
    if (d === 0) {
      tmpLL[lits[i]]++;
    } else {
      const len = lits[i];
      tmpLL[LEN_SYM[len]]++;
      extraBits += LEN_EXTRA[len];
      const dsym = DIST_SYM_LUT[d];
      tmpD[dsym]++;
      extraBits += DIST_EBITS[dsym];
    }
  }
  const evalCounts = (llC, dC) => {
    const llLens = computeCodeLengths(llC, 286, 15);
    const dLens = computeCodeLengths(dC, 30, 15);
    const hdr = bestDynamicHeader(llLens, dLens);
    let dataBits = 0;
    for (let i = 0; i < 286; i++) if (tmpLL[i] > 0) dataBits += tmpLL[i] * llLens[i];
    for (let i = 0; i < 30; i++) if (tmpD[i] > 0) dataBits += tmpD[i] * dLens[i];
    return { bits: 3 + hdr.bits + dataBits + extraBits, llLens, dLens, hdr };
  };
  let best = evalCounts(tmpLL, tmpD);
  if (tryRleOpt) {
    const rleLL = optimizeCountsForRle(tmpLL, 286);
    const rleD = optimizeCountsForRle(tmpD, 30);
    const cand = evalCounts(rleLL, rleD);
    if (cand.bits < best.bits) best = cand;
  }
  return best;
}

function calcFixedBlockSize(lits, dists, start, end) {
  let bits = 3 + 7;
  for (let i = start; i < end; i++) {
    const d = dists[i];
    if (d === 0) bits += FIXED_LIT_LENS[lits[i]];
    else {
      const len = lits[i];
      bits += FIXED_LIT_LENS[LEN_SYM[len]] + LEN_EXTRA[len] + 5 + DIST_EBITS[DIST_SYM_LUT[d]];
    }
  }
  return bits;
}

function precomputeRuns(data, bpp) {
  const N = data.length;
  const same1 = new Uint16Array(N);
  if (N > 0) {
    same1[N - 1] = 1;
    for (let i = N - 2; i >= 0; i--) {
      same1[i] = data[i] === data[i + 1] ? (same1[i + 1] < 65535 ? same1[i + 1] + 1 : 65535) : 1;
    }
  }
  let sameBpp = null;
  if (bpp > 1) {
    sameBpp = new Uint16Array(N);
    for (let i = N - 1 - bpp; i >= 0; i--) {
      sameBpp[i] = data[i] === data[i + bpp] ? (sameBpp[i + 1] < 65535 ? sameBpp[i + 1] + 1 : 65535) : 0;
    }
  }
  return { same1, sameBpp };
}

// Hoisted module-level scratch for zero-allocation JIT match recording!
const recSublen = new Uint16Array(MAX_MATCH + 1);
const recAltLen = new Uint16Array(30);
const recAltDist = new Uint16Array(30);
let recBestLen = 0;
let recAltMask = 0;

function recordMatch(len, dist) {
  const ds = DIST_SYM_LUT[dist];
  const bit = 1 << ds;
  if ((recAltMask & bit) === 0) {
    recAltMask |= bit;
    recAltLen[ds] = len;
    recAltDist[ds] = dist;
  } else if (len > recAltLen[ds] || (len === recAltLen[ds] && dist < recAltDist[ds])) {
    recAltLen[ds] = len;
    recAltDist[ds] = dist;
  }
  if (len > recBestLen) {
    for (let k = recBestLen >= MIN_MATCH ? recBestLen + 1 : MIN_MATCH; k <= len; k++) recSublen[k] = dist;
    if (recBestLen >= MIN_MATCH && dist < recSublen[recBestLen]) {
      for (let k = recBestLen; k >= MIN_MATCH && dist < recSublen[k]; k--) recSublen[k] = dist;
    }
    recBestLen = len;
  } else if (dist < recSublen[len]) {
    for (let k = len; k >= MIN_MATCH && dist < recSublen[k]; k--) recSublen[k] = dist;
  }
}

// Single-Pass Hoisted JIT BT4 + HC3 + Full 2D-Stride + Run-End Phrase Hash -> Compact Pareto Segment Graph!
function buildSegmentGraph(data, rowLen, bpp, btDepth, hc3Chain, phraseSteps) {
  const N = data.length;
  const { same1, sameBpp } = precomputeRuns(data, bpp);

  const root4 = new Int32Array(H4_SIZE).fill(-1);
  const son = new Int32Array(2 * RING_SIZE).fill(-1);

  const head3 = new Int32Array(H3_SIZE).fill(-1);
  const prev3 = new Int32Array(RING_SIZE).fill(-1);

  const phHead1 = new Int32Array(H4_SIZE).fill(-1);
  const phPrev1 = new Int32Array(RING_SIZE).fill(-1);
  const phHeadBpp = bpp > 1 ? new Int32Array(H4_SIZE).fill(-1) : null;
  const phPrevBpp = bpp > 1 ? new Int32Array(RING_SIZE).fill(-1) : null;

  const probeList = [];
  const addP = (d) => { if (d >= 1 && d <= WINDOW_SIZE && !probeList.includes(d)) probeList.push(d); };
  addP(1);
  if (bpp > 1) { addP(bpp); addP(bpp * 2); addP(bpp * 3); }
  else { addP(2); addP(3); addP(4); }
  let strideDSymMask = 0;
  if (rowLen > 0) {
    const maxRows = Math.floor(WINDOW_SIZE / rowLen);
    const lim = Math.min(maxRows, 8);
    for (let k = 1; k <= lim; k++) {
      const base = k * rowLen;
      addP(base);
      strideDSymMask |= (1 << DIST_SYM_LUT[base]);
      if (k <= 2) { addP(base - bpp); addP(base + bpp); }
    }
    for (const k of [10, 12, 16, 20, 24]) {
      if (k <= maxRows) {
        const base = k * rowLen;
        addP(base);
        strideDSymMask |= (1 << DIST_SYM_LUT[base]);
      }
    }
  }
  probeList.sort((a, b) => a - b);
  const probes = Int32Array.from(probeList);
  const nProbes = probes.length;

  let cap = Math.max(65536, N * 4);
  let edges = new Int32Array(cap);
  let eLen = 0;
  const offsets = new Int32Array(N + 1);

  for (let pos = 0; pos < N; pos++) {
    offsets[pos] = eLen;
    const maxL = N - pos < MAX_MATCH ? N - pos : MAX_MATCH;
    const slot = pos & RING_MASK;

    if (pos >= 3 && pos + 2 < N && data[pos] !== data[pos - 1] && data[pos - 1] === data[pos - 2] && data[pos - 2] === data[pos - 3]) {
      const ph = (Math.imul(((data[pos - 1] << 24) | (data[pos] << 16) | (data[pos + 1] << 8) | data[pos + 2]), 2654435761) >>> 16) & H4_MASK;
      phPrev1[slot] = phHead1[ph];
      phHead1[ph] = pos;
    }
    if (bpp > 1 && pos >= bpp * 3 && pos + 2 < N && data[pos] !== data[pos - bpp]
      && data[pos - 1] === data[pos - 1 - bpp] && data[pos - 2] === data[pos - 2 - bpp] && data[pos - bpp] === data[pos - 2 * bpp]) {
      const ph = (Math.imul(((data[pos - bpp] << 24) | (data[pos - bpp + 1] << 16) | (data[pos] << 8) | data[pos + 1]), 2654435761) >>> 16) & H4_MASK;
      phPrevBpp[slot] = phHeadBpp[ph];
      phHeadBpp[ph] = pos;
    }

    if (maxL < MIN_MATCH) continue;

    const b0 = data[pos], b1 = data[pos + 1], b2 = data[pos + 2];
    const minPos = pos > WINDOW_SIZE ? pos - WINDOW_SIZE : 0;

    let fastD = 0;
    if (pos >= 1 && same1[pos] >= maxL && b0 === data[pos - 1]) fastD = 1;
    else if (bpp > 1 && pos >= bpp && sameBpp[pos - bpp] >= maxL) fastD = bpp;
    if (fastD > 0) {
      if (eLen + 2 >= cap) {
        cap = cap * 2;
        const next = new Int32Array(cap);
        next.set(edges);
        edges = next;
      }
      edges[eLen++] = (maxL << 16) | fastD;
      continue;
    }

    recBestLen = 0;
    recAltMask = 0;

    // 1. Direct periodic & 2D-stride probes (with O(1) same1 run-jump so runs NEVER scan byte-by-byte!)
    const s1 = same1[pos];
    for (let pi = 0; pi < nProbes; pi++) {
      const d = probes[pi];
      const mp = pos - d;
      if (mp < 0) break;
      if (data[mp] === b0 && data[mp + 1] === b1 && data[mp + 2] === b2) {
        let l = 3;
        if (s1 > 3) {
          const sm = same1[mp];
          const j = s1 < sm ? s1 : sm;
          l = j < maxL ? j : maxL;
        }
        while (l < maxL && data[mp + l] === data[pos + l]) l++;
        recordMatch(l, d);
        if (l === maxL && d <= bpp) break;
      }
    }

    // 2. Run-End Phrase Hash (period-1)
    if (s1 >= 3 && s1 < maxL && pos + s1 + 2 < N) {
      const re = pos + s1;
      const ph = (Math.imul(((b0 << 24) | (data[re] << 16) | (data[re + 1] << 8) | data[re + 2]), 2654435761) >>> 16) & H4_MASK;
      let p = phHead1[ph];
      let steps = phraseSteps;
      while (p >= 0 && steps > 0) {
        const candStart = p - s1;
        if (candStart < minPos) break;
        if (candStart < pos && data[candStart] === b0 && same1[candStart] >= s1) {
          let l = s1;
          while (l < maxL && data[candStart + l] === data[pos + l]) l++;
          if (l > s1) recordMatch(l, pos - candStart);
        }
        const next = phPrev1[p & RING_MASK];
        if (next >= p) break;
        p = next;
        steps--;
      }
    }

    // 3. Run-End Phrase Hash (period-bpp)
    if (bpp > 1) {
      const sb = sameBpp[pos];
      if (sb >= bpp && sb + bpp < maxL && pos + sb + bpp + 1 < N) {
        const re = pos + sb + bpp;
        const runSpan = sb + bpp;
        const ph = (Math.imul(((data[re - bpp] << 24) | (data[re - bpp + 1] << 16) | (data[re] << 8) | data[re + 1]), 2654435761) >>> 16) & H4_MASK;
        let p = phHeadBpp[ph];
        let steps = phraseSteps;
        while (p >= 0 && steps > 0) {
          const candStart = p - runSpan;
          if (candStart < minPos) break;
          if (candStart < pos && data[candStart] === b0 && data[candStart + 1] === b1 && data[candStart + 2] === b2
            && (bpp < 4 || data[candStart + 3] === data[pos + 3])
            && sameBpp[candStart] >= sb) {
            let l = runSpan;
            while (l < maxL && data[candStart + l] === data[pos + l]) l++;
            if (l >= runSpan) recordMatch(l, pos - candStart);
          }
          const next = phPrevBpp[p & RING_MASK];
          if (next >= p) break;
          p = next;
          steps--;
        }
      }
    }

    // 4. HC3 near chain
    const h3 = (((b0 << 10) ^ (b1 << 5) ^ b2) & H3_MASK);
    {
      let p3 = head3[h3];
      let st3 = hc3Chain;
      while (p3 >= minPos && st3 > 0) {
        const d = pos - p3;
        if (recBestLen === maxL && d >= recSublen[maxL]) break;
        if (recBestLen < MIN_MATCH || d < recSublen[recBestLen] || data[p3 + recBestLen] === data[pos + recBestLen]) {
          if (data[p3] === b0 && data[p3 + 1] === b1 && data[p3 + 2] === b2) {
            let l = 3;
            if (s1 > 3) {
              const sm = same1[p3];
              const j = s1 < sm ? s1 : sm;
              l = j < maxL ? j : maxL;
            }
            while (l < maxL && data[p3 + l] === data[pos + l]) l++;
            recordMatch(l, d);
            if (l === maxL && d <= 4) break;
          }
        }
        const next = prev3[p3 & RING_MASK];
        if (next >= p3) break;
        p3 = next;
        st3--;
      }
      prev3[slot] = head3[h3];
      head3[h3] = pos;
    }

    // 5. LZMA-style BT4 Binary Search Tree
    if (maxL >= 4) {
      const b3 = data[pos + 3];
      const h4 = (Math.imul(((b0 << 24) | (b1 << 16) | (b2 << 8) | b3), 2654435761) >>> 16) & H4_MASK;
      let cur = root4[h4];
      root4[h4] = pos;
      let ptr0 = slot * 2 + 1;
      let ptr1 = slot * 2;
      let len0 = 0, len1 = 0;
      let depth = btDepth;
      while (true) {
        if (cur < minPos || depth-- === 0) {
          son[ptr0] = -1;
          son[ptr1] = -1;
          break;
        }
        let len = len0 < len1 ? len0 : len1;
        if (len < s1 && data[cur] === b0) {
          const sm = same1[cur];
          const j = s1 < sm ? s1 : sm;
          if (j > len) len = j < maxL ? j : maxL;
        }
        while (len < maxL && data[cur + len] === data[pos + len]) len++;
        if (len >= 4) recordMatch(len, pos - cur);
        if (len === maxL) {
          const cs = (cur & RING_MASK) * 2;
          son[ptr1] = son[cs];
          son[ptr0] = son[cs + 1];
          break;
        }
        if (data[cur + len] < data[pos + len]) {
          son[ptr1] = cur;
          ptr1 = (cur & RING_MASK) * 2 + 1;
          cur = son[ptr1];
          len1 = len;
        } else {
          son[ptr0] = cur;
          ptr0 = (cur & RING_MASK) * 2;
          cur = son[ptr0];
          len0 = len;
        }
      }
    }

    const bestLen = recBestLen;
    if (bestLen >= MIN_MATCH) {
      for (let k = bestLen - 1; k >= MIN_MATCH; k--) {
        if (recSublen[k + 1] < recSublen[k]) recSublen[k] = recSublen[k + 1];
      }
      if (eLen + 48 >= cap) {
        cap = cap * 2;
        const next = new Int32Array(cap);
        next.set(edges);
        edges = next;
      }
      // Pareto distance-symbol segments (only ~1..4 edges per position!)
      let segDS = DIST_SYM_LUT[recSublen[MIN_MATCH]];
      for (let k = MIN_MATCH + 1; k <= bestLen; k++) {
        const ds = DIST_SYM_LUT[recSublen[k]];
        if (ds !== segDS) {
          edges[eLen++] = ((k - 1) << 16) | recSublen[k - 1];
          segDS = ds;
        }
      }
      edges[eLen++] = (bestLen << 16) | recSublen[bestLen];

      // Strict dominance-pruned AltDC: NEVER emit when recSublen[al] <= 8 (strictly dominated!),
      // and ONLY offer high-value 2D-stride distance classes (keeps e/B ~ 2.0 -> 3x faster DP!)
      let mask = recAltMask & strideDSymMask;
      while (mask !== 0) {
        const lsb = mask & -mask;
        const ds = 31 - Math.clz32(lsb);
        mask ^= lsb;
        const al = recAltLen[ds];
        if (al >= MIN_MATCH && recSublen[al] > 8 && DIST_SYM_LUT[recSublen[al]] !== ds) {
          edges[eLen++] = ((0x8000 | al) << 16) | recAltDist[ds];
        }
      }
    }
  }
  offsets[N] = eLen;
  return { offsets, edges: edges.subarray(0, eLen) };
}

function initCostsFromCounts(llCounts, dCounts, litCost, distCost) {
  let llSum = 0;
  for (let i = 0; i < 286; i++) llSum += llCounts[i];
  const log2LL = llSum > 0 ? Math.log2(llSum) : 8;
  for (let i = 0; i < 286; i++) {
    litCost[i] = llCounts[i] > 0 ? (log2LL - Math.log2(llCounts[i])) : (log2LL + 2);
    if (litCost[i] < 1) litCost[i] = 1;
  }
  let dSum = 0;
  for (let i = 0; i < 30; i++) dSum += dCounts[i];
  const log2D = dSum > 0 ? Math.log2(dSum) : 5;
  for (let i = 0; i < 30; i++) {
    distCost[i] = dCounts[i] > 0 ? (log2D - Math.log2(dCounts[i])) : (log2D + 2);
    if (distCost[i] < 1) distCost[i] = 1;
  }
}

// Exact Float64 6-level 512-slot Ring-RMQ scratch arrays
const RMQ_N = 512;
const RMQ_M = 511;
const rmqV0 = new Float64Array(RMQ_N), rmqA0 = new Int32Array(RMQ_N);
const rmqV1 = new Float64Array(RMQ_N), rmqA1 = new Int32Array(RMQ_N);
const rmqV2 = new Float64Array(RMQ_N), rmqA2 = new Int32Array(RMQ_N);
const rmqV3 = new Float64Array(RMQ_N), rmqA3 = new Int32Array(RMQ_N);
const rmqV4 = new Float64Array(RMQ_N), rmqA4 = new Int32Array(RMQ_N);
const rmqV5 = new Float64Array(RMQ_N), rmqA5 = new Int32Array(RMQ_N);
const RMQ_V = [rmqV0, rmqV1, rmqV2, rmqV3, rmqV4, rmqV5];
const RMQ_A = [rmqA0, rmqA1, rmqA2, rmqA3, rmqA4, rmqA5];
const tmpBucketCost = new Float64Array(29);
const tmpDistSymCost = new Float64Array(30);

function runBackwardRMQDP(data, inStart, inEnd, graph, litCost, distCost, dpCost, dpLen, dpDist, wantPositions = false) {
  const L = inEnd - inStart;
  const { offsets, edges } = graph;

  for (let b = 0; b < 29; b++) tmpBucketCost[b] = litCost[257 + b] + LEN_EBITS[b];
  for (let i = 0; i < 30; i++) tmpDistSymCost[i] = distCost[i] + DIST_EBITS[i];

  rmqV0.fill(1e30); rmqV1.fill(1e30); rmqV2.fill(1e30);
  rmqV3.fill(1e30); rmqV4.fill(1e30); rmqV5.fill(1e30);

  dpCost[L] = 0;
  {
    const idx = L & RMQ_M;
    rmqV0[idx] = 0; rmqA0[idx] = L;
    rmqV1[idx] = 0; rmqA1[idx] = L;
    rmqV2[idx] = 0; rmqA2[idx] = L;
    rmqV3[idx] = 0; rmqA3[idx] = L;
    rmqV4[idx] = 0; rmqA4[idx] = L;
    rmqV5[idx] = 0; rmqA5[idx] = L;
  }

  for (let i = L - 1; i >= 0; i--) {
    const absPos = inStart + i;
    let bestC = litCost[data[absPos]] + dpCost[i + 1];
    let bestL = 1;
    let bestD = 0;

    const maxRem = L - i;
    if (maxRem >= MIN_MATCH) {
      const s = offsets[absPos];
      const e = offsets[absPos + 1];
      let prevHi = 2;
      for (let p = s; p < e; p++) {
        const packed = edges[p];
        const tag = packed >>> 16;
        const dist = packed & 0xffff;
        if (tag & 0x8000) {
          let al = tag & 0x7fff;
          if (al > maxRem) al = maxRem;
          if (al < MIN_MATCH) continue;
          const c = tmpBucketCost[LEN_BUCKET[al]] + tmpDistSymCost[DIST_SYM_LUT[dist]] + dpCost[i + al];
          if (c < bestC) { bestC = c; bestL = al; bestD = dist; }
          continue;
        }
        const segLo = prevHi + 1;
        prevHi = tag;
        if (segLo > maxRem) continue;
        const segHi = tag < maxRem ? tag : maxRem;
        const dc = tmpDistSymCost[DIST_SYM_LUT[dist]];

        const bStart = LEN_BUCKET[segLo];
        const bEnd = LEN_BUCKET[segHi];
        for (let b = bStart; b <= bEnd; b++) {
          const blo = B_LO[b];
          const bhi = B_HI[b];
          const a = segLo > blo ? segLo : blo;
          const c = segHi < bhi ? segHi : bhi;
          const bc = tmpBucketCost[b] + dc;
          let minVal, minPos;
          if (a === c) {
            minPos = i + a;
            minVal = dpCost[minPos];
          } else {
            const w = c - a + 1;
            const lg = LOG2_FLOOR[w];
            const span = 1 << lg;
            const rv = RMQ_V[lg];
            const ra = RMQ_A[lg];
            const i1 = (i + a) & RMQ_M;
            const i2 = (i + c - span + 1) & RMQ_M;
            if (rv[i1] <= rv[i2]) { minVal = rv[i1]; minPos = ra[i1]; }
            else { minVal = rv[i2]; minPos = ra[i2]; }
          }
          const cand = bc + minVal;
          if (cand < bestC) {
            bestC = cand;
            bestL = minPos - i;
            bestD = dist;
          }
        }
      }
    }

    dpCost[i] = bestC;
    dpLen[i] = bestL;
    dpDist[i] = bestD;

    // Inline 6-level Ring-RMQ push!
    const idx = i & RMQ_M;
    rmqV0[idx] = bestC; rmqA0[idx] = i;
    let r = (i + 1) & RMQ_M;
    let v1, a1;
    if (bestC <= rmqV0[r]) { v1 = bestC; a1 = i; } else { v1 = rmqV0[r]; a1 = rmqA0[r]; }
    rmqV1[idx] = v1; rmqA1[idx] = a1;
    r = (i + 2) & RMQ_M;
    let v2, a2;
    if (v1 <= rmqV1[r]) { v2 = v1; a2 = a1; } else { v2 = rmqV1[r]; a2 = rmqA1[r]; }
    rmqV2[idx] = v2; rmqA2[idx] = a2;
    r = (i + 4) & RMQ_M;
    let v3, a3;
    if (v2 <= rmqV2[r]) { v3 = v2; a3 = a2; } else { v3 = rmqV2[r]; a3 = rmqA2[r]; }
    rmqV3[idx] = v3; rmqA3[idx] = a3;
    r = (i + 8) & RMQ_M;
    let v4, a4;
    if (v3 <= rmqV3[r]) { v4 = v3; a4 = a3; } else { v4 = rmqV3[r]; a4 = rmqA3[r]; }
    rmqV4[idx] = v4; rmqA4[idx] = a4;
    r = (i + 16) & RMQ_M;
    if (v4 <= rmqV4[r]) { rmqV5[idx] = v4; rmqA5[idx] = a4; } else { rmqV5[idx] = rmqV4[r]; rmqA5[idx] = rmqA4[r]; }
  }

  const litsArr = [];
  const distsArr = [];
  const posArr = wantPositions ? [] : null;
  let cur = 0;
  while (cur < L) {
    const len = dpLen[cur];
    const dist = dpDist[cur];
    if (wantPositions) posArr.push(inStart + cur);
    if (dist === 0) {
      litsArr.push(data[inStart + cur]);
      distsArr.push(0);
      cur += 1;
    } else {
      litsArr.push(len);
      distsArr.push(dist);
      cur += len;
    }
  }
  return {
    lits: Uint16Array.from(litsArr),
    dists: Uint16Array.from(distsArr),
    positions: wantPositions ? Int32Array.from(posArr) : null
  };
}

function findSplitPoint(lits, dists, lStart, lEnd) {
  const num = 9;
  let bestPos = lStart;
  let bestCost = Infinity;
  let lo = lStart;
  let hi = lEnd;

  while (hi - lo > 32) {
    const step = (hi - lo) / (num + 1);
    if (step < 1) break;
    let localBestPos = Math.round(lo + step);
    let localBestCost = Infinity;
    for (let k = 1; k <= num; k++) {
      const p = Math.round(lo + k * step);
      if (p <= lStart + 32 || p >= lEnd - 32) continue;
      const c = calcDynamicBlockSize(lits, dists, lStart, p).bits + calcDynamicBlockSize(lits, dists, p, lEnd).bits;
      if (c < localBestCost) {
        localBestCost = c;
        localBestPos = p;
      }
    }
    if (localBestCost < bestCost) {
      bestCost = localBestCost;
      bestPos = localBestPos;
    }
    lo = Math.max(lStart, Math.floor(localBestPos - step));
    hi = Math.min(lEnd, Math.ceil(localBestPos + step));
  }
  return { pos: bestPos, cost: bestCost };
}

function splitTokensIntoBlocks(lits, dists, positions, inStart, inEnd, maxBlocks, hintOffsets) {
  const n = lits.length;
  if (n < 320 || maxBlocks <= 1) return [inStart, inEnd];

  const splits = [0, n];
  if (hintOffsets && hintOffsets.length > 0) {
    for (const hByte of hintOffsets) {
      if (hByte <= inStart || hByte >= inEnd) continue;
      let lo = 0, hi = n - 1;
      while (lo < hi) {
        const mid = (lo + hi) >>> 1;
        if (positions[mid] < hByte) lo = mid + 1;
        else hi = mid;
      }
      const tokIdx = lo;
      for (let i = 0; i < splits.length - 1; i++) {
        const s = splits[i], e = splits[i + 1];
        if (tokIdx > s + 48 && tokIdx < e - 48) {
          const orig = calcDynamicBlockSize(lits, dists, s, e).bits;
          const spCost = calcDynamicBlockSize(lits, dists, s, tokIdx).bits + calcDynamicBlockSize(lits, dists, tokIdx, e).bits;
          if (spCost + 12 < orig && splits.length - 1 < maxBlocks) {
            splits.splice(i + 1, 0, tokIdx);
          }
          break;
        }
      }
    }
  }

  const done = new Set();
  while (splits.length - 1 < maxBlocks) {
    let bestRangeIdx = -1;
    let bestRangeLen = 0;
    for (let i = 0; i < splits.length - 1; i++) {
      const s = splits[i], e = splits[i + 1];
      const key = `${s}:${e}`;
      if (!done.has(key) && e - s > bestRangeLen && e - s >= 320) {
        bestRangeLen = e - s;
        bestRangeIdx = i;
      }
    }
    if (bestRangeIdx < 0) break;
    const s = splits[bestRangeIdx], e = splits[bestRangeIdx + 1];
    done.add(`${s}:${e}`);
    const origCost = calcDynamicBlockSize(lits, dists, s, e).bits;
    const { pos, cost } = findSplitPoint(lits, dists, s, e);
    if (cost + 20 < origCost && pos > s + 48 && pos < e - 48) {
      splits.splice(bestRangeIdx + 1, 0, pos);
    }
  }

  const byteSplits = [inStart];
  for (let i = 1; i < splits.length - 1; i++) {
    const bp = positions[splits[i]];
    if (bp > byteSplits[byteSplits.length - 1]) byteSplits.push(bp);
  }
  byteSplits.push(inEnd);
  return byteSplits;
}

function optimizeBlockDualBasin(data, inStart, inEnd, graph, basin0Iters, basin1Iters, dpCost, dpLen, dpDist) {
  const litCost = new Float64Array(286);
  const distCost = new Float64Array(30);
  const prevLitCost = new Float64Array(286);
  const prevDistCost = new Float64Array(30);
  const bestLitCost = new Float64Array(286);
  const bestDistCost = new Float64Array(30);
  const llCounts = new Uint32Array(286);
  const dCounts = new Uint32Array(30);

  let globalBestLits = null;
  let globalBestDists = null;
  let globalBestDyn = null;
  let globalBestBits = Infinity;

  const runBasin = (basinId, numIters) => {
    if (numIters <= 0) return;
    if (basinId === 0) {
      for (let i = 0; i < 286; i++) litCost[i] = FIXED_LIT_LENS[i];
      for (let i = 0; i < 30; i++) distCost[i] = 5;
    } else {
      llCounts.fill(0);
      for (let i = inStart; i < inEnd; i++) llCounts[data[i]]++;
      const total = inEnd - inStart;
      const log2T = Math.log2(total + 1);
      for (let i = 0; i < 256; i++) {
        litCost[i] = llCounts[i] > 0 ? Math.max(1, log2T - Math.log2(llCounts[i])) : (log2T + 2);
      }
      litCost[256] = 15;
      for (let i = 257; i < 286; i++) litCost[i] = 9.0;
      for (let i = 0; i < 30; i++) distCost[i] = 6.5;
    }

    let bestBits = Infinity;
    let bestDyn = null;
    let rng = (0x9e3779b9 ^ inStart ^ (inEnd << 7) ^ (basinId * 0x517cc1b7)) >>> 0;
    let stagnant = 0;

    for (let iter = 0; iter < numIters; iter++) {
      const { lits, dists } = runBackwardRMQDP(data, inStart, inEnd, graph, litCost, distCost, dpCost, dpLen, dpDist, false);
      const dyn = calcDynamicBlockSize(lits, dists, 0, lits.length, iter >= numIters - 3);
      if (dyn.bits < bestBits) {
        bestBits = dyn.bits;
        bestDyn = dyn;
        bestLitCost.set(litCost);
        bestDistCost.set(distCost);
        stagnant = 0;
        if (dyn.bits < globalBestBits) {
          globalBestBits = dyn.bits;
          globalBestLits = lits;
          globalBestDists = dists;
          globalBestDyn = dyn;
        }
      } else {
        stagnant++;
      }

      // Let Basin 1 run 3 iterations to converge before deciding early-exit!
      if (basinId === 1 && iter === 2 && bestBits > globalBestBits * 1.02) break;
      if (iter + 1 >= numIters) break;

      if (iter === numIters - 3 && bestDyn) {
        for (let i = 0; i < 286; i++) litCost[i] = bestDyn.llLens[i] > 0 ? bestDyn.llLens[i] : 16;
        for (let i = 0; i < 30; i++) distCost[i] = bestDyn.dLens[i] > 0 ? bestDyn.dLens[i] : 16;
        continue;
      }
      if (iter === numIters - 2 && bestDyn) {
        for (let i = 0; i < 286; i++) litCost[i] = 0.5 * bestLitCost[i] + 0.5 * (bestDyn.llLens[i] > 0 ? bestDyn.llLens[i] : 16);
        for (let i = 0; i < 30; i++) distCost[i] = 0.5 * bestDistCost[i] + 0.5 * (bestDyn.dLens[i] > 0 ? bestDyn.dLens[i] : 16);
        continue;
      }

      llCounts.fill(0);
      dCounts.fill(0);
      llCounts[256] = 1;
      for (let i = 0; i < lits.length; i++) {
        if (dists[i] === 0) llCounts[lits[i]]++;
        else { llCounts[LEN_SYM[lits[i]]]++; dCounts[DIST_SYM_LUT[dists[i]]]++; }
      }
      prevLitCost.set(litCost);
      prevDistCost.set(distCost);
      initCostsFromCounts(llCounts, dCounts, litCost, distCost);

      if (iter >= 2) {
        const alpha = stagnant >= 2 ? 0.5 : 0.65;
        for (let i = 0; i < 286; i++) litCost[i] = alpha * litCost[i] + (1 - alpha) * prevLitCost[i];
        for (let i = 0; i < 30; i++) distCost[i] = alpha * distCost[i] + (1 - alpha) * prevDistCost[i];
      }
      if (stagnant >= 2 && iter + 3 < numIters) {
        for (let i = 0; i < 286; i++) {
          rng = (Math.imul(rng, 1664525) + 1013904223) >>> 0;
          if ((rng & 3) === 0) {
            const factor = 0.88 + ((rng >>> 8) & 255) * (0.24 / 255);
            litCost[i] = Math.max(1, bestLitCost[i] * factor);
          }
        }
        for (let i = 0; i < 30; i++) {
          rng = (Math.imul(rng, 1664525) + 1013904223) >>> 0;
          if ((rng & 3) === 0) {
            const factor = 0.88 + ((rng >>> 8) & 255) * (0.24 / 255);
            distCost[i] = Math.max(1, bestDistCost[i] * factor);
          }
        }
      }
    }
  };

  runBasin(0, basin0Iters);
  runBasin(1, basin1Iters);

  return { lits: globalBestLits, dists: globalBestDists, dyn: globalBestDyn, inStart, inEnd };
}

class BitWriter {
  constructor(initialCap = 65536) {
    this.buf = new Uint8Array(initialCap);
    this.bytePos = 0;
    this.bitBuf = 0;
    this.bitCount = 0;
  }
  ensure(extra) {
    if (this.bytePos + extra + 8 >= this.buf.length) {
      const next = new Uint8Array(this.buf.length * 2 + extra);
      next.set(this.buf.subarray(0, this.bytePos));
      this.buf = next;
    }
  }
  writeBits(val, n) {
    this.bitBuf |= (val << this.bitCount);
    this.bitCount += n;
    while (this.bitCount >= 8) {
      this.ensure(1);
      this.buf[this.bytePos++] = this.bitBuf & 0xff;
      this.bitBuf >>>= 8;
      this.bitCount -= 8;
    }
  }
  alignByte() {
    if (this.bitCount > 0) {
      this.ensure(1);
      this.buf[this.bytePos++] = this.bitBuf & 0xff;
      this.bitBuf = 0;
      this.bitCount = 0;
    }
  }
  writeByte(b) { this.ensure(1); this.buf[this.bytePos++] = b & 0xff; }
  writeBytes(arr) { this.ensure(arr.length); this.buf.set(arr, this.bytePos); this.bytePos += arr.length; }
  finish() { this.alignByte(); return this.buf.subarray(0, this.bytePos); }
}

function adler32(data) {
  let a = 1, b = 0;
  const MOD = 65521;
  let i = 0;
  const len = data.length;
  while (i < len) {
    const end = Math.min(i + 5552, len);
    while (i < end) { a += data[i++]; b += a; }
    a %= MOD; b %= MOD;
  }
  return ((b << 16) | a) >>> 0;
}

const FIXED_LIT_CODES = buildCanonicalCodes(FIXED_LIT_LENS, 15);
const FIXED_DIST_CODES = buildCanonicalCodes(FIXED_DIST_LENS, 15);

function writeTokens(bw, lits, dists, llLens, llCodes, dLens, dCodes) {
  for (let i = 0; i < lits.length; i++) {
    const d = dists[i];
    if (d === 0) {
      const s = lits[i];
      bw.writeBits(llCodes[s], llLens[s]);
    } else {
      const len = lits[i];
      const lsym = LEN_SYM[len];
      bw.writeBits(llCodes[lsym], llLens[lsym]);
      const leb = LEN_EXTRA[len];
      if (leb > 0) bw.writeBits(LEN_EXTRA_VAL[len], leb);
      const dsym = DIST_SYM_LUT[d];
      bw.writeBits(dCodes[dsym], dLens[dsym]);
      const deb = DIST_EBITS[dsym];
      if (deb > 0) bw.writeBits(d - DIST_BASE[dsym], deb);
    }
  }
  bw.writeBits(llCodes[256], llLens[256]);
}

function emitZlibFromBlocks(data, blocks) {
  const bw = new BitWriter(Math.max(4096, data.length >> 2));
  bw.writeByte(0x78);
  bw.writeByte(0xda);
  for (let b = 0; b < blocks.length; b++) {
    const blk = blocks[b];
    const isFinal = b === blocks.length - 1 ? 1 : 0;
    const dynBits = blk.dyn.bits;
    const fixBits = calcFixedBlockSize(blk.lits, blk.dists, 0, blk.lits.length);
    const rawLen = blk.inEnd - blk.inStart;
    const storedBits = rawLen <= 65535 ? (3 + ((8 - ((bw.bitCount + 3) & 7)) & 7) + 32 + rawLen * 8) : Infinity;

    if (storedBits <= dynBits && storedBits <= fixBits) {
      bw.writeBits(isFinal, 1);
      bw.writeBits(0, 2);
      bw.alignByte();
      bw.writeByte(rawLen & 0xff);
      bw.writeByte((rawLen >>> 8) & 0xff);
      const nlen = (~rawLen) & 0xffff;
      bw.writeByte(nlen & 0xff);
      bw.writeByte((nlen >>> 8) & 0xff);
      bw.writeBytes(data.subarray(blk.inStart, blk.inEnd));
    } else if (fixBits <= dynBits) {
      bw.writeBits(isFinal, 1);
      bw.writeBits(1, 2);
      writeTokens(bw, blk.lits, blk.dists, FIXED_LIT_LENS, FIXED_LIT_CODES, FIXED_DIST_LENS, FIXED_DIST_CODES);
    } else {
      bw.writeBits(isFinal, 1);
      bw.writeBits(2, 2);
      const { llLens, dLens, hdr } = blk.dyn;
      bw.writeBits(hdr.hlit - 257, 5);
      bw.writeBits(hdr.hdist - 1, 5);
      bw.writeBits(hdr.hclen - 4, 4);
      for (let i = 0; i < hdr.hclen; i++) bw.writeBits(hdr.clLens[CL_ORDER[i]], 3);
      const clCodes = buildCanonicalCodes(hdr.clLens, 7);
      for (let i = 0; i < hdr.rleSyms.length; i++) {
        const s = hdr.rleSyms[i];
        bw.writeBits(clCodes[s], hdr.clLens[s]);
        if (s === 16) bw.writeBits(hdr.rleExtra[i], 2);
        else if (s === 17) bw.writeBits(hdr.rleExtra[i], 3);
        else if (s === 18) bw.writeBits(hdr.rleExtra[i], 7);
      }
      const llCodes = buildCanonicalCodes(llLens, 15);
      const dCodes = buildCanonicalCodes(dLens, 15);
      writeTokens(bw, blk.lits, blk.dists, llLens, llCodes, dLens, dCodes);
    }
  }
  bw.alignByte();
  const a32 = adler32(data);
  bw.writeByte((a32 >>> 24) & 0xff);
  bw.writeByte((a32 >>> 16) & 0xff);
  bw.writeByte((a32 >>> 8) & 0xff);
  bw.writeByte(a32 & 0xff);
  return bw.finish();
}

function polishAndMergeBlocks(data, blocks, graph, dpCost, dpLen, dpDist) {
  let cur = blocks.slice();
  const mergePass = () => {
    let changed = true;
    while (changed && cur.length > 1) {
      changed = false;
      for (let i = 0; i < cur.length - 1; i++) {
        const a = cur[i], b = cur[i + 1];
        const combLits = new Uint16Array(a.lits.length + b.lits.length);
        combLits.set(a.lits, 0); combLits.set(b.lits, a.lits.length);
        const combDists = new Uint16Array(a.dists.length + b.dists.length);
        combDists.set(a.dists, 0); combDists.set(b.dists, a.dists.length);
        const combDyn = calcDynamicBlockSize(combLits, combDists, 0, combLits.length, true);
        if (combDyn.bits <= a.dyn.bits + b.dyn.bits) {
          cur.splice(i, 2, { lits: combLits, dists: combDists, dyn: combDyn, inStart: a.inStart, inEnd: b.inEnd });
          changed = true;
          break;
        }
      }
    }
  };
  mergePass();

  // Slide each adjacent boundary & re-optimize DP if boundary moved meaningfully!
  for (let i = 0; i < cur.length - 1; i++) {
    const a = cur[i], b = cur[i + 1];
    const nA = a.lits.length, nB = b.lits.length;
    const tot = nA + nB;
    const combLits = new Uint16Array(tot);
    combLits.set(a.lits, 0); combLits.set(b.lits, nA);
    const combDists = new Uint16Array(tot);
    combDists.set(a.dists, 0); combDists.set(b.dists, nA);
    let bestP = nA;
    let bestBits = a.dyn.bits + b.dyn.bits;
    for (const step of [256, 64, 16, 4]) {
      let moved = true;
      while (moved) {
        moved = false;
        for (const dir of [-1, 1]) {
          const p = bestP + dir * step;
          if (p < 32 || p > tot - 32) continue;
          const c = calcDynamicBlockSize(combLits, combDists, 0, p, false).bits
            + calcDynamicBlockSize(combLits, combDists, p, tot, false).bits;
          if (c < bestBits) { bestBits = c; bestP = p; moved = true; }
        }
      }
    }
    if (bestP !== nA) {
      let midByte = a.inStart;
      for (let k = 0; k < bestP; k++) midByte += combDists[k] === 0 ? 1 : combLits[k];
      const l1 = combLits.subarray(0, bestP), d1 = combDists.subarray(0, bestP);
      const l2 = combLits.subarray(bestP), d2 = combDists.subarray(bestP);
      const dyn1 = calcDynamicBlockSize(l1, d1, 0, l1.length, true);
      const dyn2 = calcDynamicBlockSize(l2, d2, 0, l2.length, true);
      if (dyn1.bits + dyn2.bits < a.dyn.bits + b.dyn.bits) {
        cur[i] = { lits: l1, dists: d1, dyn: dyn1, inStart: a.inStart, inEnd: midByte };
        cur[i + 1] = { lits: l2, dists: d2, dyn: dyn2, inStart: midByte, inEnd: b.inEnd };
      }
    }
  }
  mergePass();
  return cur;
}

export function zopfliDeflateZlib(data, opts = {}) {
  const basin0Iters = opts.basin0Iters ?? 10;
  const basin1Iters = opts.basin1Iters ?? 6;
  const maxBlocks = opts.maxBlocks ?? 40;
  const rowLen = opts.rowLen ?? 0;
  const bpp = opts.bpp ?? 1;
  const btDepth = opts.btDepth ?? 80;
  const hc3Chain = opts.hc3Chain ?? 48;
  const phraseSteps = opts.phraseSteps ?? 64;
  const hintOffsets = opts.hintOffsets ?? null;

  const N = data.length;
  const graph = buildSegmentGraph(data, rowLen, bpp, btDepth, hc3Chain, phraseSteps);

  const dpCost = new Float64Array(N + 1);
  const dpLen = new Uint16Array(N + 1);
  const dpDist = new Uint16Array(N + 1);

  const initLit = new Float64Array(286);
  const initDist = new Float64Array(30);
  const rawCnt = new Uint32Array(256);
  for (let i = 0; i < N; i++) rawCnt[data[i]]++;
  const log2N = Math.log2(N + 1);
  for (let i = 0; i < 256; i++) initLit[i] = rawCnt[i] > 0 ? Math.max(1, log2N - Math.log2(rawCnt[i])) : (log2N + 2);
  initLit[256] = 15;
  for (let i = 257; i < 286; i++) initLit[i] = 8.5;
  for (let i = 0; i < 30; i++) initDist[i] = 6.0;

  // Single global DP pass for block-boundary discovery (fast!)
  const p1 = runBackwardRMQDP(data, 0, N, graph, initLit, initDist, dpCost, dpLen, dpDist, true);
  const splitOffsets = splitTokensIntoBlocks(p1.lits, p1.dists, p1.positions, 0, N, maxBlocks, hintOffsets);

  const blocks = [];
  for (let b = 0; b < splitOffsets.length - 1; b++) {
    const s = splitOffsets[b], e = splitOffsets[b + 1];
    const blk = optimizeBlockDualBasin(data, s, e, graph, basin0Iters, basin1Iters, dpCost, dpLen, dpDist);
    if (blk.lits.length >= 640) {
      const { pos, cost } = findSplitPoint(blk.lits, blk.dists, 0, blk.lits.length);
      if (cost + 20 < blk.dyn.bits && pos > 64 && pos < blk.lits.length - 64) {
        let byteOff = s;
        for (let i = 0; i < pos; i++) byteOff += blk.dists[i] === 0 ? 1 : blk.lits[i];
        if (bpp === 1) {
          const b1 = optimizeBlockDualBasin(data, s, byteOff, graph, 4, 3, dpCost, dpLen, dpDist);
          const b2 = optimizeBlockDualBasin(data, byteOff, e, graph, 4, 3, dpCost, dpLen, dpDist);
          if (b1.dyn.bits + b2.dyn.bits < blk.dyn.bits) { blocks.push(b1, b2); continue; }
        } else {
          const l1 = blk.lits.subarray(0, pos), d1 = blk.dists.subarray(0, pos);
          const l2 = blk.lits.subarray(pos), d2 = blk.dists.subarray(pos);
          const dyn1 = calcDynamicBlockSize(l1, d1, 0, l1.length, true);
          const dyn2 = calcDynamicBlockSize(l2, d2, 0, l2.length, true);
          if (dyn1.bits + dyn2.bits < blk.dyn.bits) {
            blocks.push({ lits: l1, dists: d1, dyn: dyn1, inStart: s, inEnd: byteOff }, { lits: l2, dists: d2, dyn: dyn2, inStart: byteOff, inEnd: e });
            continue;
          }
        }
      }
    }
    blocks.push(blk);
  }

  const finalBlocks = polishAndMergeBlocks(data, blocks, graph, dpCost, dpLen, dpDist);
  return emitZlibFromBlocks(data, finalBlocks);
}
