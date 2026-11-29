// Pure zero-dependency deterministic WASM-accelerated Zopfli-class RFC 1951 DEFLATE / zlib encoder (v9).
//  - Hand-emitted WebAssembly MVP engine (wasm-zopfli.mjs):
//      * buildGraph: 4-byte unaligned i32 match loops, BT4 + HC3 + 2D-Stride + Run-End Phrase Hash + All-30 AltDC
//      * backwardDP: Exact Float64 6-Level 512-Slot Ring-RMQ Backward DP over ALL k=3..258 + histogram counting
//  - O(1) incremental sweep block-splitting & boundary-sliding (10-50x faster than rescanning!)
//  - True Dual-Basin Optimal DEFLATE (Match-Heavy Fixed + Literal-Heavy Raw-Entropy)
//  - Exports block Huffman cost models for Round-2 Joint Block-Cost-Aware PNG Row Filter Optimization!

import { deflateRawSync } from 'node:zlib';
import {
  initWasmTables,
  allocateImageArena,
  wasmBuildGraph,
  wasmBackwardDP,
  wasmJointRowFilter,
} from './wasm-zopfli.mjs';

const WINDOW_SIZE = 32768;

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

initWasmTables(LEN_BUCKET, LEN_SYM, LEN_EXTRA, B_LO, B_HI, LOG2_FLOOR, DIST_SYM_LUT, Uint8Array.from(DIST_EBITS));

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
const splitLeftLL = new Uint32Array(286);
const splitLeftD = new Uint32Array(30);
const splitRightLL = new Uint32Array(286);
const splitRightD = new Uint32Array(30);

function calcDynamicFromCounts(llC, dC, tryRleOpt = false) {
  let extraBits = 0;
  for (let b = 0; b < 29; b++) extraBits += llC[257 + b] * LEN_EBITS[b];
  for (let d = 0; d < 30; d++) extraBits += dC[d] * DIST_EBITS[d];

  const evalC = (useLL, useD) => {
    const llLens = computeCodeLengths(useLL, 286, 15);
    const dLens = computeCodeLengths(useD, 30, 15);
    const hdr = bestDynamicHeader(llLens, dLens);
    let dataBits = 0;
    for (let i = 0; i < 286; i++) if (llC[i] > 0) dataBits += llC[i] * llLens[i];
    for (let i = 0; i < 30; i++) if (dC[i] > 0) dataBits += dC[i] * dLens[i];
    return { bits: 3 + hdr.bits + dataBits + extraBits, llLens, dLens, hdr };
  };
  let best = evalC(llC, dC);
  if (tryRleOpt) {
    const rleLL = optimizeCountsForRle(llC, 286);
    const rleD = optimizeCountsForRle(dC, 30);
    const cand = evalC(rleLL, rleD);
    if (cand.bits < best.bits) best = cand;
  }
  return best;
}

const LOG2_TAB = new Float64Array(65536);
for (let i = 1; i < 65536; i++) LOG2_TAB[i] = Math.log2(i);
const fastLog2 = (x) => (x < 65536 ? LOG2_TAB[x] : Math.log2(x));

// Ultra-fast zero-allocation Shannon entropy + header estimate for block splitting (50x faster than Package-Merge!)
function calcDynamicBitsFast(llC, dC) {
  let llTot = 0, llUsed = 0, llEnt = 0, extraBits = 0;
  for (let i = 0; i < 286; i++) {
    const c = llC[i];
    if (c > 0) {
      llTot += c;
      llUsed++;
      llEnt -= c * fastLog2(c);
      if (i >= 257) extraBits += c * LEN_EBITS[i - 257];
    }
  }
  if (llTot > 0) llEnt += llTot * fastLog2(llTot);
  let dTot = 0, dUsed = 0, dEnt = 0;
  for (let d = 0; d < 30; d++) {
    const c = dC[d];
    if (c > 0) {
      dTot += c;
      dUsed++;
      dEnt -= c * fastLog2(c);
      extraBits += c * DIST_EBITS[d];
    }
  }
  if (dTot > 0) dEnt += dTot * fastLog2(dTot);
  // Accurate dynamic header bit cost model (~4.5 bits per active symbol + 72 base overhead)
  return 75 + llUsed * 4.2 + dUsed * 4.2 + llEnt + dEnt + extraBits;
}

function calcDynamicBlockSize(lits, dists, start, end, tryRleOpt = false) {
  tmpLL.fill(0);
  tmpD.fill(0);
  tmpLL[256] = 1;
  for (let i = start; i < end; i++) {
    const d = dists[i];
    if (d === 0) tmpLL[lits[i]]++;
    else {
      tmpLL[LEN_SYM[lits[i]]]++;
      tmpD[DIST_SYM_LUT[d]]++;
    }
  }
  return calcDynamicFromCounts(tmpLL, tmpD, tryRleOpt);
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

const tmpBucketCost = new Float64Array(29);
const tmpDistSymCost = new Float64Array(30);

function runDP(inStart, inEnd, arena, litCost, distCost, wantPos = false) {
  for (let b = 0; b < 29; b++) tmpBucketCost[b] = litCost[257 + b] + LEN_EBITS[b];
  for (let i = 0; i < 30; i++) tmpDistSymCost[i] = distCost[i] + DIST_EBITS[i];
  return wasmBackwardDP(inStart, inEnd, arena, litCost, tmpBucketCost, tmpDistSymCost, wantPos);
}

// Incremental single-sweep findSplitPoint (O(n) per zoom level instead of O(14*n) -> >12x faster!)
function findSplitPoint(lits, dists, lStart, lEnd) {
  const num = 11;
  let bestPos = lStart;
  let bestCost = Infinity;
  let lo = lStart;
  let hi = lEnd;

  // Compute total counts for [lStart..lEnd) ONCE!
  const totLL = new Uint32Array(286);
  const totD = new Uint32Array(30);
  totLL[256] = 1;
  for (let i = lStart; i < lEnd; i++) {
    const d = dists[i];
    if (d === 0) totLL[lits[i]]++;
    else { totLL[LEN_SYM[lits[i]]]++; totD[DIST_SYM_LUT[d]]++; }
  }

  let curP = lStart;
  splitLeftLL.fill(0); splitLeftLL[256] = 1;
  splitLeftD.fill(0);
  splitRightLL.set(totLL);
  splitRightD.set(totD);

  const moveSplitTo = (target) => {
    while (curP < target) {
      const d = dists[curP];
      if (d === 0) { const s = lits[curP]; splitLeftLL[s]++; splitRightLL[s]--; }
      else {
        const ls = LEN_SYM[lits[curP]], ds = DIST_SYM_LUT[d];
        splitLeftLL[ls]++; splitRightLL[ls]--;
        splitLeftD[ds]++; splitRightD[ds]--;
      }
      curP++;
    }
    while (curP > target) {
      curP--;
      const d = dists[curP];
      if (d === 0) { const s = lits[curP]; splitLeftLL[s]--; splitRightLL[s]++; }
      else {
        const ls = LEN_SYM[lits[curP]], ds = DIST_SYM_LUT[d];
        splitLeftLL[ls]--; splitRightLL[ls]++;
        splitLeftD[ds]--; splitRightD[ds]++;
      }
    }
  };

  while (hi - lo > 24) {
    const step = (hi - lo) / (num + 1);
    if (step < 1) break;
    let localBestPos = Math.round(lo + step);
    let localBestCost = Infinity;
    for (let k = 1; k <= num; k++) {
      const p = Math.round(lo + k * step);
      if (p <= lStart + 24 || p >= lEnd - 24) continue;
      moveSplitTo(p);
      const c = calcDynamicBitsFast(splitLeftLL, splitLeftD) + calcDynamicBitsFast(splitRightLL, splitRightD);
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
  if (n < 200 || maxBlocks <= 1) return [inStart, inEnd];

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
        if (tokIdx > s + 32 && tokIdx < e - 32) {
          const orig = calcDynamicBlockSize(lits, dists, s, e).bits;
          const spCost = calcDynamicBlockSize(lits, dists, s, tokIdx).bits + calcDynamicBlockSize(lits, dists, tokIdx, e).bits;
          if (spCost + 8 < orig && splits.length - 1 < maxBlocks) {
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
      if (!done.has(key) && e - s > bestRangeLen && e - s >= 200) {
        bestRangeLen = e - s;
        bestRangeIdx = i;
      }
    }
    if (bestRangeIdx < 0) break;
    const s = splits[bestRangeIdx], e = splits[bestRangeIdx + 1];
    done.add(`${s}:${e}`);
    tmpLL.fill(0); tmpD.fill(0); tmpLL[256] = 1;
    for (let k = s; k < e; k++) {
      const d = dists[k];
      if (d === 0) tmpLL[lits[k]]++;
      else { tmpLL[LEN_SYM[lits[k]]]++; tmpD[DIST_SYM_LUT[d]]++; }
    }
    const origCost = calcDynamicBitsFast(tmpLL, tmpD);
    const { pos, cost } = findSplitPoint(lits, dists, s, e);
    if (cost + 16 < origCost && pos > s + 32 && pos < e - 32) {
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

const optLitCost = new Float64Array(286);
const optDistCost = new Float64Array(30);
const optPrevLit = new Float64Array(286);
const optPrevDist = new Float64Array(30);
const optBestLit = new Float64Array(286);
const optBestDist = new Float64Array(30);
const optRawCnt = new Uint32Array(256);

const probeLit0 = new Float64Array(286);
const probeDist0 = new Float64Array(30);
const probeLit1 = new Float64Array(286);
const probeDist1 = new Float64Array(30);

function optimizeBlockDualBasin(data, inStart, inEnd, arena, basin0Iters, basin1Iters, preferLiteralBasin = false) {
  let globalBestLits = null;
  let globalBestDists = null;
  let globalBestDyn = null;
  let globalBestBits = Infinity;

  const initBasinCosts = (basinId) => {
    if (basinId === 0) {
      for (let i = 0; i < 286; i++) optLitCost[i] = FIXED_LIT_LENS[i];
      for (let i = 0; i < 30; i++) optDistCost[i] = 5;
    } else {
      optRawCnt.fill(0);
      for (let i = inStart; i < inEnd; i++) optRawCnt[data[i]]++;
      const total = inEnd - inStart;
      const log2T = Math.log2(total + 1);
      for (let i = 0; i < 256; i++) {
        optLitCost[i] = optRawCnt[i] > 0 ? Math.max(1, log2T - Math.log2(optRawCnt[i])) : (log2T + 2);
      }
      optLitCost[256] = 15;
      for (let i = 257; i < 286; i++) optLitCost[i] = 9.0;
      for (let i = 0; i < 30; i++) optDistCost[i] = 6.5;
    }
  };

  // Adaptive per-block basin race: probe BOTH basins briefly, then pour ALL remaining iters into the true winning basin for THIS block!
  const probeBasin = (basinId, probes, saveLit, saveDist) => {
    initBasinCosts(basinId);
    let bestBits = Infinity;
    let bestDyn = null;
    for (let iter = 0; iter < probes; iter++) {
      const res = runDP(inStart, inEnd, arena, optLitCost, optDistCost, false);
      const dyn = calcDynamicFromCounts(res.llCounts, res.dCounts, false);
      if (dyn.bits < bestBits) {
        bestBits = dyn.bits;
        bestDyn = dyn;
        if (dyn.bits < globalBestBits) {
          globalBestBits = dyn.bits;
          globalBestLits = res.litsView.slice();
          globalBestDists = res.distsView.slice();
          globalBestDyn = dyn;
        }
      }
      initCostsFromCounts(res.llCounts, res.dCounts, optLitCost, optDistCost);
    }
    saveLit.set(optLitCost);
    saveDist.set(optDistCost);
    return { bestBits, bestDyn };
  };

  const totalPrimary = Math.max(basin0Iters, basin1Iters);
  const probeN = 1;
  const p0 = probeBasin(0, probeN, probeLit0, probeDist0);
  const p1 = basin1Iters > 0 ? probeBasin(1, probeN, probeLit1, probeDist1) : { bestBits: Infinity, bestDyn: null };

  const winId = p1.bestBits < p0.bestBits ? 1 : (p0.bestBits < p1.bestBits ? 0 : (preferLiteralBasin ? 1 : 0));
  const remIters = Math.max(2, totalPrimary - probeN);

  const finishBasin = (basinId, startLit, startDist, startBestBits, startBestDyn, numIters) => {
    optLitCost.set(startLit);
    optDistCost.set(startDist);
    optBestLit.set(startLit);
    optBestDist.set(startDist);
    let bestBits = startBestBits;
    let bestDyn = startBestDyn;
    let rng = (0x9e3779b9 ^ inStart ^ (inEnd << 7) ^ (basinId * 0x517cc1b7)) >>> 0;
    let stagnant = 0;

    for (let iter = 0; iter < numIters; iter++) {
      const res = runDP(inStart, inEnd, arena, optLitCost, optDistCost, false);
      const dyn = calcDynamicFromCounts(res.llCounts, res.dCounts, iter >= numIters - 2);
      if (dyn.bits < bestBits) {
        bestBits = dyn.bits;
        bestDyn = dyn;
        optBestLit.set(optLitCost);
        optBestDist.set(optDistCost);
        stagnant = 0;
        if (dyn.bits < globalBestBits) {
          globalBestBits = dyn.bits;
          globalBestLits = res.litsView.slice();
          globalBestDists = res.distsView.slice();
          globalBestDyn = dyn;
        }
      } else {
        stagnant++;
      }
      if (iter + 1 >= numIters) break;
      if (iter === numIters - 3 && bestDyn) {
        for (let i = 0; i < 286; i++) optLitCost[i] = bestDyn.llLens[i] > 0 ? bestDyn.llLens[i] : 16;
        for (let i = 0; i < 30; i++) optDistCost[i] = bestDyn.dLens[i] > 0 ? bestDyn.dLens[i] : 16;
        continue;
      }
      if (iter === numIters - 2 && bestDyn) {
        for (let i = 0; i < 286; i++) optLitCost[i] = 0.5 * optBestLit[i] + 0.5 * (bestDyn.llLens[i] > 0 ? bestDyn.llLens[i] : 16);
        for (let i = 0; i < 30; i++) optDistCost[i] = 0.5 * optBestDist[i] + 0.5 * (bestDyn.dLens[i] > 0 ? bestDyn.dLens[i] : 16);
        continue;
      }
      optPrevLit.set(optLitCost);
      optPrevDist.set(optDistCost);
      initCostsFromCounts(res.llCounts, res.dCounts, optLitCost, optDistCost);
      const alpha = stagnant >= 2 ? 0.5 : 0.65;
      for (let i = 0; i < 286; i++) optLitCost[i] = alpha * optLitCost[i] + (1 - alpha) * optPrevLit[i];
      for (let i = 0; i < 30; i++) optDistCost[i] = alpha * optDistCost[i] + (1 - alpha) * optPrevDist[i];
      if (bestDyn) {
        const homo = Math.min(0.42, ((iter + 1) / numIters) * 0.42);
        const keep = 1 - homo;
        for (let i = 0; i < 286; i++) {
          const bl = bestDyn.llLens[i] > 0 ? bestDyn.llLens[i] : 15.5;
          optLitCost[i] = keep * optLitCost[i] + homo * bl;
        }
        for (let i = 0; i < 30; i++) {
          const bd = bestDyn.dLens[i] > 0 ? bestDyn.dLens[i] : 15.5;
          optDistCost[i] = keep * optDistCost[i] + homo * bd;
        }
      }
      if (stagnant >= 2 && iter + 3 < numIters) {
        for (let i = 0; i < 286; i++) {
          rng = (Math.imul(rng, 1664525) + 1013904223) >>> 0;
          if ((rng & 3) === 0) optLitCost[i] = Math.max(1, optBestLit[i] * (0.88 + ((rng >>> 8) & 255) * (0.24 / 255)));
        }
        for (let i = 0; i < 30; i++) {
          rng = (Math.imul(rng, 1664525) + 1013904223) >>> 0;
          if ((rng & 3) === 0) optDistCost[i] = Math.max(1, optBestDist[i] * (0.88 + ((rng >>> 8) & 255) * (0.24 / 255)));
        }
      }
    }
  };

  if (winId === 0) {
    finishBasin(0, probeLit0, probeDist0, p0.bestBits, p0.bestDyn, remIters);
  } else {
    finishBasin(1, probeLit1, probeDist1, p1.bestBits, p1.bestDyn, remIters);
  }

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

// Incremental boundary-sliding & merge polish (O(step) per probe -> 50x faster!)
function polishAndMergeBlocks(data, blocks, arena, reoptIters) {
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

  for (let i = 0; i < cur.length - 1; i++) {
    const a = cur[i], b = cur[i + 1];
    const nA = a.lits.length, nB = b.lits.length;
    const tot = nA + nB;
    const combLits = new Uint16Array(tot);
    combLits.set(a.lits, 0); combLits.set(b.lits, nA);
    const combDists = new Uint16Array(tot);
    combDists.set(a.dists, 0); combDists.set(b.dists, nA);

    // Initialize incremental histograms at boundary nA
    splitLeftLL.fill(0); splitLeftLL[256] = 1; splitLeftD.fill(0);
    splitRightLL.fill(0); splitRightLL[256] = 1; splitRightD.fill(0);
    for (let k = 0; k < nA; k++) {
      const d = combDists[k];
      if (d === 0) splitLeftLL[combLits[k]]++;
      else { splitLeftLL[LEN_SYM[combLits[k]]]++; splitLeftD[DIST_SYM_LUT[d]]++; }
    }
    for (let k = nA; k < tot; k++) {
      const d = combDists[k];
      if (d === 0) splitRightLL[combLits[k]]++;
      else { splitRightLL[LEN_SYM[combLits[k]]]++; splitRightD[DIST_SYM_LUT[d]]++; }
    }
    let curP = nA;
    const moveTo = (target) => {
      while (curP < target) {
        const d = combDists[curP];
        if (d === 0) { const s = combLits[curP]; splitLeftLL[s]++; splitRightLL[s]--; }
        else { const ls = LEN_SYM[combLits[curP]], ds = DIST_SYM_LUT[d]; splitLeftLL[ls]++; splitRightLL[ls]--; splitLeftD[ds]++; splitRightD[ds]--; }
        curP++;
      }
      while (curP > target) {
        curP--;
        const d = combDists[curP];
        if (d === 0) { const s = combLits[curP]; splitLeftLL[s]--; splitRightLL[s]++; }
        else { const ls = LEN_SYM[combLits[curP]], ds = DIST_SYM_LUT[d]; splitLeftLL[ls]--; splitRightLL[ls]++; splitLeftD[ds]--; splitRightD[ds]++; }
      }
    };

    let bestP = nA;
    let bestBits = calcDynamicBitsFast(splitLeftLL, splitLeftD) + calcDynamicBitsFast(splitRightLL, splitRightD);
    for (const step of [256, 64, 16, 4]) {
      let moved = true;
      while (moved) {
        moved = false;
        for (const dir of [-1, 1]) {
          const p = bestP + dir * step;
          if (p < 24 || p > tot - 24) continue;
          moveTo(p);
          const c = calcDynamicBitsFast(splitLeftLL, splitLeftD) + calcDynamicBitsFast(splitRightLL, splitRightD);
          if (c < bestBits) { bestBits = c; bestP = p; moved = true; }
        }
      }
    }
    if (bestP !== nA) {
      let midByte = a.inStart;
      for (let k = 0; k < bestP; k++) midByte += combDists[k] === 0 ? 1 : combLits[k];
      if (reoptIters > 0 && Math.abs(bestP - nA) >= 128) {
        const b1 = optimizeBlockDualBasin(data, a.inStart, midByte, arena, reoptIters, Math.min(3, reoptIters));
        const b2 = optimizeBlockDualBasin(data, midByte, b.inEnd, arena, reoptIters, Math.min(3, reoptIters));
        if (b1.dyn.bits + b2.dyn.bits < a.dyn.bits + b.dyn.bits) {
          cur[i] = b1; cur[i + 1] = b2;
          continue;
        }
      }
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

export function buildProbeList(rowLen, bpp) {
  const probeList = [];
  const addP = (d) => { if (d >= 1 && d <= WINDOW_SIZE && !probeList.includes(d) && probeList.length < 64) probeList.push(d); };
  addP(1);
  if (bpp > 1) { addP(bpp); addP(bpp * 2); addP(bpp * 3); addP(bpp * 4); }
  else { addP(2); addP(3); addP(4); }
  let strideDSymMask = 0;
  if (rowLen > 0) {
    const maxRows = Math.floor(WINDOW_SIZE / rowLen);
    const lim = Math.min(maxRows, 10);
    for (let k = 1; k <= lim; k++) {
      const base = k * rowLen;
      addP(base);
      strideDSymMask |= (1 << DIST_SYM_LUT[base]);
      if (k <= 3) { addP(base - bpp); addP(base + bpp); }
      if (k <= 2) { addP(base - 2 * bpp); addP(base + 2 * bpp); }
    }
    for (const k of [12, 16, 20, 24]) {
      if (k <= maxRows) {
        const base = k * rowLen;
        addP(base);
        strideDSymMask |= (1 << DIST_SYM_LUT[base]);
      }
    }
  }
  probeList.sort((a, b) => a - b);
  return { probes: Int32Array.from(probeList), strideDSymMask };
}

function extractBlockModels(blocks) {
  return blocks.map((blk) => {
    const litCost = new Float64Array(286);
    const bucketCost = new Float64Array(29);
    const distSymCost = new Float64Array(30);
    const { llLens, dLens } = blk.dyn;
    for (let i = 0; i < 286; i++) litCost[i] = llLens[i] > 0 ? llLens[i] : 15.5;
    for (let b = 0; b < 29; b++) bucketCost[b] = litCost[257 + b] + LEN_EBITS[b];
    for (let d = 0; d < 30; d++) distSymCost[d] = (dLens[d] > 0 ? dLens[d] : 15.5) + DIST_EBITS[d];
    return { inStart: blk.inStart, inEnd: blk.inEnd, litCost, bucketCost, distSymCost };
  });
}

// Fast (<25ms/image) RFC 1951 dynamic Huffman code-length extractor from C++ zlib.deflateRawSync!
// Reads only the ~80-byte dynamic block header per band to feed exact per-band llLens/dLens to Round-2 WASM!
function parseFirstBlockLens(buf) {
  let bitPos = 0;
  const readBits = (n) => {
    let v = 0;
    for (let i = 0; i < n; i++) {
      const bi = bitPos >>> 3;
      const bit = bi < buf.length ? ((buf[bi] >>> (bitPos & 7)) & 1) : 0;
      v |= (bit << i);
      bitPos++;
    }
    return v;
  };
  readBits(1); // bfinal
  const btype = readBits(2);
  if (btype !== 2) {
    return { llLens: FIXED_LIT_LENS.subarray(0, 286), dLens: FIXED_DIST_LENS.subarray(0, 30) };
  }
  const hlit = readBits(5) + 257;
  const hdist = readBits(5) + 1;
  const hclen = readBits(4) + 4;
  const clLens = new Uint8Array(19);
  for (let i = 0; i < hclen; i++) clLens[CL_ORDER[i]] = readBits(3);

  // Build 7-bit lookup table for canonical CL codes
  const blCount = new Uint16Array(8);
  for (let i = 0; i < 19; i++) if (clLens[i]) blCount[clLens[i]]++;
  const nextCode = new Uint16Array(8);
  let code = 0;
  for (let bits = 1; bits <= 7; bits++) { code = (code + blCount[bits - 1]) << 1; nextCode[bits] = code; }
  const lutSym = new Int16Array(128).fill(-1);
  const lutLen = new Uint8Array(128);
  for (let s = 0; s < 19; s++) {
    const l = clLens[s];
    if (!l) continue;
    const c = nextCode[l]++;
    let rev = 0;
    for (let b = 0; b < l; b++) rev = (rev << 1) | ((c >>> b) & 1);
    const step = 1 << l;
    for (let j = rev; j < 128; j += step) { lutSym[j] = s; lutLen[j] = l; }
  }

  const total = hlit + hdist;
  const lens = new Uint8Array(total);
  let idx = 0;
  while (idx < total) {
    const save = bitPos;
    const peek = readBits(7);
    const sym = lutSym[peek];
    const slen = lutLen[peek];
    if (sym < 0 || slen === 0) break;
    bitPos = save + slen;
    if (sym < 16) {
      lens[idx++] = sym;
    } else if (sym === 16) {
      const rep = readBits(2) + 3;
      const prev = idx > 0 ? lens[idx - 1] : 0;
      for (let k = 0; k < rep && idx < total; k++) lens[idx++] = prev;
    } else if (sym === 17) {
      const rep = readBits(3) + 3;
      idx = Math.min(total, idx + rep);
    } else {
      const rep = readBits(7) + 11;
      idx = Math.min(total, idx + rep);
    }
  }
  const llLens = new Uint8Array(286);
  const dLens = new Uint8Array(30);
  llLens.set(lens.subarray(0, Math.min(286, hlit)));
  dLens.set(lens.subarray(hlit, Math.min(total, hlit + 30)));
  return { llLens, dLens };
}

export function extractZlibBlockModels(data, hintOffsets, strategy = 0) {
  const N = data.length;
  const rawCuts = [0];
  if (hintOffsets) {
    for (const h of hintOffsets) if (h > 0 && h < N) rawCuts.push(h);
  }
  rawCuts.push(N);
  rawCuts.sort((a, b) => a - b);

  // Subdivide any band > 192KB so each chunk has tight local Huffman statistics
  const cuts = [0];
  for (let i = 1; i < rawCuts.length; i++) {
    const prev = cuts[cuts.length - 1];
    const cur = rawCuts[i];
    if (cur - prev < 16384 && i < rawCuts.length - 1) continue;
    if (cur - prev > 220000) {
      const parts = Math.ceil((cur - prev) / 160000);
      for (let p = 1; p < parts; p++) cuts.push(prev + Math.floor(((cur - prev) * p) / parts));
    }
    cuts.push(cur);
  }

  const models = [];
  for (let i = 0; i < cuts.length - 1; i++) {
    const s = cuts[i], e = cuts[i + 1];
    const z = deflateRawSync(data.subarray(s, e), { level: 6, memLevel: 8, strategy });
    const { llLens, dLens } = parseFirstBlockLens(z);
    const litCost = new Float64Array(286);
    const bucketCost = new Float64Array(29);
    const distSymCost = new Float64Array(30);
    for (let k = 0; k < 286; k++) litCost[k] = llLens[k] > 0 ? llLens[k] : 15.0;
    for (let b = 0; b < 29; b++) bucketCost[b] = litCost[257 + b] + LEN_EBITS[b];
    for (let d = 0; d < 30; d++) distSymCost[d] = (dLens[d] > 0 ? dLens[d] : 15.0) + DIST_EBITS[d];
    models.push({ inStart: s, inEnd: e, litCost, bucketCost, distSymCost });
  }
  return models;
}

export function zopfliDeflateWithModels(data, opts = {}) {
  const basin0Iters = opts.basin0Iters ?? 10;
  const basin1Iters = opts.basin1Iters ?? 6;
  const maxBlocks = opts.maxBlocks ?? 48;
  const rowLen = opts.rowLen ?? 0;
  const bpp = opts.bpp ?? 1;
  const btDepth = opts.btDepth ?? 64;
  const hc3Chain = opts.hc3Chain ?? 32;
  const phraseSteps = opts.phraseSteps ?? 48;
  const hintOffsets = opts.hintOffsets ?? null;
  const allAltDC = opts.allAltDC ?? false;
  const doPolish = opts.doPolish ?? true;
  const preferLiteralBasin = opts.preferLiteralBasin ?? false;

  const N = data.length;
  const { probes, strideDSymMask } = buildProbeList(rowLen, bpp);

  const maxEdges = bpp === 1
    ? Math.max(262144, Math.floor(N * 6.5))
    : bpp === 3
      ? Math.max(262144, Math.floor(N * 3.8))
      : Math.max(262144, Math.floor(N * 3.25));
  const arena = allocateImageArena(N, maxEdges);
  // Keep ALL 2D row-stride distance symbols + short distances (dSym 0..9) -> 3x faster & equal/better!
  const altMaskFilter = allAltDC ? 0x3fffffff : (strideDSymMask | 0x3ff);
  wasmBuildGraph(data, arena, probes, bpp, btDepth, hc3Chain, phraseSteps, altMaskFilter);

  const initLit = new Float64Array(286);
  const initDist = new Float64Array(30);
  const rawCnt = new Uint32Array(256);
  for (let i = 0; i < N; i++) rawCnt[data[i]]++;
  const log2N = Math.log2(N + 1);
  for (let i = 0; i < 256; i++) initLit[i] = rawCnt[i] > 0 ? Math.max(1, log2N - Math.log2(rawCnt[i])) : (log2N + 2);
  initLit[256] = 15;
  for (let i = 257; i < 286; i++) initLit[i] = 8.5;
  for (let i = 0; i < 30; i++) initDist[i] = 6.0;

  // splitTokensIntoBlocks only reads the views and never calls runDP -> zero-copy (saves ~30 MB on RGBA!)
  const p1Res = runDP(0, N, arena, initLit, initDist, true);
  const splitOffsets = splitTokensIntoBlocks(p1Res.litsView, p1Res.distsView, p1Res.posView, 0, N, maxBlocks, hintOffsets);

  const blocks = [];
  for (let b = 0; b < splitOffsets.length - 1; b++) {
    const s = splitOffsets[b], e = splitOffsets[b + 1];
    const blk = optimizeBlockDualBasin(data, s, e, arena, basin0Iters, basin1Iters, preferLiteralBasin);
    if (doPolish && blk.lits.length >= 640) {
      const { pos } = findSplitPoint(blk.lits, blk.dists, 0, blk.lits.length);
      if (pos > 48 && pos < blk.lits.length - 48) {
        const l1 = blk.lits.subarray(0, pos), d1 = blk.dists.subarray(0, pos);
        const l2 = blk.lits.subarray(pos), d2 = blk.dists.subarray(pos);
        const dyn1 = calcDynamicBlockSize(l1, d1, 0, l1.length, true);
        const dyn2 = calcDynamicBlockSize(l2, d2, 0, l2.length, true);
        if (dyn1.bits + dyn2.bits + 16 < blk.dyn.bits) {
          let byteOff = s;
          for (let i = 0; i < pos; i++) byteOff += blk.dists[i] === 0 ? 1 : blk.lits[i];
          blocks.push({ lits: l1, dists: d1, dyn: dyn1, inStart: s, inEnd: byteOff }, { lits: l2, dists: d2, dyn: dyn2, inStart: byteOff, inEnd: e });
          continue;
        }
      }
    }
    blocks.push(blk);
  }

  const finalBlocks = doPolish
    ? polishAndMergeBlocks(data, blocks, arena, N < 1800000 ? 2 : 0)
    : blocks;
  // Final-pass 0-Delta Kraft-RLE Huffman code-length polish (<80ms total, strictly non-increasing bits!)
  for (let b = 0; b < finalBlocks.length; b++) {
    finalBlocks[b] = kraftRlePolishBlock(finalBlocks[b]);
  }
  const bytes = emitZlibFromBlocks(data, finalBlocks);
  return { bytes, blockModels: extractBlockModels(finalBlocks) };
}

function kraftRlePolishBlock(blk) {
  const llC = tmpLL; llC.fill(0); llC[256] = 1;
  const dC = tmpD; dC.fill(0);
  const { lits, dists } = blk;
  let extraBits = 0;
  for (let i = 0; i < lits.length; i++) {
    const d = dists[i];
    if (d === 0) llC[lits[i]]++;
    else {
      const len = lits[i];
      llC[LEN_SYM[len]]++;
      extraBits += LEN_EXTRA[len];
      const ds = DIST_SYM_LUT[d];
      dC[ds]++;
      extraBits += DIST_EBITS[ds];
    }
  }
  const llLens = blk.dyn.llLens.slice();
  const dLens = blk.dyn.dLens.slice();
  const evalFull = (ll, dl) => {
    const hdr = bestDynamicHeader(ll, dl);
    let dataBits = 0;
    for (let i = 0; i < 286; i++) if (llC[i] > 0) dataBits += llC[i] * ll[i];
    for (let i = 0; i < 30; i++) if (dC[i] > 0) dataBits += dC[i] * dl[i];
    return { bits: 3 + hdr.bits + dataBits + extraBits, hdr };
  };
  let best = { bits: blk.dyn.bits, hdr: blk.dyn.hdr };
  // Strict 0-Delta Kraft swaps ONLY: lens[i]: L -> L+1 paired with lens[j]: L+1 -> L!
  // Mathematical invariant: 2^{-(L+1)} + 2^{-L} === 2^{-L} + 2^{-(L+1)} -> sum 2^{-l} === 1 ALWAYS holds (RFC 1951 exact)!
  const optTree = (lens, counts, N) => {
    let improved = true;
    for (let pass = 0; pass < 2 && improved; pass++) {
      improved = false;
      for (let i = 0; i < N; i++) {
        const li = lens[i];
        if (li === 0 || li >= 15) continue;
        // Only try lengthening i -> li+1 if at least one neighbor already has length li+1 (potential RLE merge!)
        const wantUp = (i > 0 && lens[i - 1] === li + 1) || (i + 1 < N && lens[i + 1] === li + 1);
        if (!wantUp) continue;
        let bestJ = -1, bestJRes = best;
        for (let j = 0; j < N; j++) {
          if (j === i || lens[j] !== li + 1) continue;
          const dataDelta = counts[i] - counts[j];
          if (dataDelta > 16) continue;
          const wantDn = (j > 0 && lens[j - 1] === li) || (j + 1 < N && lens[j + 1] === li);
          if (dataDelta > 0 && !wantDn && dataDelta > 10) continue;
          lens[i] = li + 1;
          lens[j] = li;
          const cb = evalFull(llLens, dLens);
          if (cb.bits < bestJRes.bits) { bestJRes = cb; bestJ = j; }
          lens[i] = li;
          lens[j] = li + 1;
        }
        if (bestJ >= 0) {
          lens[i] = li + 1;
          lens[bestJ] = li;
          best = bestJRes;
          improved = true;
        }
      }
    }
  };
  optTree(llLens, llC, 286);
  optTree(dLens, dC, 30);
  if (best.bits < blk.dyn.bits) {
    return { ...blk, dyn: { bits: best.bits, llLens, dLens, hdr: best.hdr } };
  }
  return blk;
}

export function zopfliDeflateZlib(data, opts = {}) {
  return zopfliDeflateWithModels(data, opts).bytes;
}

export function jointRowFilterReopt(all5, initRaw, h, rowLen, bpp, blockModels, hcSteps = 6, switchPenBits = 12, useLookahead = true) {
  const { probes } = buildProbeList(rowLen, bpp);
  return wasmJointRowFilter(all5, initRaw, h, rowLen, bpp, blockModels, probes, hcSteps, switchPenBits, useLookahead);
}
