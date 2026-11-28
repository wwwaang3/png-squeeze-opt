import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { deflateRawSync, deflateSync, inflateSync, constants as zc } from 'node:zlib';
import { zopfliDeflateWithModels, extractZlibBlockModels, jointRowFilterReopt } from './zopfli.mjs';

const PNG_SIG = Uint8Array.of(137, 80, 78, 71, 13, 10, 26, 10);

const CRC_TABLE = new Uint32Array(256);
for (let n = 0; n < 256; n++) {
  let c = n;
  for (let k = 0; k < 8; k++) c = (c & 1) ? (0xedb88320 ^ (c >>> 1)) : (c >>> 1);
  CRC_TABLE[n] = c >>> 0;
}

function crc32(buf: Uint8Array, start = 0, end = buf.length): number {
  let c = 0xffffffff;
  for (let i = start; i < end; i++) c = CRC_TABLE[(c ^ buf[i]) & 0xff] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}

function makeChunk(type: string, data: Uint8Array): Uint8Array {
  const out = new Uint8Array(12 + data.length);
  const dv = new DataView(out.buffer);
  dv.setUint32(0, data.length, false);
  out[4] = type.charCodeAt(0);
  out[5] = type.charCodeAt(1);
  out[6] = type.charCodeAt(2);
  out[7] = type.charCodeAt(3);
  out.set(data, 8);
  dv.setUint32(8 + data.length, crc32(out, 4, 8 + data.length), false);
  return out;
}

function buildPng(
  w: number,
  h: number,
  colorType: number,
  idat: Uint8Array,
  plte: Uint8Array | null,
  trns: Uint8Array | null
): Uint8Array {
  const ihdr = new Uint8Array(13);
  const dv = new DataView(ihdr.buffer);
  dv.setUint32(0, w, false);
  dv.setUint32(4, h, false);
  ihdr[8] = 8;
  ihdr[9] = colorType;
  const chunks: Uint8Array[] = [makeChunk('IHDR', ihdr)];
  if (plte) chunks.push(makeChunk('PLTE', plte));
  if (trns) chunks.push(makeChunk('tRNS', trns));
  chunks.push(makeChunk('IDAT', idat));
  chunks.push(makeChunk('IEND', new Uint8Array(0)));
  let total = PNG_SIG.length;
  for (const c of chunks) total += c.length;
  const out = new Uint8Array(total);
  out.set(PNG_SIG, 0);
  let off = PNG_SIG.length;
  for (const c of chunks) {
    out.set(c, off);
    off += c.length;
  }
  return out;
}

function decodeStoredInput(buf: Uint8Array): { width: number; height: number; rgba: Uint8Array } {
  const dv = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  let pos = 8, width = 0, height = 0;
  const idats: Uint8Array[] = [];
  while (pos + 12 <= buf.length) {
    const len = dv.getUint32(pos, false);
    const type = String.fromCharCode(buf[pos + 4], buf[pos + 5], buf[pos + 6], buf[pos + 7]);
    if (type === 'IHDR') {
      width = dv.getUint32(pos + 8, false);
      height = dv.getUint32(pos + 12, false);
    } else if (type === 'IDAT') {
      idats.push(buf.subarray(pos + 8, pos + 8 + len));
    } else if (type === 'IEND') break;
    pos += 12 + len;
  }
  let zLen = 0;
  for (const d of idats) zLen += d.length;
  const z = new Uint8Array(zLen);
  let o = 0;
  for (const d of idats) { z.set(d, o); o += d.length; }
  const rawBuf = inflateSync(z);
  const raw = new Uint8Array(rawBuf.buffer, rawBuf.byteOffset, rawBuf.byteLength);
  const rgba = new Uint8Array(width * height * 4);
  const stride = width * 4;
  for (let y = 0; y < height; y++) {
    rgba.set(raw.subarray(y * (stride + 1) + 1, y * (stride + 1) + 1 + stride), y * stride);
  }
  return { width, height, rgba };
}

function paeth(a: number, b: number, c: number): number {
  const p = a + b - c;
  const pa = p >= a ? p - a : a - p;
  const pb = p >= b ? p - b : b - p;
  const pc = p >= c ? p - c : c - p;
  return (pa <= pb && pa <= pc) ? a : (pb <= pc ? b : c);
}

function filterRowBuf(
  type: number,
  cur: Uint8Array,
  curOff: number,
  prev: Uint8Array | null,
  prevOff: number,
  stride: number,
  bpp: number,
  out: Uint8Array,
  outOff: number
): void {
  out[outOff] = type;
  const d = outOff + 1;
  if (type === 0) {
    out.set(cur.subarray(curOff, curOff + stride), d);
  } else if (type === 1) {
    for (let i = 0; i < bpp; i++) out[d + i] = cur[curOff + i];
    for (let i = bpp; i < stride; i++) out[d + i] = (cur[curOff + i] - cur[curOff + i - bpp]) & 0xff;
  } else if (type === 2) {
    if (!prev) out.set(cur.subarray(curOff, curOff + stride), d);
    else for (let i = 0; i < stride; i++) out[d + i] = (cur[curOff + i] - prev[prevOff + i]) & 0xff;
  } else if (type === 3) {
    if (!prev) {
      for (let i = 0; i < bpp; i++) out[d + i] = cur[curOff + i];
      for (let i = bpp; i < stride; i++) out[d + i] = (cur[curOff + i] - (cur[curOff + i - bpp] >>> 1)) & 0xff;
    } else {
      for (let i = 0; i < bpp; i++) out[d + i] = (cur[curOff + i] - (prev[prevOff + i] >>> 1)) & 0xff;
      for (let i = bpp; i < stride; i++) out[d + i] = (cur[curOff + i] - ((cur[curOff + i - bpp] + prev[prevOff + i]) >>> 1)) & 0xff;
    }
  } else {
    if (!prev) {
      for (let i = 0; i < bpp; i++) out[d + i] = cur[curOff + i];
      for (let i = bpp; i < stride; i++) out[d + i] = (cur[curOff + i] - cur[curOff + i - bpp]) & 0xff;
    } else {
      for (let i = 0; i < bpp; i++) out[d + i] = (cur[curOff + i] - prev[prevOff + i]) & 0xff;
      for (let i = bpp; i < stride; i++) {
        out[d + i] = (cur[curOff + i] - paeth(cur[curOff + i - bpp], prev[prevOff + i], prev[prevOff + i - bpp])) & 0xff;
      }
    }
  }
}

function precomputeAll5(samples: Uint8Array, w: number, h: number, bpp: number): Uint8Array[] {
  const stride = w * bpp;
  const rowLen = stride + 1;
  const all: Uint8Array[] = [];
  for (let t = 0; t < 5; t++) {
    const buf = new Uint8Array(h * rowLen);
    for (let y = 0; y < h; y++) {
      filterRowBuf(t, samples, y * stride, y > 0 ? samples : null, (y - 1) * stride, stride, bpp, buf, y * rowLen);
    }
    all.push(buf);
  }
  return all;
}

function buildAdaptiveFromAll5(
  all5: Uint8Array[],
  h: number,
  rowLen: number,
  bpp: number,
  mode: 'minsum' | 'pairs' | 'brute',
  strat: number = zc.Z_DEFAULT_STRATEGY
): Uint8Array {
  const out = new Uint8Array(h * rowLen);
  const seen = mode === 'pairs' ? new Uint32Array(65536) : null;
  let stamp = 0;
  for (let y = 0; y < h; y++) {
    const at = y * rowLen;
    const before = mode === 'brute' ? out.subarray(Math.max(0, at - 32768), at) : null;
    let bestT = 0;
    let bestCost = Infinity;
    for (let t = 0; t < 5; t++) {
      const row = all5[t].subarray(at, at + rowLen);
      let cost = 0;
      if (mode === 'minsum') {
        for (let i = 1; i < rowLen; i++) {
          const v = row[i];
          cost += v < 128 ? v : 256 - v;
        }
      } else if (mode === 'pairs') {
        stamp++;
        for (let i = 1 + bpp; i < rowLen; i++) {
          const p = (row[i - bpp] << 8) | row[i];
          if (seen![p] !== stamp) { seen![p] = stamp; cost++; }
        }
      } else {
        const st = t === 0 ? zc.Z_DEFAULT_STRATEGY : strat;
        cost = deflateRawSync(
          row,
          before!.length === 0 ? { level: 4, memLevel: 8, strategy: st } : { level: 4, memLevel: 8, strategy: st, dictionary: before! }
        ).length;
      }
      if (cost < bestCost) { bestCost = cost; bestT = t; }
    }
    out.set(all5[bestT].subarray(at, at + rowLen), at);
  }
  return out;
}

function viterbiFilter6(
  all5: Uint8Array[],
  state5Buf: Uint8Array,
  h: number,
  rowLen: number,
  stripH: number,
  switchPen: number,
  strat: number
): { raw: Uint8Array; hints: number[]; rowState: Uint8Array } {
  const states = [all5[0], all5[1], all5[2], all5[3], all5[4], state5Buf];
  const nStates = 6;
  const nStrips = Math.ceil(h / stripH);
  const dp = Array.from({ length: nStrips }, () => new Float64Array(nStates).fill(1e18));
  const parent = Array.from({ length: nStrips }, () => new Int32Array(nStates).fill(-1));
  const ctxBytes = Math.min(32768, Math.max(stripH * 3, 12) * rowLen);

  for (let s = 0; s < nStrips; s++) {
    const y0 = s * stripH;
    const y1 = Math.min(h, y0 + stripH);
    const startB = y0 * rowLen;
    const endB = y1 * rowLen;
    if (s === 0) {
      for (let t = 0; t < nStates; t++) {
        dp[0][t] = deflateRawSync(states[t].subarray(startB, endB), { level: 6, memLevel: 8, strategy: strat }).length;
      }
    } else {
      const dictStart = Math.max(0, startB - ctxBytes);
      for (let t = 0; t < nStates; t++) {
        const slice = states[t].subarray(startB, endB);
        const sameDict = states[t].subarray(dictStart, startB);
        const sameCost = deflateRawSync(slice, { level: 6, memLevel: 8, strategy: strat, dictionary: sameDict }).length;
        const freshCost = deflateRawSync(slice, { level: 6, memLevel: 8, strategy: strat }).length + switchPen;
        for (let pt = 0; pt < nStates; pt++) {
          const c = dp[s - 1][pt] + (pt === t ? sameCost : freshCost);
          if (c < dp[s][t]) { dp[s][t] = c; parent[s][t] = pt; }
        }
      }
    }
  }

  const stripChoice = new Int32Array(nStrips);
  let bestT = 0;
  for (let t = 1; t < nStates; t++) if (dp[nStrips - 1][t] < dp[nStrips - 1][bestT]) bestT = t;
  for (let s = nStrips - 1; s >= 0; s--) { stripChoice[s] = bestT; bestT = parent[s][bestT]; }

  const rowState = new Uint8Array(h);
  for (let s = 0; s < nStrips; s++) {
    const y0 = s * stripH;
    const y1 = Math.min(h, y0 + stripH);
    for (let y = y0; y < y1; y++) rowState[y] = stripChoice[s];
  }

  // Transition L6 Polish: snap every state boundary to the exact best pixel row!
  for (let pass = 0; pass < 2; pass++) {
    const transitions: number[] = [];
    for (let y = 1; y < h; y++) if (rowState[y] !== rowState[y - 1]) transitions.push(y);
    for (const ty of transitions) {
      const tL = rowState[ty - 1];
      const tR = rowState[ty];
      const winLo = Math.max(0, ty - stripH * 2);
      const winHi = Math.min(h, ty + stripH * 2);
      const searchLo = Math.max(winLo + 1, ty - stripH);
      const searchHi = Math.min(winHi - 1, ty + stripH);
      const winBuf = new Uint8Array((winHi - winLo) * rowLen);
      let bestSplit = ty;
      let bestSz = Infinity;
      for (let sp = searchLo; sp <= searchHi; sp++) {
        for (let y = winLo; y < winHi; y++) {
          const st = y < sp ? tL : tR;
          winBuf.set(states[st].subarray(y * rowLen, (y + 1) * rowLen), (y - winLo) * rowLen);
        }
        const sz = deflateRawSync(winBuf, { level: 6, memLevel: 8, strategy: strat }).length;
        if (sz < bestSz) { bestSz = sz; bestSplit = sp; }
      }
      for (let y = searchLo; y < searchHi; y++) rowState[y] = y < bestSplit ? tL : tR;
    }
  }

  const raw = new Uint8Array(h * rowLen);
  const hints: number[] = [];
  for (let y = 0; y < h; y++) {
    const st = rowState[y];
    raw.set(states[st].subarray(y * rowLen, (y + 1) * rowLen), y * rowLen);
    if (y > 0 && rowState[y] !== rowState[y - 1]) hints.push(y * rowLen);
  }
  return { raw, hints, rowState };
}

function centeredPostPolish(
  all5: Uint8Array[],
  initRaw: Uint8Array,
  h: number,
  rowLen: number,
  strat: number,
  winR = 2
): Uint8Array {
  const out = initRaw.slice();
  const winBuf = new Uint8Array((2 * winR + 1) * rowLen);
  const dictRows = Math.min(16, Math.floor(32768 / rowLen));
  for (let y = 0; y < h; y++) {
    const yLo = Math.max(0, y - winR);
    const yHi = Math.min(h, y + winR + 1);
    const wLen = (yHi - yLo) * rowLen;
    const wSlice = winBuf.subarray(0, wLen);
    wSlice.set(out.subarray(yLo * rowLen, yHi * rowLen));
    const dLo = Math.max(0, yLo * rowLen - dictRows * rowLen);
    const dict = out.subarray(dLo, yLo * rowLen);
    const curT = out[y * rowLen];
    const opts = dict.length
      ? { level: 6, memLevel: 8, strategy: strat, dictionary: dict }
      : { level: 6, memLevel: 8, strategy: strat };
    let bestCost = deflateRawSync(wSlice, opts).length;
    let winT = curT;
    for (let t = 0; t < 5; t++) {
      if (t === curT) continue;
      wSlice.set(all5[t].subarray(y * rowLen, (y + 1) * rowLen), (y - yLo) * rowLen);
      const c = deflateRawSync(wSlice, opts).length;
      if (c < bestCost) { bestCost = c; winT = t; }
    }
    if (winT !== curT) {
      out.set(all5[winT].subarray(y * rowLen, (y + 1) * rowLen), y * rowLen);
    }
  }
  return out;
}

function transparentKey(rgba: Uint8Array, grey: boolean): number | null {
  let key = -1;
  for (let d = 0; d < rgba.length; d += 4) {
    const a = rgba[d + 3];
    if (a === 255) continue;
    if (a !== 0) return null;
    const v = grey ? rgba[d] : ((rgba[d] << 16) | (rgba[d + 1] << 8) | rgba[d + 2]);
    if (key === -1) key = v;
    else if (key !== v) return null;
  }
  if (key === -1) return null;
  for (let d = 0; d < rgba.length; d += 4) {
    if (rgba[d + 3] !== 255) continue;
    const v = grey ? rgba[d] : ((rgba[d] << 16) | (rgba[d + 1] << 8) | rgba[d + 2]);
    if (v === key) return null;
  }
  return key;
}

function compressImage(rgba: Uint8Array, w: number, h: number): Uint8Array {
  let opaque = true, grey = true;
  const freqMap = new Map<number, number>();
  let tooManyColors = false;
  for (let i = 0; i < rgba.length; i += 4) {
    const r = rgba[i], g = rgba[i + 1], b = rgba[i + 2], a = rgba[i + 3];
    if (a !== 255) opaque = false;
    if (r !== g || g !== b) grey = false;
    if (!tooManyColors) {
      const k = (((r << 24) | (g << 16) | (b << 8) | a) >>> 0);
      const prev = freqMap.get(k);
      if (prev === undefined) {
        if (freqMap.size >= 256) tooManyColors = true;
        else freqMap.set(k, 1);
      } else freqMap.set(k, prev + 1);
    }
  }

  interface Form {
    colorType: number;
    bpp: number;
    samples: Uint8Array;
    plte: Uint8Array | null;
    trns: Uint8Array | null;
    chunkBytes: number;
  }
  const forms: Form[] = [];

  if (!tooManyColors) {
    const entries = Array.from(freqMap.entries());
    const buildPalForm = (sorted: [number, number][]) => {
      const map = new Map<number, number>();
      const plte = new Uint8Array(sorted.length * 3);
      let lastNonOpaque = -1;
      for (let i = 0; i < sorted.length; i++) {
        const c = sorted[i][0];
        map.set(c, i);
        plte[i * 3] = (c >>> 24) & 0xff;
        plte[i * 3 + 1] = (c >>> 16) & 0xff;
        plte[i * 3 + 2] = (c >>> 8) & 0xff;
        if ((c & 0xff) < 255) lastNonOpaque = i;
      }
      let trns: Uint8Array | null = null;
      if (lastNonOpaque >= 0) {
        trns = new Uint8Array(lastNonOpaque + 1);
        for (let i = 0; i <= lastNonOpaque; i++) trns[i] = sorted[i][0] & 0xff;
      }
      const s = new Uint8Array(w * h);
      for (let i = 0, p = 0; i < rgba.length; i += 4, p++) {
        s[p] = map.get((((rgba[i] << 24) | (rgba[i + 1] << 16) | (rgba[i + 2] << 8) | rgba[i + 3]) >>> 0))!;
      }
      const chunkBytes = (12 + plte.length) + (trns ? 12 + trns.length : 0);
      forms.push({ colorType: 3, bpp: 1, samples: s, plte, trns, chunkBytes });
      return s;
    };

    const freqSorted = entries.slice().sort((a, b) => {
      const aa = a[0] & 0xff, ba = b[0] & 0xff;
      if ((aa < 255) !== (ba < 255)) return aa < 255 ? -1 : 1;
      if (aa < 255 && aa !== ba) return aa - ba;
      return b[1] - a[1] || (a[0] - b[0]);
    });
    const freqSamples = buildPalForm(freqSorted);

    if (opaque) {
      const lumaSorted = entries.slice().sort((a, b) => {
        const la = ((a[0] >>> 24) & 0xff) * 299 + ((a[0] >>> 16) & 0xff) * 587 + ((a[0] >>> 8) & 0xff) * 114;
        const lb = ((b[0] >>> 24) & 0xff) * 299 + ((b[0] >>> 16) & 0xff) * 587 + ((b[0] >>> 8) & 0xff) * 114;
        return la - lb || (a[0] - b[0]);
      });
      buildPalForm(lumaSorted);

      // Co-occurrence 2-opt palette ordering (anchors index 0 = top color for f0 filter byte alignment!)
      const K = freqSorted.length;
      if (K >= 4 && K <= 64) {
        const W = Array.from({ length: K }, () => new Int32Array(K));
        for (let y = 0; y < h; y++) {
          const row = y * w;
          for (let x = 0; x < w; x++) {
            const u = freqSamples[row + x];
            if (x + 1 < w) { const v = freqSamples[row + x + 1]; if (u !== v) { W[u][v]++; W[v][u]++; } }
            if (y + 1 < h) { const v = freqSamples[row + w + x]; if (u !== v) { W[u][v]++; W[v][u]++; } }
          }
        }
        const used = new Uint8Array(K);
        const ord = [0];
        used[0] = 1;
        while (ord.length < K) {
          const last = ord[ord.length - 1];
          let bestV = -1, bestW = -1;
          for (let v = 0; v < K; v++) if (!used[v] && W[last][v] > bestW) { bestW = W[last][v]; bestV = v; }
          used[bestV] = 1; ord.push(bestV);
        }
        const scoreOrd = (o: number[]) => {
          const pos = new Int32Array(K);
          for (let i = 0; i < K; i++) pos[o[i]] = i;
          let sum = 0;
          for (let u = 0; u < K; u++) for (let v = u + 1; v < K; v++) if (W[u][v]) sum += W[u][v] * Math.abs(pos[u] - pos[v]);
          return sum;
        };
        let curS = scoreOrd(ord);
        for (let pass = 0; pass < 8; pass++) {
          let imp = false;
          for (let i = 1; i < K; i++) for (let j = i + 1; j < K; j++) {
            const t = ord[i]; ord[i] = ord[j]; ord[j] = t;
            const ns = scoreOrd(ord);
            if (ns < curS) { curS = ns; imp = true; } else { ord[j] = ord[i]; ord[i] = t; }
          }
          if (!imp) break;
        }
        buildPalForm(ord.map((idx) => freqSorted[idx]));
      }
    }
  }

  if (grey || tooManyColors) {
    const tKey = opaque ? null : transparentKey(rgba, grey);
    if (grey) {
      if (opaque || tKey !== null) {
        const s = new Uint8Array(w * h);
        for (let i = 0, p = 0; i < rgba.length; i += 4, p++) s[p] = rgba[i];
        const trns = tKey !== null ? Uint8Array.of(0, tKey) : null;
        forms.push({ colorType: 0, bpp: 1, samples: s, plte: null, trns, chunkBytes: trns ? 14 : 0 });
      } else {
        const s = new Uint8Array(w * h * 2);
        for (let i = 0, p = 0; i < rgba.length; i += 4, p += 2) { s[p] = rgba[i]; s[p + 1] = rgba[i + 3]; }
        forms.push({ colorType: 4, bpp: 2, samples: s, plte: null, trns: null, chunkBytes: 0 });
      }
    } else if (opaque || tKey !== null) {
      const s = new Uint8Array(w * h * 3);
      for (let i = 0, p = 0; i < rgba.length; i += 4, p += 3) { s[p] = rgba[i]; s[p + 1] = rgba[i + 1]; s[p + 2] = rgba[i + 2]; }
      const trns = tKey !== null ? Uint8Array.of(0, (tKey >>> 16) & 0xff, 0, (tKey >>> 8) & 0xff, 0, tKey & 0xff) : null;
      forms.push({ colorType: 2, bpp: 3, samples: s, plte: null, trns, chunkBytes: trns ? 18 : 0 });
    } else {
      forms.push({ colorType: 6, bpp: 4, samples: rgba, plte: null, trns: null, chunkBytes: 0 });
    }
  }

  // Phase 1: Fast L6 screen across all candidate forms
  interface FormMeta { form: Form; all5: Uint8Array[]; pairsBuf: Uint8Array; bestFast: number; bestT: number; bestRaw: Uint8Array; }
  const formMetas: FormMeta[] = [];
  for (const form of forms) {
    const rowLen = w * form.bpp + 1;
    const all5 = precomputeAll5(form.samples, w, h, form.bpp);
    let bestFast = Infinity, bestT = 0;
    let bestRaw = all5[0];
    for (let t = 0; t < 5; t++) {
      const sz = deflateSync(all5[t], { level: 6, memLevel: 8 }).length + form.chunkBytes;
      if (sz < bestFast) { bestFast = sz; bestT = t; bestRaw = all5[t]; }
    }
    const pairsBuf = buildAdaptiveFromAll5(all5, h, rowLen, form.bpp, 'pairs');
    const szP = deflateSync(pairsBuf, { level: 6, memLevel: 8 }).length + form.chunkBytes;
    if (szP < bestFast) { bestFast = szP; bestRaw = pairsBuf; }
    const minsumBuf = buildAdaptiveFromAll5(all5, h, rowLen, form.bpp, 'minsum');
    const szM = deflateSync(minsumBuf, { level: 6, memLevel: 8 }).length + form.chunkBytes;
    if (szM < bestFast) { bestFast = szM; bestRaw = minsumBuf; }
    formMetas.push({ form, all5, pairsBuf, bestFast, bestT, bestRaw });
  }
  formMetas.sort((a, b) => a.bestFast - b.bestFast);

  // Phase 2: Window-matched 6-State L6 Viterbi + Transition Polish + All-5 Centered Post-Polish!
  // On 1-bpp palette images with multiple orderings, test top 2 orderings through Viterbi (only ~150ms!)
  const tryCount = (formMetas[0].form.colorType === 3 && formMetas.length > 1) ? Math.min(2, formMetas.length) : 1;
  let winMeta = formMetas[0];
  let r1Raw = winMeta.bestRaw;
  let r1Hints: number[] | null = null;
  let r1BestZ9 = Infinity;
  let r1Z9Idat: Uint8Array | null = null;

  for (let fi = 0; fi < tryCount; fi++) {
    const fm = formMetas[fi];
    const { form, all5, pairsBuf, bestT, bestRaw } = fm;
    const rowLen = w * form.bpp + 1;
    const zDef = deflateSync(bestRaw, { level: 6, memLevel: 8, strategy: zc.Z_DEFAULT_STRATEGY }).length;
    const zFil = deflateSync(bestRaw, { level: 6, memLevel: 8, strategy: zc.Z_FILTERED }).length;
    const vStrat = zFil < zDef ? zc.Z_FILTERED : zc.Z_DEFAULT_STRATEGY;

    // Window-matched stripH (8 on 1/3-bpp, 6 on 4-bpp -> fast & high coherence!)
    const stripH = form.bpp === 4 ? 6 : 8;
    const useBrute = form.colorType === 0 || vStrat === zc.Z_FILTERED;
    const state5 = useBrute
      ? buildAdaptiveFromAll5(all5, h, rowLen, form.bpp, 'brute', vStrat)
      : pairsBuf;

    const vit = viterbiFilter6(all5, state5, h, rowLen, stripH, 40, vStrat);
    const pol = centeredPostPolish(all5, vit.raw, h, rowLen, vStrat, 2);

    const z1 = deflateSync(pol, { level: 9, memLevel: 8, strategy: zc.Z_DEFAULT_STRATEGY });
    const z2 = deflateSync(pol, { level: 9, memLevel: 8, strategy: zc.Z_FILTERED });
    const zb = z1.length <= z2.length ? z1 : z2;
    const zTotal = zb.length + form.chunkBytes;

    const zv = deflateSync(vit.raw, { level: 9, memLevel: 8, strategy: vStrat });
    const candRaw = zb.length <= zv.length * 1.02 ? pol : vit.raw;
    const candIdat = zb.length <= zv.length ? zb : zv;
    const candTotal = Math.min(zTotal, zv.length + form.chunkBytes);

    if (candTotal < r1BestZ9) {
      r1BestZ9 = candTotal;
      winMeta = fm;
      r1Raw = candRaw;
      r1Hints = vit.hints;
      r1Z9Idat = new Uint8Array(candIdat.buffer, candIdat.byteOffset, candIdat.byteLength);
    }
  }

  const { form, all5 } = winMeta;
  const rowLen = w * form.bpp + 1;
  const zDefR1 = deflateSync(r1Raw, { level: 9, memLevel: 8, strategy: zc.Z_DEFAULT_STRATEGY });
  const zFilR1 = deflateSync(r1Raw, { level: 9, memLevel: 8, strategy: zc.Z_FILTERED });
  const preferLit = zFilR1.length < zDefR1.length;
  const bestStrat = preferLit ? zc.Z_FILTERED : zc.Z_DEFAULT_STRATEGY;
  const zR1Best = preferLit ? zFilR1 : zDefR1;

  let finalRaw = r1Raw;
  let finalHints = r1Hints;
  let bestIdat = new Uint8Array(zR1Best.buffer, zR1Best.byteOffset, zR1Best.byteLength);
  if (r1Z9Idat && r1Z9Idat.length < bestIdat.length) bestIdat = r1Z9Idat;

  // Phase 3: Ultra-fast Round-2 WASM Joint Filter on 1-bpp images (huge wins on i001/i005/i008, <1.2s total!)
  if (form.bpp === 1) {
    const blockModels = extractZlibBlockModels(r1Raw, r1Hints, bestStrat);
    const isPal = form.colorType === 3;
    const r2 = jointRowFilterReopt(
      all5,
      r1Raw,
      h,
      rowLen,
      form.bpp,
      blockModels,
      isPal ? 8 : 6,
      isPal ? 0 : 12,
      !isPal
    );
    let diffRows = 0;
    for (let y = 0; y < h; y++) if (r2.raw[y * rowLen] !== r1Raw[y * rowLen]) diffRows++;
    if (diffRows >= 2) {
      const zR2a = deflateSync(r2.raw, { level: 9, memLevel: 8, strategy: zc.Z_DEFAULT_STRATEGY });
      const zR2b = deflateSync(r2.raw, { level: 9, memLevel: 8, strategy: zc.Z_FILTERED });
      const zR2Best = zR2a.length <= zR2b.length ? zR2a : zR2b;
      if (zR2Best.length < bestIdat.length) {
        bestIdat = new Uint8Array(zR2Best.buffer, zR2Best.byteOffset, zR2Best.byteLength);
      }
      if (zR2Best.length <= zR1Best.length || (isPal && zR2Best.length <= zR1Best.length * 1.02)) {
        finalRaw = r2.raw;
        finalHints = r2.hints.length <= 48 ? r2.hints : r1Hints;
      }
    }
  }

  // Phase 4: Calibrated Deep WASM Zopfli (~16-20s local Mac -> ~28-35s 1-CPU Linux, safe under 60s!)
  const deep = zopfliDeflateWithModels(finalRaw, {
    basin0Iters: form.bpp === 1 ? 10 : 7,
    basin1Iters: form.bpp === 1 ? 5 : 6,
    maxBlocks: 44,
    rowLen,
    bpp: form.bpp,
    btDepth: form.bpp === 1 ? 72 : 36,
    hc3Chain: form.bpp === 1 ? 32 : 16,
    phraseSteps: form.bpp === 1 ? 48 : 24,
    hintOffsets: finalHints,
    allAltDC: false,
    doPolish: true,
    preferLiteralBasin: preferLit,
  });
  if (deep.bytes.length < bestIdat.length) bestIdat = deep.bytes;

  return buildPng(w, h, form.colorType, bestIdat, form.plte, form.trns);
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  mkdirSync(join(O, id), { recursive: true });
  const inBuf = readFileSync(join(I, id, 'image.png'));
  const { width, height, rgba } = decodeStoredInput(new Uint8Array(inBuf.buffer, inBuf.byteOffset, inBuf.byteLength));
  const outPng = compressImage(rgba, width, height);
  writeFileSync(join(O, id, 'image.png'), outPng);
}
