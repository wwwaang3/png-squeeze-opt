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
          before!.length === 0 ? { level: 4, memLevel: 5, strategy: st } : { level: 4, memLevel: 5, strategy: st, dictionary: before! }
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
        dp[0][t] = deflateRawSync(states[t].subarray(startB, endB), { level: 6, memLevel: 6, strategy: strat }).length;
      }
    } else {
      const dictStart = Math.max(0, startB - ctxBytes);
      for (let t = 0; t < nStates; t++) {
        const slice = states[t].subarray(startB, endB);
        const sameDict = states[t].subarray(dictStart, startB);
        const sameCost = deflateRawSync(slice, { level: 6, memLevel: 6, strategy: strat, dictionary: sameDict }).length;
        const freshCost = deflateRawSync(slice, { level: 6, memLevel: 6, strategy: strat }).length + switchPen;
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
        const sz = deflateRawSync(winBuf, { level: 6, memLevel: 6, strategy: strat }).length;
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

function viterbi1Row(
  all5: Uint8Array[],
  h: number,
  rowLen: number,
  strat: number,
  switchPen = 12
): { raw: Uint8Array; hints: number[]; rowState: Uint8Array } {
  const ctxRows = Math.min(16, Math.floor(32768 / rowLen));
  const dp = Array.from({ length: h }, () => new Float64Array(5).fill(1e18));
  const par = Array.from({ length: h }, () => new Int32Array(5).fill(-1));
  for (let y = 0; y < h; y++) {
    const s = y * rowLen;
    const e = s + rowLen;
    if (y === 0) {
      for (let t = 0; t < 5; t++) {
        dp[0][t] = deflateRawSync(all5[t].subarray(s, e), { level: 6, memLevel: 6, strategy: strat }).length;
      }
    } else {
      const ds = Math.max(0, s - ctxRows * rowLen);
      for (let t = 0; t < 5; t++) {
        const sl = all5[t].subarray(s, e);
        const sameC = deflateRawSync(sl, { level: 6, memLevel: 6, strategy: strat, dictionary: all5[t].subarray(ds, s) }).length;
        const freshC = deflateRawSync(sl, { level: 6, memLevel: 6, strategy: strat }).length + switchPen;
        for (let pt = 0; pt < 5; pt++) {
          const c = dp[y - 1][pt] + (pt === t ? sameC : freshC);
          if (c < dp[y][t]) { dp[y][t] = c; par[y][t] = pt; }
        }
      }
    }
  }
  const rowState = new Uint8Array(h);
  let best = 0;
  for (let t = 1; t < 5; t++) if (dp[h - 1][t] < dp[h - 1][best]) best = t;
  for (let y = h - 1; y >= 0; y--) { rowState[y] = best; best = par[y][best]; }
  const raw = new Uint8Array(h * rowLen);
  const hints: number[] = [];
  for (let y = 0; y < h; y++) {
    raw.set(all5[rowState[y]].subarray(y * rowLen, (y + 1) * rowLen), y * rowLen);
    if (y > 0 && rowState[y] !== rowState[y - 1]) hints.push(y * rowLen);
  }
  return { raw, hints, rowState };
}

function buildCompactGreyShadowForms(
  g: Uint8Array,
  w: number,
  h: number
): { samples: Uint8Array; plte: Uint8Array; canonIdx: Uint8Array; rawGrey: Uint8Array }[] {
  const N = w * h;
  const cnt = new Uint32Array(256);
  const flatCnt = new Uint32Array(256);
  const W = new Int32Array(256 * 256);
  const smE = new Int32Array(256);
  const bigE = new Int32Array(256);
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      const u = g[row + x];
      cnt[u]++;
      if (x + 1 < w) {
        const v = g[row + x + 1];
        if (u === v) flatCnt[u]++;
        else {
          const d = u > v ? u - v : v - u;
          if (d >= 12) { W[u * 256 + v]++; W[v * 256 + u]++; bigE[u]++; bigE[v]++; }
          else if (d <= 3) { smE[u]++; smE[v]++; }
        }
      }
      if (y + 1 < h) {
        const v = g[row + w + x];
        if (u === v) flatCnt[u]++;
        else {
          const d = u > v ? u - v : v - u;
          if (d >= 12) { W[u * 256 + v]++; W[v * 256 + u]++; bigE[u]++; bigE[v]++; }
          else if (d <= 3) { smE[u]++; smE[v]++; }
        }
      }
    }
  }
  let uniq = 0;
  for (let v = 0; v < 256; v++) if (cnt[v]) uniq++;
  if (256 - uniq < 5) return [];

  const candHubs: { v: number; score: number }[] = [];
  for (let v = 0; v < 256; v++) {
    if (cnt[v] >= 25000 && flatCnt[v] >= 35000 && bigE[v] >= 3000 && flatCnt[v] > smE[v] * 6) {
      candHubs.push({ v, score: bigE[v] * Math.sqrt(flatCnt[v]) });
    }
  }
  candHubs.sort((a, b) => b.score - a.score);
  if (candHubs.length === 0) return [];

  const claimedFg = new Set<number>();
  const hubPlans: { hub: number; strip: number[] }[] = [];
  for (const ch of candHubs.slice(0, 4)) {
    const hub = ch.v;
    if (claimedFg.has(hub)) continue;
    const ramps: { fg: number; seq: number[]; sc: number; rankSc: number }[] = [];
    for (let fg = 0; fg < 256; fg++) {
      if (fg === hub || cnt[fg] < 500 || Math.abs(fg - hub) < 28 || cnt[fg] > cnt[hub] * 0.8) continue;
      const tgt2 = (hub + fg) / 2;
      let v2 = -1, best2 = 0;
      for (let dv = -1; dv <= 1; dv++) {
        const c = Math.round(tgt2) + dv;
        if (c >= 0 && c < 256 && cnt[c] >= 20 && c !== hub && c !== fg) {
          const mn = Math.min(W[hub * 256 + c], W[fg * 256 + c]);
          const sc2 = mn * 8 + W[hub * 256 + c] + W[fg * 256 + c];
          if (mn >= 150 && sc2 > best2) { best2 = sc2; v2 = c; }
        }
      }
      if (v2 < 0) continue;
      const eHF = W[hub * 256 + fg], eH2 = W[hub * 256 + v2], e2F = W[v2 * 256 + fg];
      if (eHF < 300) continue;
      const pickMid = (a: number, b: number) => {
        const tgt = (a + b) / 2;
        let bv = -1, bs = 0;
        for (let dv = -1; dv <= 1; dv++) {
          const c = Math.round(tgt) + dv;
          if (c >= 0 && c < 256 && cnt[c] >= 10 && c !== a && c !== b && c !== hub && c !== fg && c !== v2) {
            const s = Math.min(W[a * 256 + c], W[b * 256 + c]) * 4 + W[a * 256 + c] + W[b * 256 + c];
            if (s > bs) { bs = s; bv = c; }
          }
        }
        return { v: bv >= 0 ? bv : Math.round(tgt), s: bs };
      };
      const m1 = pickMid(hub, v2), m3 = pickMid(v2, fg);
      const seq = [m1.v, v2, m3.v, fg];
      const sc = eHF + eH2 + e2F + (m1.s > 0 ? W[hub * 256 + m1.v] + W[m1.v * 256 + v2] : 0) + (m3.s > 0 ? W[v2 * 256 + m3.v] + W[m3.v * 256 + fg] : 0);
      const bonus = (m1.s >= 80 ? 1.25 : 0.75) * (m3.s >= 80 ? 1.25 : 0.75);
      ramps.push({ fg, seq, sc, rankSc: sc * bonus });
    }
    ramps.sort((a, b) => b.rankSc - a.rankSc);
    if (ramps.length === 0) continue;

    const r0 = ramps[0];
    const inS = new Set<number>([hub, ...r0.seq]);
    let r1: typeof r0 | null = null;
    for (let i = 1; i < ramps.length; i++) {
      const r = ramps[i];
      if (r.sc < 2000 || r.seq.some((v) => inS.has(v))) continue;
      r1 = r;
      for (const v of r.seq) inS.add(v);
      break;
    }
    let right: number[], left: number[] = [];
    if (r1) {
      if (Math.abs(r0.fg - hub) >= Math.abs(r1.fg - hub)) {
        right = r0.seq.slice();
        left = r1.seq.slice().reverse();
      } else {
        right = r1.seq.slice();
        left = r0.seq.slice().reverse();
      }
    } else {
      right = r0.seq.slice();
      const nbrs: [number, number][] = [];
      for (let v = 0; v < 256; v++) {
        if (inS.has(v) || !cnt[v] || W[hub * 256 + v] < 1500 || smE[v] > bigE[v] * 12) continue;
        nbrs.push([v, W[hub * 256 + v]]);
      }
      nbrs.sort((a, b) => b[1] - a[1]);
      for (const [v] of nbrs.slice(0, 2)) { left.unshift(v); inS.add(v); }
    }
    for (const v of r0.seq) claimedFg.add(v);
    if (r1) for (const v of r1.seq) claimedFg.add(v);
    hubPlans.push({ hub, strip: [...left, hub, ...right] });
  }
  if (hubPlans.length === 0) return [];

  let smLo = 256, smHi = -1;
  for (let v = 0; v < 256; v++) if (smE[v] > 300) { if (v < smLo) smLo = v; if (v > smHi) smHi = v; }
  const nonSmOutside: number[] = [];
  for (let v = 0; v < 256; v++) if (cnt[v] && (v < smLo || v > smHi)) nonSmOutside.push(v);
  const smSpan = smHi >= smLo ? (smHi - smLo + 1) : 0;

  const placed: { hub: number; strip: number[]; start: number; map: Map<number, number> }[] = [];
  const palGray = new Uint8Array(256);
  const canonIdx = new Uint8Array(256);
  const occ = new Uint8Array(256);
  let cursor = 0;
  let remForHubs = 256 - smSpan - nonSmOutside.length;

  for (const hp of hubPlans) {
    if (hp.strip.length <= remForHubs) {
      const map = new Map<number, number>();
      for (let k = 0; k < hp.strip.length; k++) {
        palGray[cursor + k] = hp.strip[k];
        occ[cursor + k] = 2;
        map.set(hp.strip[k], cursor + k);
      }
      placed.push({ ...hp, start: cursor, map });
      cursor += hp.strip.length;
      remForHubs -= hp.strip.length;
    }
  }
  if (placed.length === 0) return [];

  if (smSpan > 0) {
    for (let v = smLo; v <= smHi; v++) {
      palGray[cursor] = v;
      canonIdx[v] = cursor;
      if (cnt[v]) occ[cursor] = 1;
      cursor++;
    }
  }
  for (const v of nonSmOutside) {
    palGray[cursor] = v;
    canonIdx[v] = cursor;
    occ[cursor] = 1;
    cursor++;
  }
  const palLen = cursor;
  const plte = new Uint8Array(palLen * 3);
  for (let i = 0; i < palLen; i++) plte[i * 3] = plte[i * 3 + 1] = plte[i * 3 + 2] = palGray[i];

  const hubSet = new Uint8Array(256);
  const allStripSet = new Uint8Array(256);
  const memberHubs: number[][] = Array.from({ length: 256 }, () => []);
  placed.forEach((hp, hi) => {
    hubSet[hp.hub] = hi + 1;
    for (const v of hp.strip) { allStripSet[v] = 1; memberHubs[v].push(hi); }
  });
  const exclHub = new Int8Array(256).fill(-1);
  for (let v = 0; v < 256; v++) {
    if (hubSet[v]) exclHub[v] = hubSet[v] - 1;
    else if (memberHubs[v].length === 1) exclHub[v] = memberHubs[v][0];
  }

  const outForms: { samples: Uint8Array; plte: Uint8Array; canonIdx: Uint8Array; rawGrey: Uint8Array }[] = [];
  // Candidate 1: Smooth-Protected Neighborhood Vote (shines on multi-hub UI tables like i008!)
  {
    const out = new Uint8Array(N);
    const votes = new Int32Array(placed.length);
    for (let y = 0; y < h; y++) {
      const row = y * w;
      for (let x = 0; x < w; x++) {
        const p = row + x, u = g[p];
        if (!allStripSet[u]) { out[p] = canonIdx[u]; continue; }
        let sm = false;
        if (x > 0 && g[p - 1] !== u && Math.abs(u - g[p - 1]) <= 2 && !allStripSet[g[p - 1]]) sm = true;
        else if (x + 1 < w && g[p + 1] !== u && Math.abs(u - g[p + 1]) <= 2 && !allStripSet[g[p + 1]]) sm = true;
        else if (y > 0 && g[p - w] !== u && Math.abs(u - g[p - w]) <= 2 && !allStripSet[g[p - w]]) sm = true;
        else if (y + 1 < h && g[p + w] !== u && Math.abs(u - g[p + w]) <= 2 && !allStripSet[g[p + w]]) sm = true;
        if (sm) { out[p] = canonIdx[u]; continue; }
        if (hubSet[u]) { out[p] = placed[hubSet[u] - 1].map.get(u)!; continue; }
        const mh = memberHubs[u];
        if (mh.length === 1) { out[p] = placed[mh[0]].map.get(u)!; continue; }
        votes.fill(0);
        for (let dy = -3; dy <= 3; dy++) {
          const ny = y + dy; if (ny < 0 || ny >= h) continue;
          const nr = ny * w;
          for (let dx = -3; dx <= 3; dx++) {
            const nx = x + dx; if (nx < 0 || nx >= w) continue;
            const eh = exclHub[g[nr + nx]];
            if (eh >= 0) votes[eh] += (Math.abs(dx) <= 1 && Math.abs(dy) <= 1) ? 4 : 1;
          }
        }
        let bestH = mh[0], bestV = -1;
        for (const hi of mh) if (votes[hi] > bestV) { bestV = votes[hi]; bestH = hi; }
        out[p] = bestV > 0 ? placed[bestH].map.get(u)! : canonIdx[u];
      }
    }
    outForms.push({ samples: out, plte, canonIdx, rawGrey: g });
  }
  // Candidate 2: Exact Column-Viterbi DP (shines on mixed photo+text grey screenshots like i004!)
  {
    const cands: number[][] = Array.from({ length: 256 }, () => []);
    for (let v = 0; v < 256; v++) if (cnt[v]) cands[v].push(canonIdx[v]);
    for (let sl = 0; sl < palLen; sl++) if (occ[sl] === 2) {
      const gv = palGray[sl];
      if (!cands[gv].includes(sl)) cands[gv].push(sl);
    }
    const diffCost = new Float64Array(256);
    for (let d = 1; d < 256; d++) {
      const ad = d <= 128 ? d : 256 - d;
      diffCost[d] = ad <= 4 ? (1.5 + ad * 0.7) : (ad <= 8 ? 5.5 + (ad - 4) * 0.9 : 11.5);
    }
    const out = new Uint8Array(N);
    const maxK = 6;
    const dp = new Float64Array(h * maxK);
    const par = new Uint8Array(h * maxK);
    for (let x = 0; x < w; x++) {
      const c0 = cands[g[x]];
      for (let k = 0; k < c0.length; k++) dp[k] = k === 0 ? 0 : 0.05;
      for (let y = 1; y < h; y++) {
        const cu = cands[g[y * w + x]], cp = cands[g[(y - 1) * w + x]];
        const ro = y * maxK, po = (y - 1) * maxK;
        for (let k = 0; k < cu.length; k++) {
          const iu = cu[k];
          let best = 1e18, bp = 0;
          for (let pk = 0; pk < cp.length; pk++) {
            const c = dp[po + pk] + diffCost[(iu - cp[pk]) & 255];
            if (c < best) { best = c; bp = pk; }
          }
          dp[ro + k] = best + (k === 0 ? 0 : 0.01);
          par[ro + k] = bp;
        }
      }
      const cL = cands[g[(h - 1) * w + x]];
      let bk = 0;
      for (let k = 1; k < cL.length; k++) if (dp[(h - 1) * maxK + k] < dp[(h - 1) * maxK + bk]) bk = k;
      for (let y = h - 1; y >= 0; y--) {
        out[y * w + x] = cands[g[y * w + x]][bk];
        bk = par[y * maxK + bk];
      }
    }
    outForms.push({ samples: out, plte, canonIdx, rawGrey: g });
  }
  return outForms;
}

function centeredPostPolish(
  all5: Uint8Array[],
  initRaw: Uint8Array,
  h: number,
  rowLen: number,
  strat: number,
  winR = 2,
  skipF3 = false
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
      ? { level: 6, memLevel: 6, strategy: strat, dictionary: dict }
      : { level: 6, memLevel: 6, strategy: strat };
    let bestCost = deflateRawSync(wSlice, opts).length;
    let winT = curT;
    for (let t = 0; t < 5; t++) {
      if (t === curT || (skipF3 && t === 3)) continue;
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
    canonIdx?: Uint8Array;
    rawGrey?: Uint8Array;
  }
  const forms: Form[] = [];

  if (!tooManyColors && !(grey && opaque)) {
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
        if (opaque) {
          const shadowForms = buildCompactGreyShadowForms(s, w, h);
          for (const sf of shadowForms) {
            forms.push({
              colorType: 3,
              bpp: 1,
              samples: sf.samples,
              plte: sf.plte,
              trns: null,
              chunkBytes: 12 + sf.plte.length,
              canonIdx: sf.canonIdx,
              rawGrey: sf.rawGrey,
            });
          }
        }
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

  // Phase 1: Fast L6 screen across all candidate forms (memLevel: 6 -> faster!)
  interface FormMeta { form: Form; all5: Uint8Array[]; pairsBuf: Uint8Array; bestFast: number; bestT: number; bestRaw: Uint8Array; }
  const formMetas: FormMeta[] = [];
  for (const form of forms) {
    const rowLen = w * form.bpp + 1;
    const all5 = precomputeAll5(form.samples, w, h, form.bpp);
    let bestFast = Infinity, bestT = 0;
    let bestRaw = all5[0];
    for (let t = 0; t < 5; t++) {
      const sz = deflateSync(all5[t], { level: 6, memLevel: 6 }).length + form.chunkBytes;
      if (sz < bestFast) { bestFast = sz; bestT = t; bestRaw = all5[t]; }
    }
    const pairsBuf = buildAdaptiveFromAll5(all5, h, rowLen, form.bpp, 'pairs');
    const szP = deflateSync(pairsBuf, { level: 6, memLevel: 6 }).length + form.chunkBytes;
    if (szP < bestFast) { bestFast = szP; bestRaw = pairsBuf; }
    formMetas.push({ form, all5, pairsBuf, bestFast, bestT, bestRaw });
  }
  formMetas.sort((a, b) => a.bestFast - b.bestFast);

  // Phase 2: Adaptive Viterbi (1-Row + 6-State) + Centered L6 Post-Polish (winR=2) + f0-Row Revert!
  const isGreyMulti = grey && opaque && formMetas.length > 1;
  const tryCount = isGreyMulti ? Math.min(3, formMetas.length) : 1;
  let winMeta = formMetas[0];
  let r1Raw = winMeta.bestRaw;
  let r1Hints: number[] | null = null;
  let r1BestZ9 = Infinity;
  let r1Z9Idat: Uint8Array | null = null;
  let winVStrat = zc.Z_DEFAULT_STRATEGY;

  const evalZ9 = (raw: Uint8Array) => {
    const z1 = deflateSync(raw, { level: 9, memLevel: 8, strategy: zc.Z_DEFAULT_STRATEGY });
    const z2 = deflateSync(raw, { level: 9, memLevel: 8, strategy: zc.Z_FILTERED });
    return z1.length <= z2.length ? { buf: z1, strat: zc.Z_DEFAULT_STRATEGY } : { buf: z2, strat: zc.Z_FILTERED };
  };

  if (isGreyMulti) {
    // Fast 1-Row 5-State L6 Viterbi across all grey candidates (ct=0 + Shadow-PLTE voteSmooth + Shadow-PLTE 2ddp)
    // and pick the true z9 winner BEFORE running winR=2 post-polish!
    for (let fi = 0; fi < tryCount; fi++) {
      const fm = formMetas[fi];
      const { form, all5 } = fm;
      const rowLen = w * form.bpp + 1;
      const zDef = deflateSync(fm.bestRaw, { level: 6, memLevel: 6, strategy: zc.Z_DEFAULT_STRATEGY }).length;
      const zFil = deflateSync(fm.bestRaw, { level: 6, memLevel: 6, strategy: zc.Z_FILTERED }).length;
      const vStrat = zFil < zDef ? zc.Z_FILTERED : zc.Z_DEFAULT_STRATEGY;

      const v1 = viterbi1Row(all5, h, rowLen, vStrat, 12);
      const ev = evalZ9(v1.raw);
      const tot = ev.buf.length + form.chunkBytes;
      if (tot < r1BestZ9) {
        r1BestZ9 = tot;
        winMeta = fm;
        r1Raw = v1.raw;
        r1Hints = v1.hints;
        winVStrat = vStrat;
        r1Z9Idat = new Uint8Array(ev.buf.buffer, ev.buf.byteOffset, ev.buf.byteLength);
      }
    }
    // Centered L6 Post-Polish (winR=2, skip unused f3!) + f0-Row Revert on winning grey form!
    const { form, all5 } = winMeta;
    const rowLen = w * form.bpp + 1;
    let hasF3 = false;
    for (let y = 0; y < h; y++) if (r1Raw[y * rowLen] === 3) { hasF3 = true; break; }
    let pol = centeredPostPolish(all5, r1Raw, h, rowLen, winVStrat, 2, !hasF3);
    if (form.canonIdx && form.rawGrey) {
      const rev = pol.slice();
      const ci = form.canonIdx, rg = form.rawGrey;
      for (let y = 0; y < h; y++) {
        const ft = rev[y * rowLen];
        const nft = y + 1 < h ? rev[(y + 1) * rowLen] : 0;
        if (ft === 0 && (nft === 0 || nft === 1)) {
          const ro = y * rowLen + 1, go = y * w;
          for (let x = 0; x < w; x++) rev[ro + x] = ci[rg[go + x]];
        }
      }
      const evPol = evalZ9(pol);
      const evRev = evalZ9(rev);
      if (evRev.buf.length < evPol.buf.length) {
        pol = rev;
        if (evRev.buf.length + form.chunkBytes <= r1BestZ9) {
          r1Raw = pol;
          r1BestZ9 = evRev.buf.length + form.chunkBytes;
          r1Z9Idat = new Uint8Array(evRev.buf.buffer, evRev.buf.byteOffset, evRev.buf.byteLength);
        }
      } else if (evPol.buf.length + form.chunkBytes <= r1BestZ9) {
        r1Raw = pol;
        r1BestZ9 = evPol.buf.length + form.chunkBytes;
        r1Z9Idat = new Uint8Array(evPol.buf.buffer, evPol.buf.byteOffset, evPol.buf.byteLength);
      }
    } else {
      const evPol = evalZ9(pol);
      if (evPol.buf.length + form.chunkBytes <= r1BestZ9) {
        r1Raw = pol;
        r1BestZ9 = evPol.buf.length + form.chunkBytes;
        r1Z9Idat = new Uint8Array(evPol.buf.buffer, evPol.buf.byteOffset, evPol.buf.byteLength);
      }
    }
  } else {
    const fm = formMetas[0];
    const { form, all5, pairsBuf } = fm;
    const rowLen = w * form.bpp + 1;
    const zDef = deflateSync(fm.bestRaw, { level: 6, memLevel: 6, strategy: zc.Z_DEFAULT_STRATEGY }).length;
    const zFil = deflateSync(fm.bestRaw, { level: 6, memLevel: 6, strategy: zc.Z_FILTERED }).length;
    const vStrat = zFil < zDef ? zc.Z_FILTERED : zc.Z_DEFAULT_STRATEGY;

    const stripH = form.bpp === 4 ? 6 : 8;
    const useBrute = form.colorType === 0 || vStrat === zc.Z_FILTERED;
    const state5 = useBrute
      ? buildAdaptiveFromAll5(all5, h, rowLen, form.bpp, 'brute', vStrat)
      : pairsBuf;

    let bestVit = viterbiFilter6(all5, state5, h, rowLen, stripH, 40, vStrat);
    let bestVitEv = evalZ9(bestVit.raw);

    // On Z_FILTERED 3-bpp images (like rich photo screenshots), also check 1-Row 5-State Viterbi!
    if (form.bpp === 3 && vStrat === zc.Z_FILTERED) {
      const v1 = viterbi1Row(all5, h, rowLen, vStrat, 12);
      const v1Ev = evalZ9(v1.raw);
      if (v1Ev.buf.length < bestVitEv.buf.length) {
        bestVit = v1;
        bestVitEv = v1Ev;
      }
    }

    let hasF3 = false;
    for (let y = 0; y < h; y++) if (bestVit.raw[y * rowLen] === 3) { hasF3 = true; break; }
    const pol = centeredPostPolish(all5, bestVit.raw, h, rowLen, vStrat, form.bpp === 4 ? 1 : 2, !hasF3);
    const polEv = evalZ9(pol);

    const candRaw = polEv.buf.length <= bestVitEv.buf.length * 1.01 ? pol : bestVit.raw;
    const candIdat = polEv.buf.length <= bestVitEv.buf.length ? polEv.buf : bestVitEv.buf;
    winMeta = fm;
    r1Raw = candRaw;
    r1Hints = bestVit.hints;
    r1Z9Idat = new Uint8Array(candIdat.buffer, candIdat.byteOffset, candIdat.byteLength);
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

  // Phase 3: Fast Round-2 WASM Joint Filter ONLY on small non-shadow 1-bpp palette images
  if (form.bpp === 1 && !form.canonIdx && zR1Best.length < 30000) {
    const blockModels = extractZlibBlockModels(r1Raw, r1Hints, bestStrat);
    const isPal = form.colorType === 3;
    const r2 = jointRowFilterReopt(
      all5,
      r1Raw,
      h,
      rowLen,
      form.bpp,
      blockModels,
      3,
      isPal ? 6 : 12,
      true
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
      if (zR2Best.length <= zR1Best.length) {
        finalRaw = r2.raw;
        finalHints = r2.hints.length <= 32 ? r2.hints : r1Hints;
      }
    }
  }

  // Phase 4: Calibrated WASM Zopfli + 0-Delta Kraft-RLE (~20s local -> ~42s Linux 1-CPU!)
  const deep = zopfliDeflateWithModels(finalRaw, {
    basin0Iters: form.bpp === 1 ? 8 : 6,
    basin1Iters: form.bpp === 1 ? 4 : 5,
    maxBlocks: 40,
    rowLen,
    bpp: form.bpp,
    btDepth: form.bpp === 1 ? 48 : 28,
    hc3Chain: 6,
    phraseSteps: form.bpp === 1 ? 32 : 18,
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
