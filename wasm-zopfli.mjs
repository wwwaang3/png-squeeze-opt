// Zero-dependency hand-emitted WebAssembly MVP accelerator for Zopfli-class DEFLATE + 2-Round PNG Filtering.
// Compiles directly from JS bytecode emitter (<3 ms) into native TurboFan machine code:
//  0) backwardDP:    Exact Float64 6-Level 512-Slot Ring-RMQ Backward DP over ALL k=3..258
//                    + forward traceback + simultaneous LL/Dist histogram accumulation
//  1) buildGraph:    precomputeRuns + 2D-stride probes + Run-End Phrase Hash (1 & bpp)
//                    + HC3 + LZMA-style BT4 (4-byte unaligned i32 match loops!) + Pareto + AltDC
//  2) rowFilterPass: Block-Cost-Aware Exact 1-Row DP Filter Re-Selection against live 32K sliding window!

const I32 = 0x7f;
const I64 = 0x7e;
const F32 = 0x7d;
const F64 = 0x7c;
const VOID = 0x40;

const OP = {
  block: 0x02, loop: 0x03, if_: 0x04, else_: 0x05, end: 0x0b,
  br: 0x0c, br_if: 0x0d, ret: 0x0f,
  drop: 0x1a, select: 0x1b,
  lget: 0x20, lset: 0x21, ltee: 0x22,
  i32_load: 0x28, i64_load: 0x29, f32_load: 0x2a, f64_load: 0x2b, i32_load8_u: 0x2d, i32_load16_u: 0x2f,
  i32_store: 0x36, f32_store: 0x38, f64_store: 0x39, i32_store8: 0x3a, i32_store16: 0x3b,
  i32_const: 0x41, f32_const: 0x43, f64_const: 0x44,
  i32_eqz: 0x45, i32_eq: 0x46, i32_ne: 0x47,
  i32_lt_s: 0x48, i32_lt_u: 0x49, i32_gt_s: 0x4a, i32_gt_u: 0x4b,
  i32_le_s: 0x4c, i32_le_u: 0x4d, i32_ge_s: 0x4e, i32_ge_u: 0x4f,
  i64_eqz: 0x50,
  f32_lt: 0x5d, f32_gt: 0x5e, f32_le: 0x5f,
  f64_lt: 0x63, f64_gt: 0x64, f64_le: 0x65,
  i32_clz: 0x67, i32_ctz: 0x68,
  i32_add: 0x6a, i32_sub: 0x6b, i32_mul: 0x6c,
  i32_and: 0x71, i32_or: 0x72, i32_xor: 0x73,
  i32_shl: 0x74, i32_shr_s: 0x75, i32_shr_u: 0x76,
  i64_ctz: 0x7a, i64_xor: 0x85,
  f32_add: 0x92,
  f64_add: 0xa0,
  i32_wrap_i64: 0xa7,
};

function uleb(out, v) {
  v = v >>> 0;
  do {
    let b = v & 0x7f;
    v >>>= 7;
    if (v !== 0) b |= 0x80;
    out.push(b);
  } while (v !== 0);
}

function sleb(out, v) {
  v = v | 0;
  while (true) {
    const b = v & 0x7f;
    v >>= 7;
    if ((v === 0 && (b & 0x40) === 0) || (v === -1 && (b & 0x40) !== 0)) {
      out.push(b);
      break;
    }
    out.push(b | 0x80);
  }
}

const f32Tmp = new Float32Array(1);
const f32Bytes = new Uint8Array(f32Tmp.buffer);
const f64Tmp = new Float64Array(1);
const f64Bytes = new Uint8Array(f64Tmp.buffer);

class CodeBuilder {
  constructor(params) {
    this.params = params;
    this.locals = [];
    this.code = [];
  }
  loc(type) {
    const idx = this.params.length + this.locals.length;
    this.locals.push(type);
    return idx;
  }
  op(b) { this.code.push(b); return this; }
  i32c(v) { this.code.push(OP.i32_const); sleb(this.code, v); return this; }
  f32c(v) {
    this.code.push(OP.f32_const);
    f32Tmp[0] = v;
    for (let i = 0; i < 4; i++) this.code.push(f32Bytes[i]);
    return this;
  }
  f64c(v) {
    this.code.push(OP.f64_const);
    f64Tmp[0] = v;
    for (let i = 0; i < 8; i++) this.code.push(f64Bytes[i]);
    return this;
  }
  get(i) { this.code.push(OP.lget); uleb(this.code, i); return this; }
  set(i) { this.code.push(OP.lset); uleb(this.code, i); return this; }
  tee(i) { this.code.push(OP.ltee); uleb(this.code, i); return this; }
  mem(op, align, off = 0) { this.code.push(op); uleb(this.code, align); uleb(this.code, off); return this; }
  ld32(off = 0) { return this.mem(OP.i32_load, 2, off); }
  ld32u(off = 0) { return this.mem(OP.i32_load, 0, off); } // unaligned-safe i32.load
  ld64u(off = 0) { return this.mem(OP.i64_load, 0, off); } // unaligned-safe i64.load
  ldv128u(off = 0) { this.code.push(0xfd, 0x00); uleb(this.code, 0); uleb(this.code, off); return this; }
  simdOp(subOp) { this.code.push(0xfd); uleb(this.code, subOp); return this; }
  ld16u(off = 0) { return this.mem(OP.i32_load16_u, 1, off); }
  ld8u(off = 0) { return this.mem(OP.i32_load8_u, 0, off); }
  ldf32(off = 0) { return this.mem(OP.f32_load, 2, off); }
  ldf64(off = 0) { return this.mem(OP.f64_load, 3, off); }
  st32(off = 0) { return this.mem(OP.i32_store, 2, off); }
  st32u(off = 0) { return this.mem(OP.i32_store, 0, off); }
  st16(off = 0) { return this.mem(OP.i32_store16, 1, off); }
  st8(off = 0) { return this.mem(OP.i32_store8, 0, off); }
  stf32(off = 0) { return this.mem(OP.f32_store, 2, off); }
  stf64(off = 0) { return this.mem(OP.f64_store, 3, off); }
  block(t = VOID) { this.code.push(OP.block, t); return this; }
  loop(t = VOID) { this.code.push(OP.loop, t); return this; }
  if_(t = VOID) { this.code.push(OP.if_, t); return this; }
  else_() { this.code.push(OP.else_); return this; }
  end() { this.code.push(OP.end); return this; }
  br(d) { this.code.push(OP.br); uleb(this.code, d); return this; }
  brIf(d) { this.code.push(OP.br_if); uleb(this.code, d); return this; }

  encodeBody() {
    const groups = [];
    for (const t of this.locals) {
      if (groups.length && groups[groups.length - 1][1] === t) groups[groups.length - 1][0]++;
      else groups.push([1, t]);
    }
    const body = [];
    uleb(body, groups.length);
    for (const [cnt, t] of groups) { uleb(body, cnt); body.push(t); }
    for (let i = 0; i < this.code.length; i++) body.push(this.code[i]);
    body.push(OP.end);
    const wrapped = [];
    uleb(wrapped, body.length);
    for (let i = 0; i < body.length; i++) wrapped.push(body[i]);
    return wrapped;
  }
}

function section(id, payload) {
  const out = [id];
  uleb(out, payload.length);
  for (let i = 0; i < payload.length; i++) out.push(payload[i]);
  return out;
}

function encStr(s) {
  const out = [s.length];
  for (let i = 0; i < s.length; i++) out.push(s.charCodeAt(i));
  return out;
}

// Fast WASM SIMD128 16-byte + 8-byte i64 + 4-byte i32 match extension loop (with early-exit ctz byte-tail!)
function emitFastMatchLoop(b, dataPtr, p1, p2, l, maxL, tmp, tmp64) {
  b.block();
    // 16-byte SIMD128 loop while l + 16 <= maxL
    b.block().loop();
      b.get(l).i32c(16).op(OP.i32_add).get(maxL).op(OP.i32_gt_s).brIf(1);
      b.get(dataPtr).get(p1).get(l).op(OP.i32_add).op(OP.i32_add).ldv128u(0)
        .get(dataPtr).get(p2).get(l).op(OP.i32_add).op(OP.i32_add).ldv128u(0)
        .simdOp(0x23) // i8x16.eq
        .simdOp(0x64) // i8x16.bitmask
        .i32c(0xffff).op(OP.i32_xor).tee(tmp);
      b.if_();
        b.get(l).get(tmp).op(OP.i32_ctz).op(OP.i32_add).set(l);
        b.br(3);
      b.end();
      b.get(l).i32c(16).op(OP.i32_add).set(l);
      b.br(0);
    b.end().end();
    if (tmp64 !== undefined) {
      // 8-byte check if l + 8 <= maxL
      b.get(l).i32c(8).op(OP.i32_add).get(maxL).op(OP.i32_le_s).if_();
        b.get(dataPtr).get(p1).get(l).op(OP.i32_add).op(OP.i32_add).ld64u(0)
          .get(dataPtr).get(p2).get(l).op(OP.i32_add).op(OP.i32_add).ld64u(0)
          .op(OP.i64_xor).tee(tmp64).op(OP.i64_eqz).if_();
          b.get(l).i32c(8).op(OP.i32_add).set(l);
        b.else_();
          b.get(l).get(tmp64).op(OP.i64_ctz).op(OP.i32_wrap_i64).i32c(3).op(OP.i32_shr_u).op(OP.i32_add).set(l);
          b.br(2);
        b.end();
      b.end();
    }
    // 4-byte check
    b.block().loop();
      b.get(l).i32c(4).op(OP.i32_add).get(maxL).op(OP.i32_gt_s).brIf(1);
      b.get(dataPtr).get(p1).get(l).op(OP.i32_add).op(OP.i32_add).ld32u(0)
        .get(dataPtr).get(p2).get(l).op(OP.i32_add).op(OP.i32_add).ld32u(0)
        .op(OP.i32_xor).tee(tmp);
      b.if_();
        b.get(l).get(tmp).op(OP.i32_ctz).i32c(3).op(OP.i32_shr_u).op(OP.i32_add).set(l);
        b.br(3);
      b.end();
      b.get(l).i32c(4).op(OP.i32_add).set(l);
      b.br(0);
    b.end().end();
    // Tail bytes (at most 3 bytes)
    b.block().loop();
      b.get(l).get(maxL).op(OP.i32_ge_s).brIf(1);
      b.get(dataPtr).get(p1).get(l).op(OP.i32_add).op(OP.i32_add).ld8u(0)
        .get(dataPtr).get(p2).get(l).op(OP.i32_add).op(OP.i32_add).ld8u(0).op(OP.i32_ne).brIf(1);
      b.get(l).i32c(1).op(OP.i32_add).set(l);
      b.br(0);
    b.end().end();
  b.end();
}

// Fixed static memory offsets (all 8-byte aligned!)
export const MEM = {
  LEN_BUCKET: 0,           // u8[259]
  LEN_SYM: 264,            // u16[259]
  LEN_EXTRA: 784,          // u8[259]
  B_LO: 1048,              // i32[29]
  B_HI: 1168,              // i32[29]
  LOG2: 1288,              // u8[33]
  DIST_SYM: 1328,          // u8[32769]
  DIST_EBITS: 34104,       // u8[30]
  LIT_COST: 34144,         // f64[286]
  BUCKET_COST: 36432,      // f64[29]
  DIST_SYM_COST: 36664,    // f64[30]
  RMQ_V: 36904,            // f64[6 * 512] = 24576 B (level*4096 + idx*8)
  RMQ_A: 61480,            // i32[6 * 512] = 12288 B (level*2048 + idx*4)
  REC_SUBLEN: 73768,       // u16[260]
  REC_ALTLEN: 74296,       // u16[32]
  REC_ALTDIST: 74360,      // u16[32]
  PROBES: 74424,           // i32[64]
  LL_COUNTS: 74680,        // u32[286]
  D_COUNTS: 75824,         // u32[30]
  ROOT4: 75968,            // i32[65536] = 262144
  SON: 338112,             // i32[131072] = 524288
  HEAD3: 862400,           // i32[32768] = 131072
  PREV3: 993472,           // i32[65536] = 262144
  PH_HEAD1: 1255616,       // i32[65536] = 262144
  PH_PREV1: 1517760,       // i32[65536] = 262144
  PH_HEADB: 1779904,       // i32[65536] = 262144
  PH_PREVB: 2042048,       // i32[65536] = 262144
  BASE_DYN: 2304192,       // Dynamic per-image buffers start here (~2.2 MiB)
};

// Function 0: backwardDP
function buildBackwardDPFunc() {
  const b = new CodeBuilder([I32, I32, I32, I32, I32, I32, I32, I32, I32, I32, I32, I32]);
  const inStart = 0, inEnd = 1, dataPtr = 2, offsetsPtr = 3, edgesPtr = 4;
  const dpCostPtr = 5, dpLenPtr = 6, dpDistPtr = 7;
  const outLitsPtr = 8, outDistsPtr = 9, outPosPtr = 10, wantPos = 11;

  const L = b.loc(I32), i = b.loc(I32), absPos = b.loc(I32), maxRem = b.loc(I32);
  const s = b.loc(I32), e = b.loc(I32), p = b.loc(I32), prevHi = b.loc(I32);
  const packed = b.loc(I32), tag = b.loc(I32), dist = b.loc(I32), al = b.loc(I32);
  const segLo = b.loc(I32), segHi = b.loc(I32), bStart = b.loc(I32), bEnd = b.loc(I32), bk = b.loc(I32);
  const blo = b.loc(I32), bhi = b.loc(I32), a = b.loc(I32), c = b.loc(I32);
  const minPos = b.loc(I32), lg = b.loc(I32), span = b.loc(I32);
  const i1 = b.loc(I32), i2 = b.loc(I32), rvOff = b.loc(I32), raOff = b.loc(I32);
  const bestL = b.loc(I32), bestD = b.loc(I32), idx = b.loc(I32), r = b.loc(I32);
  const a1 = b.loc(I32), a2 = b.loc(I32), a3 = b.loc(I32), a4 = b.loc(I32);
  const cur = b.loc(I32), tok = b.loc(I32), sym = b.loc(I32);

  const bestC = b.loc(I32), dc = b.loc(I32), bc = b.loc(I32), minVal = b.loc(I32), cand = b.loc(I32);
  const v1 = b.loc(I32), v2 = b.loc(I32), v3 = b.loc(I32), v4 = b.loc(I32), rv = b.loc(I32);

  b.get(inEnd).get(inStart).op(OP.i32_sub).set(L);

  b.i32c(0).set(i);
  b.loop().block();
    b.get(i).i32c(3072).op(OP.i32_ge_s).brIf(0);
    b.get(i).i32c(2).op(OP.i32_shl).i32c(0x70000000).st32(MEM.RMQ_V);
    b.get(i).i32c(1).op(OP.i32_add).set(i);
    b.br(1);
  b.end().end();

  b.get(dpCostPtr).get(L).i32c(2).op(OP.i32_shl).op(OP.i32_add).i32c(0).st32(0);
  b.get(L).i32c(511).op(OP.i32_and).set(idx);
  for (let lv = 0; lv < 6; lv++) {
    b.get(idx).i32c(2).op(OP.i32_shl).i32c(0).st32(MEM.RMQ_V + lv * 2048);
    b.get(idx).i32c(2).op(OP.i32_shl).get(L).st32(MEM.RMQ_A + lv * 2048);
  }

  b.get(L).i32c(1).op(OP.i32_sub).set(i);
  b.block().loop();
    b.get(i).i32c(0).op(OP.i32_lt_s).brIf(1);
    b.get(inStart).get(i).op(OP.i32_add).set(absPos);

    b.get(dataPtr).get(absPos).op(OP.i32_add).ld8u(0).i32c(2).op(OP.i32_shl).ld32(MEM.LIT_COST)
      .get(dpCostPtr).get(i).i32c(1).op(OP.i32_add).i32c(2).op(OP.i32_shl).op(OP.i32_add).ld32(0)
      .op(OP.i32_add).set(bestC);
    b.i32c(1).set(bestL);
    b.i32c(0).set(bestD);

    b.get(L).get(i).op(OP.i32_sub).tee(maxRem);
    b.i32c(3).op(OP.i32_ge_s).if_();
      b.get(offsetsPtr).get(absPos).i32c(2).op(OP.i32_shl).op(OP.i32_add).tee(p).ld32(0).set(s);
      b.get(p).ld32(4).set(e);
      b.i32c(2).set(prevHi);
      b.get(s).set(p);

      b.block().loop();
        b.get(p).get(e).op(OP.i32_ge_s).brIf(1);
        b.get(edgesPtr).get(p).i32c(2).op(OP.i32_shl).op(OP.i32_add).ld32(0).tee(packed);
        b.i32c(16).op(OP.i32_shr_u).set(tag);
        b.get(packed).i32c(0xffff).op(OP.i32_and).set(dist);

        b.get(tag).i32c(0x8000).op(OP.i32_and).if_();
          b.get(tag).i32c(0x7fff).op(OP.i32_and).set(al);
          b.get(al).get(maxRem).op(OP.i32_gt_s).if_();
            b.get(maxRem).set(al);
          b.end();
          b.get(al).i32c(3).op(OP.i32_ge_s).if_();
            b.get(al).ld8u(MEM.LEN_BUCKET).i32c(2).op(OP.i32_shl).ld32(MEM.BUCKET_COST)
              .get(dist).ld8u(MEM.DIST_SYM).i32c(2).op(OP.i32_shl).ld32(MEM.DIST_SYM_COST)
              .op(OP.i32_add)
              .get(dpCostPtr).get(i).get(al).op(OP.i32_add).i32c(2).op(OP.i32_shl).op(OP.i32_add).ld32(0)
              .op(OP.i32_add).tee(cand);
            b.get(bestC).op(OP.i32_lt_u).if_();
              b.get(cand).set(bestC);
              b.get(al).set(bestL);
              b.get(dist).set(bestD);
            b.end();
          b.end();
        b.else_();
          b.get(tag).i32c(0x4000).op(OP.i32_and).if_();
            b.i32c(3).set(segLo);
            b.get(tag).i32c(0x3fff).op(OP.i32_and).set(al);
          b.else_();
            b.get(prevHi).i32c(1).op(OP.i32_add).set(segLo);
            b.get(tag).tee(al).set(prevHi);
          b.end();
          b.get(segLo).get(maxRem).op(OP.i32_le_s).if_();
            b.get(al).get(maxRem).get(al).get(maxRem).op(OP.i32_lt_s).op(OP.select).set(segHi);
            b.get(dist).ld8u(MEM.DIST_SYM).i32c(2).op(OP.i32_shl).ld32(MEM.DIST_SYM_COST).set(dc);
            b.get(segLo).ld8u(MEM.LEN_BUCKET).set(bStart);
            b.get(segHi).ld8u(MEM.LEN_BUCKET).set(bEnd);
            b.get(bStart).set(bk);

            b.block().loop();
              b.get(bk).get(bEnd).op(OP.i32_gt_s).brIf(1);
              b.get(bk).i32c(2).op(OP.i32_shl).ld32(MEM.B_LO).set(blo);
              b.get(bk).i32c(2).op(OP.i32_shl).ld32(MEM.B_HI).set(bhi);
              b.get(segLo).get(blo).get(segLo).get(blo).op(OP.i32_gt_s).op(OP.select).set(a);
              b.get(segHi).get(bhi).get(segHi).get(bhi).op(OP.i32_lt_s).op(OP.select).set(c);
              b.get(bk).i32c(2).op(OP.i32_shl).ld32(MEM.BUCKET_COST).get(dc).op(OP.i32_add).set(bc);

              b.get(a).get(c).op(OP.i32_eq).if_();
                b.get(i).get(a).op(OP.i32_add).tee(minPos);
                b.i32c(2).op(OP.i32_shl).get(dpCostPtr).op(OP.i32_add).ld32(0).set(minVal);
              b.else_();
                b.get(c).get(a).op(OP.i32_sub).i32c(1).op(OP.i32_add).ld8u(MEM.LOG2).tee(lg);
                b.i32c(1).get(lg).op(OP.i32_shl).set(span);
                b.i32c(11).op(OP.i32_shl).i32c(MEM.RMQ_V).op(OP.i32_add).set(rvOff);
                b.get(lg).i32c(11).op(OP.i32_shl).i32c(MEM.RMQ_A).op(OP.i32_add).set(raOff);
                b.get(i).get(a).op(OP.i32_add).i32c(511).op(OP.i32_and).set(i1);
                b.get(i).get(c).op(OP.i32_add).get(span).op(OP.i32_sub).i32c(1).op(OP.i32_add).i32c(511).op(OP.i32_and).set(i2);
                b.get(rvOff).get(i1).i32c(2).op(OP.i32_shl).op(OP.i32_add).ld32(0).tee(minVal);
                b.get(rvOff).get(i2).i32c(2).op(OP.i32_shl).op(OP.i32_add).ld32(0).tee(rv);
                b.op(OP.i32_le_u).if_();
                  b.get(raOff).get(i1).i32c(2).op(OP.i32_shl).op(OP.i32_add).ld32(0).set(minPos);
                b.else_();
                  b.get(rv).set(minVal);
                  b.get(raOff).get(i2).i32c(2).op(OP.i32_shl).op(OP.i32_add).ld32(0).set(minPos);
                b.end();
              b.end();

              b.get(bc).get(minVal).op(OP.i32_add).tee(cand);
              b.get(bestC).op(OP.i32_lt_u).if_();
                b.get(cand).set(bestC);
                b.get(minPos).get(i).op(OP.i32_sub).set(bestL);
                b.get(dist).set(bestD);
              b.end();

              b.get(bk).i32c(1).op(OP.i32_add).set(bk);
              b.br(0);
            b.end().end();
          b.end();
        b.end();

        b.get(p).i32c(1).op(OP.i32_add).set(p);
        b.br(0);
      b.end().end();
    b.end();

    b.get(dpCostPtr).get(i).i32c(2).op(OP.i32_shl).op(OP.i32_add).get(bestC).st32(0);
    b.get(dpLenPtr).get(i).i32c(1).op(OP.i32_shl).op(OP.i32_add).get(bestL).st16(0);
    b.get(dpDistPtr).get(i).i32c(1).op(OP.i32_shl).op(OP.i32_add).get(bestD).st16(0);

    b.get(i).i32c(511).op(OP.i32_and).set(idx);
    b.get(idx).i32c(2).op(OP.i32_shl).get(bestC).st32(MEM.RMQ_V);
    b.get(idx).i32c(2).op(OP.i32_shl).get(i).st32(MEM.RMQ_A);

    b.get(i).i32c(1).op(OP.i32_add).i32c(511).op(OP.i32_and).set(r);
    b.get(bestC).get(r).i32c(2).op(OP.i32_shl).ld32(MEM.RMQ_V).tee(rv).op(OP.i32_le_u).if_();
      b.get(bestC).set(v1); b.get(i).set(a1);
    b.else_();
      b.get(rv).set(v1); b.get(r).i32c(2).op(OP.i32_shl).ld32(MEM.RMQ_A).set(a1);
    b.end();
    b.get(idx).i32c(2).op(OP.i32_shl).get(v1).st32(MEM.RMQ_V + 2048);
    b.get(idx).i32c(2).op(OP.i32_shl).get(a1).st32(MEM.RMQ_A + 2048);

    b.get(i).i32c(2).op(OP.i32_add).i32c(511).op(OP.i32_and).set(r);
    b.get(v1).get(r).i32c(2).op(OP.i32_shl).ld32(MEM.RMQ_V + 2048).tee(rv).op(OP.i32_le_u).if_();
      b.get(v1).set(v2); b.get(a1).set(a2);
    b.else_();
      b.get(rv).set(v2); b.get(r).i32c(2).op(OP.i32_shl).ld32(MEM.RMQ_A + 2048).set(a2);
    b.end();
    b.get(idx).i32c(2).op(OP.i32_shl).get(v2).st32(MEM.RMQ_V + 4096);
    b.get(idx).i32c(2).op(OP.i32_shl).get(a2).st32(MEM.RMQ_A + 4096);

    b.get(i).i32c(4).op(OP.i32_add).i32c(511).op(OP.i32_and).set(r);
    b.get(v2).get(r).i32c(2).op(OP.i32_shl).ld32(MEM.RMQ_V + 4096).tee(rv).op(OP.i32_le_u).if_();
      b.get(v2).set(v3); b.get(a2).set(a3);
    b.else_();
      b.get(rv).set(v3); b.get(r).i32c(2).op(OP.i32_shl).ld32(MEM.RMQ_A + 4096).set(a3);
    b.end();
    b.get(idx).i32c(2).op(OP.i32_shl).get(v3).st32(MEM.RMQ_V + 6144);
    b.get(idx).i32c(2).op(OP.i32_shl).get(a3).st32(MEM.RMQ_A + 6144);

    b.get(i).i32c(8).op(OP.i32_add).i32c(511).op(OP.i32_and).set(r);
    b.get(v3).get(r).i32c(2).op(OP.i32_shl).ld32(MEM.RMQ_V + 6144).tee(rv).op(OP.i32_le_u).if_();
      b.get(v3).set(v4); b.get(a3).set(a4);
    b.else_();
      b.get(rv).set(v4); b.get(r).i32c(2).op(OP.i32_shl).ld32(MEM.RMQ_A + 6144).set(a4);
    b.end();
    b.get(idx).i32c(2).op(OP.i32_shl).get(v4).st32(MEM.RMQ_V + 8192);
    b.get(idx).i32c(2).op(OP.i32_shl).get(a4).st32(MEM.RMQ_A + 8192);

    b.get(i).i32c(16).op(OP.i32_add).i32c(511).op(OP.i32_and).set(r);
    b.get(v4).get(r).i32c(2).op(OP.i32_shl).ld32(MEM.RMQ_V + 8192).tee(rv).op(OP.i32_le_u).if_();
      b.get(idx).i32c(2).op(OP.i32_shl).get(v4).st32(MEM.RMQ_V + 10240);
      b.get(idx).i32c(2).op(OP.i32_shl).get(a4).st32(MEM.RMQ_A + 10240);
    b.else_();
      b.get(idx).i32c(2).op(OP.i32_shl).get(rv).st32(MEM.RMQ_V + 10240);
      b.get(idx).i32c(2).op(OP.i32_shl).get(r).i32c(2).op(OP.i32_shl).ld32(MEM.RMQ_A + 8192).st32(MEM.RMQ_A + 10240);
    b.end();

    b.get(i).i32c(1).op(OP.i32_sub).set(i);
    b.br(0);
  b.end().end();

  b.i32c(0).set(i);
  b.block().loop();
    b.get(i).i32c(286).op(OP.i32_ge_s).brIf(1);
    b.get(i).i32c(2).op(OP.i32_shl).i32c(0).st32(MEM.LL_COUNTS);
    b.get(i).i32c(1).op(OP.i32_add).set(i);
    b.br(0);
  b.end().end();
  b.i32c(0).set(i);
  b.block().loop();
    b.get(i).i32c(30).op(OP.i32_ge_s).brIf(1);
    b.get(i).i32c(2).op(OP.i32_shl).i32c(0).st32(MEM.D_COUNTS);
    b.get(i).i32c(1).op(OP.i32_add).set(i);
    b.br(0);
  b.end().end();
  b.i32c(256 * 4).i32c(1).st32(MEM.LL_COUNTS);

  b.i32c(0).set(cur);
  b.i32c(0).set(tok);
  b.block().loop();
    b.get(cur).get(L).op(OP.i32_ge_s).brIf(1);
    b.get(wantPos).if_();
      b.get(outPosPtr).get(tok).i32c(2).op(OP.i32_shl).op(OP.i32_add)
        .get(inStart).get(cur).op(OP.i32_add).st32(0);
    b.end();
    b.get(dpDistPtr).get(cur).i32c(1).op(OP.i32_shl).op(OP.i32_add).ld16u(0).tee(dist);
    b.op(OP.i32_eqz).if_();
      b.get(dataPtr).get(inStart).get(cur).op(OP.i32_add).op(OP.i32_add).ld8u(0).set(sym);
      b.get(outLitsPtr).get(tok).i32c(1).op(OP.i32_shl).op(OP.i32_add).get(sym).st16(0);
      b.get(outDistsPtr).get(tok).i32c(1).op(OP.i32_shl).op(OP.i32_add).i32c(0).st16(0);
      b.get(sym).i32c(2).op(OP.i32_shl).tee(p)
        .get(p).ld32(MEM.LL_COUNTS).i32c(1).op(OP.i32_add).st32(MEM.LL_COUNTS);
      b.get(cur).i32c(1).op(OP.i32_add).set(cur);
    b.else_();
      b.get(dpLenPtr).get(cur).i32c(1).op(OP.i32_shl).op(OP.i32_add).ld16u(0).set(al);
      b.get(outLitsPtr).get(tok).i32c(1).op(OP.i32_shl).op(OP.i32_add).get(al).st16(0);
      b.get(outDistsPtr).get(tok).i32c(1).op(OP.i32_shl).op(OP.i32_add).get(dist).st16(0);
      b.get(al).i32c(1).op(OP.i32_shl).ld16u(MEM.LEN_SYM).i32c(2).op(OP.i32_shl).tee(p)
        .get(p).ld32(MEM.LL_COUNTS).i32c(1).op(OP.i32_add).st32(MEM.LL_COUNTS);
      b.get(dist).ld8u(MEM.DIST_SYM).i32c(2).op(OP.i32_shl).tee(p)
        .get(p).ld32(MEM.D_COUNTS).i32c(1).op(OP.i32_add).st32(MEM.D_COUNTS);
      b.get(cur).get(al).op(OP.i32_add).set(cur);
    b.end();
    b.get(tok).i32c(1).op(OP.i32_add).set(tok);
    b.br(0);
  b.end().end();

  b.get(tok);
  return b;
}

// Function 1: buildGraph (with 4-byte unaligned i32 match loops!)
function buildGraphFunc() {
  const b = new CodeBuilder([I32, I32, I32, I32, I32, I32, I32, I32, I32, I32, I32, I32, I32]);
  const N = 0, bpp = 1, btDepth = 2, hc3Chain = 3, phraseSteps = 4, nProbes = 5, altMaskFilter = 6;
  const dataPtr = 7, same1Ptr = 8, sameBppPtr = 9, offsetsPtr = 10, edgesPtr = 11, maxEdges = 12;

  const i = b.loc(I32), pos = b.loc(I32), maxL = b.loc(I32), slot = b.loc(I32);
  const b0 = b.loc(I32), b1 = b.loc(I32), b2 = b.loc(I32), b3 = b.loc(I32);
  const minPos = b.loc(I32), fastD = b.loc(I32), eLen = b.loc(I32);
  const recBestLen = b.loc(I32), recAltMask = b.loc(I32);
  const s1 = b.loc(I32), sb = b.loc(I32), pi = b.loc(I32), d = b.loc(I32), mp = b.loc(I32);
  const l = b.loc(I32), sm = b.loc(I32), j = b.loc(I32), re = b.loc(I32), ph = b.loc(I32);
  const p = b.loc(I32), steps = b.loc(I32), candStart = b.loc(I32), next = b.loc(I32), runSpan = b.loc(I32);
  const h3 = b.loc(I32), h4 = b.loc(I32), cur = b.loc(I32), ptr0 = b.loc(I32), ptr1 = b.loc(I32);
  const len0 = b.loc(I32), len1 = b.loc(I32), depth = b.loc(I32), cs = b.loc(I32);
  const k = b.loc(I32), segDS = b.loc(I32), ds = b.loc(I32), mask = b.loc(I32), al = b.loc(I32);
  const bit = b.loc(I32), recLenArg = b.loc(I32), recDistArg = b.loc(I32), tmp = b.loc(I32), tmp64 = b.loc(I64);

  const emitRecordMatch = () => {
    b.get(recDistArg).ld8u(MEM.DIST_SYM).set(ds);
    b.i32c(1).get(ds).op(OP.i32_shl).set(bit);
    b.get(recAltMask).get(bit).op(OP.i32_and).op(OP.i32_eqz).if_();
      b.get(recAltMask).get(bit).op(OP.i32_or).set(recAltMask);
      b.get(ds).i32c(1).op(OP.i32_shl).get(recLenArg).st16(MEM.REC_ALTLEN);
      b.get(ds).i32c(1).op(OP.i32_shl).get(recDistArg).st16(MEM.REC_ALTDIST);
    b.else_();
      b.get(ds).i32c(1).op(OP.i32_shl).ld16u(MEM.REC_ALTLEN).set(tmp);
      b.get(recLenArg).get(tmp).op(OP.i32_gt_s)
        .get(recLenArg).get(tmp).op(OP.i32_eq)
        .get(recDistArg).get(ds).i32c(1).op(OP.i32_shl).ld16u(MEM.REC_ALTDIST).op(OP.i32_lt_s)
        .op(OP.i32_and).op(OP.i32_or).if_();
          b.get(ds).i32c(1).op(OP.i32_shl).get(recLenArg).st16(MEM.REC_ALTLEN);
          b.get(ds).i32c(1).op(OP.i32_shl).get(recDistArg).st16(MEM.REC_ALTDIST);
      b.end();
    b.end();
    b.get(recLenArg).get(recBestLen).op(OP.i32_gt_s).if_();
      b.get(recBestLen).i32c(1).op(OP.i32_add).i32c(3).get(recBestLen).i32c(3).op(OP.i32_ge_s).op(OP.select).set(k);
      b.block().loop();
        b.get(k).get(recLenArg).op(OP.i32_gt_s).brIf(1);
        b.get(k).i32c(1).op(OP.i32_shl).get(recDistArg).st16(MEM.REC_SUBLEN);
        b.get(k).i32c(1).op(OP.i32_add).set(k);
        b.br(0);
      b.end().end();
      b.get(recBestLen).i32c(3).op(OP.i32_ge_s).if_();
        b.get(recBestLen).set(k);
        b.block().loop();
          b.get(k).i32c(3).op(OP.i32_lt_s).brIf(1);
          b.get(recDistArg).get(k).i32c(1).op(OP.i32_shl).ld16u(MEM.REC_SUBLEN).op(OP.i32_ge_s).brIf(1);
          b.get(k).i32c(1).op(OP.i32_shl).get(recDistArg).st16(MEM.REC_SUBLEN);
          b.get(k).i32c(1).op(OP.i32_sub).set(k);
          b.br(0);
        b.end().end();
      b.end();
      b.get(recLenArg).set(recBestLen);
    b.else_();
      b.get(recDistArg).get(recLenArg).i32c(1).op(OP.i32_shl).ld16u(MEM.REC_SUBLEN).op(OP.i32_lt_s).if_();
        b.get(recLenArg).set(k);
        b.block().loop();
          b.get(k).i32c(3).op(OP.i32_lt_s).brIf(1);
          b.get(recDistArg).get(k).i32c(1).op(OP.i32_shl).ld16u(MEM.REC_SUBLEN).op(OP.i32_ge_s).brIf(1);
          b.get(k).i32c(1).op(OP.i32_shl).get(recDistArg).st16(MEM.REC_SUBLEN);
          b.get(k).i32c(1).op(OP.i32_sub).set(k);
          b.br(0);
        b.end().end();
      b.end();
    b.end();
  };

  // Precompute same1 and sameBpp
  b.get(N).i32c(0).op(OP.i32_gt_s).if_();
    b.get(same1Ptr).get(N).i32c(1).op(OP.i32_sub).i32c(1).op(OP.i32_shl).op(OP.i32_add).i32c(1).st16(0);
    b.get(N).i32c(2).op(OP.i32_sub).set(i);
    b.block().loop();
      b.get(i).i32c(0).op(OP.i32_lt_s).brIf(1);
      b.get(dataPtr).get(i).op(OP.i32_add).ld8u(0)
        .get(dataPtr).get(i).op(OP.i32_add).ld8u(1).op(OP.i32_eq).if_();
        b.get(same1Ptr).get(i).i32c(1).op(OP.i32_add).i32c(1).op(OP.i32_shl).op(OP.i32_add).ld16u(0).tee(tmp);
        b.i32c(65535).op(OP.i32_lt_s).if_();
          b.get(tmp).i32c(1).op(OP.i32_add).set(tmp);
        b.end();
        b.get(same1Ptr).get(i).i32c(1).op(OP.i32_shl).op(OP.i32_add).get(tmp).st16(0);
      b.else_();
        b.get(same1Ptr).get(i).i32c(1).op(OP.i32_shl).op(OP.i32_add).i32c(1).st16(0);
      b.end();
      b.get(i).i32c(1).op(OP.i32_sub).set(i);
      b.br(0);
    b.end().end();

    b.get(bpp).i32c(1).op(OP.i32_gt_s).if_();
      b.get(N).get(bpp).op(OP.i32_sub).set(i);
      b.get(i).i32c(0).op(OP.i32_lt_s).if_(); b.i32c(0).set(i); b.end();
      b.block().loop();
        b.get(i).get(N).op(OP.i32_ge_s).brIf(1);
        b.get(sameBppPtr).get(i).i32c(1).op(OP.i32_shl).op(OP.i32_add).i32c(0).st16(0);
        b.get(i).i32c(1).op(OP.i32_add).set(i);
        b.br(0);
      b.end().end();
      b.get(N).i32c(1).op(OP.i32_sub).get(bpp).op(OP.i32_sub).set(i);
      b.block().loop();
        b.get(i).i32c(0).op(OP.i32_lt_s).brIf(1);
        b.get(dataPtr).get(i).op(OP.i32_add).ld8u(0)
          .get(dataPtr).get(i).get(bpp).op(OP.i32_add).op(OP.i32_add).ld8u(0).op(OP.i32_eq).if_();
          b.get(sameBppPtr).get(i).i32c(1).op(OP.i32_add).i32c(1).op(OP.i32_shl).op(OP.i32_add).ld16u(0).tee(tmp);
          b.i32c(65535).op(OP.i32_lt_s).if_();
            b.get(tmp).i32c(1).op(OP.i32_add).set(tmp);
          b.end();
          b.get(sameBppPtr).get(i).i32c(1).op(OP.i32_shl).op(OP.i32_add).get(tmp).st16(0);
        b.else_();
          b.get(sameBppPtr).get(i).i32c(1).op(OP.i32_shl).op(OP.i32_add).i32c(0).st16(0);
        b.end();
        b.get(i).i32c(1).op(OP.i32_sub).set(i);
        b.br(0);
      b.end().end();
    b.end();
  b.end();

  // Fill ROOT4..PH_PREVB with -1
  b.i32c(0).set(i);
  b.block().loop();
    b.get(i).i32c(557056).op(OP.i32_ge_s).brIf(1);
    b.get(i).i32c(2).op(OP.i32_shl).i32c(-1).st32(MEM.ROOT4);
    b.get(i).i32c(1).op(OP.i32_add).set(i);
    b.br(0);
  b.end().end();

  b.i32c(0).set(eLen);
  b.i32c(0).set(pos);

  b.block().loop();
    b.get(pos).get(N).op(OP.i32_ge_s).brIf(1);
    b.get(offsetsPtr).get(pos).i32c(2).op(OP.i32_shl).op(OP.i32_add).get(eLen).st32(0);

    b.get(N).get(pos).op(OP.i32_sub).tee(tmp);
    b.i32c(258).get(tmp).i32c(258).op(OP.i32_lt_s).op(OP.select).set(maxL);
    b.get(pos).i32c(65535).op(OP.i32_and).set(slot);

    // Run-end phrase hashes
    b.get(pos).i32c(3).op(OP.i32_ge_s)
      .get(pos).i32c(2).op(OP.i32_add).get(N).op(OP.i32_lt_s).op(OP.i32_and).if_();
      b.get(dataPtr).get(pos).op(OP.i32_add).set(tmp);
      b.get(tmp).ld8u(0).get(tmp).i32c(1).op(OP.i32_sub).ld8u(0).op(OP.i32_ne).if_();
        b.get(tmp).i32c(1).op(OP.i32_sub).ld8u(0).get(tmp).i32c(2).op(OP.i32_sub).ld8u(0).op(OP.i32_eq)
          .get(tmp).i32c(2).op(OP.i32_sub).ld8u(0).get(tmp).i32c(3).op(OP.i32_sub).ld8u(0).op(OP.i32_eq)
          .op(OP.i32_and).if_();
            b.get(tmp).i32c(1).op(OP.i32_sub).ld8u(0).i32c(24).op(OP.i32_shl)
              .get(tmp).ld8u(0).i32c(16).op(OP.i32_shl).op(OP.i32_or)
              .get(tmp).ld8u(1).i32c(8).op(OP.i32_shl).op(OP.i32_or)
              .get(tmp).ld8u(2).op(OP.i32_or)
              .i32c(-1640531535).op(OP.i32_mul).i32c(16).op(OP.i32_shr_u).set(ph);
            b.get(slot).i32c(2).op(OP.i32_shl).get(ph).i32c(2).op(OP.i32_shl).ld32(MEM.PH_HEAD1).st32(MEM.PH_PREV1);
            b.get(ph).i32c(2).op(OP.i32_shl).get(pos).st32(MEM.PH_HEAD1);
        b.end();
      b.end();
    b.end();

    b.get(bpp).i32c(1).op(OP.i32_gt_s)
      .get(pos).get(bpp).i32c(3).op(OP.i32_mul).op(OP.i32_ge_s).op(OP.i32_and)
      .get(pos).i32c(2).op(OP.i32_add).get(N).op(OP.i32_lt_s).op(OP.i32_and).if_();
      b.get(dataPtr).get(pos).op(OP.i32_add).set(tmp);
      b.get(tmp).ld8u(0).get(tmp).get(bpp).op(OP.i32_sub).ld8u(0).op(OP.i32_ne).if_();
        b.get(tmp).i32c(1).op(OP.i32_sub).ld8u(0).get(tmp).i32c(1).op(OP.i32_sub).get(bpp).op(OP.i32_sub).ld8u(0).op(OP.i32_eq)
          .get(tmp).i32c(2).op(OP.i32_sub).ld8u(0).get(tmp).i32c(2).op(OP.i32_sub).get(bpp).op(OP.i32_sub).ld8u(0).op(OP.i32_eq).op(OP.i32_and)
          .get(tmp).get(bpp).op(OP.i32_sub).ld8u(0).get(tmp).get(bpp).i32c(1).op(OP.i32_shl).op(OP.i32_sub).ld8u(0).op(OP.i32_eq).op(OP.i32_and).if_();
            b.get(tmp).get(bpp).op(OP.i32_sub).ld8u(0).i32c(24).op(OP.i32_shl)
              .get(tmp).get(bpp).op(OP.i32_sub).ld8u(1).i32c(16).op(OP.i32_shl).op(OP.i32_or)
              .get(tmp).ld8u(0).i32c(8).op(OP.i32_shl).op(OP.i32_or)
              .get(tmp).ld8u(1).op(OP.i32_or)
              .i32c(-1640531535).op(OP.i32_mul).i32c(16).op(OP.i32_shr_u).set(ph);
            b.get(slot).i32c(2).op(OP.i32_shl).get(ph).i32c(2).op(OP.i32_shl).ld32(MEM.PH_HEADB).st32(MEM.PH_PREVB);
            b.get(ph).i32c(2).op(OP.i32_shl).get(pos).st32(MEM.PH_HEADB);
        b.end();
      b.end();
    b.end();

    b.block();
      b.get(maxL).i32c(3).op(OP.i32_lt_s).brIf(0);

      b.get(dataPtr).get(pos).op(OP.i32_add).tee(tmp).ld8u(0).set(b0);
      b.get(tmp).ld8u(1).set(b1);
      b.get(tmp).ld8u(2).set(b2);
      b.get(pos).i32c(32768).op(OP.i32_sub).i32c(0).get(pos).i32c(32768).op(OP.i32_gt_s).op(OP.select).set(minPos);
      b.get(same1Ptr).get(pos).i32c(1).op(OP.i32_shl).op(OP.i32_add).ld16u(0).set(s1);

      b.i32c(0).set(fastD);
      b.get(pos).i32c(1).op(OP.i32_ge_s)
        .get(s1).get(maxL).op(OP.i32_ge_s).op(OP.i32_and)
        .get(b0).get(dataPtr).get(pos).i32c(1).op(OP.i32_sub).op(OP.i32_add).ld8u(0).op(OP.i32_eq).op(OP.i32_and).if_();
        b.i32c(1).set(fastD);
      b.else_();
        b.get(bpp).i32c(1).op(OP.i32_gt_s)
          .get(pos).get(bpp).op(OP.i32_ge_s).op(OP.i32_and).if_();
          b.get(sameBppPtr).get(pos).get(bpp).op(OP.i32_sub).i32c(1).op(OP.i32_shl).op(OP.i32_add).ld16u(0)
            .get(maxL).op(OP.i32_ge_s).if_();
            b.get(bpp).set(fastD);
          b.end();
        b.end();
      b.end();

      b.get(fastD).i32c(0).op(OP.i32_gt_s).if_();
        b.get(eLen).i32c(2).op(OP.i32_add).get(maxEdges).op(OP.i32_lt_s).if_();
          // Tag with 0x8000 (point-edge): evaluates k=min(maxL,maxRem) in O(1)
          b.get(edgesPtr).get(eLen).i32c(2).op(OP.i32_shl).op(OP.i32_add)
            .get(maxL).i32c(0x8000).op(OP.i32_or).i32c(16).op(OP.i32_shl).get(fastD).op(OP.i32_or).st32(0);
          b.get(eLen).i32c(1).op(OP.i32_add).set(eLen);
          // On bpp > 1 monochrome runs where d=bpp ALSO matches maxL bytes, emit d=bpp too (avoids forcing rare ds0)!
          b.get(fastD).i32c(1).op(OP.i32_eq)
            .get(bpp).i32c(1).op(OP.i32_gt_s).op(OP.i32_and)
            .get(pos).get(bpp).op(OP.i32_ge_s).op(OP.i32_and).if_();
            b.get(sameBppPtr).get(pos).get(bpp).op(OP.i32_sub).i32c(1).op(OP.i32_shl).op(OP.i32_add).ld16u(0)
              .get(maxL).op(OP.i32_ge_s).if_();
              b.get(edgesPtr).get(eLen).i32c(2).op(OP.i32_shl).op(OP.i32_add)
                .get(maxL).i32c(0x8000).op(OP.i32_or).i32c(16).op(OP.i32_shl).get(bpp).op(OP.i32_or).st32(0);
              b.get(eLen).i32c(1).op(OP.i32_add).set(eLen);
            b.end();
          b.end();
        b.end();
        b.br(1);
      b.end();

      b.i32c(0).set(recBestLen);
      b.i32c(0).set(recAltMask);

      // 1. Probes
      b.i32c(0).set(pi);
      b.block().loop();
        b.get(pi).get(nProbes).op(OP.i32_ge_s).brIf(1);
        b.get(pi).i32c(2).op(OP.i32_shl).ld32(MEM.PROBES).set(d);
        b.get(pos).get(d).op(OP.i32_sub).tee(mp).i32c(0).op(OP.i32_lt_s).brIf(1);
        b.get(dataPtr).get(mp).op(OP.i32_add).tee(tmp).ld8u(0).get(b0).op(OP.i32_eq)
          .get(tmp).ld8u(1).get(b1).op(OP.i32_eq).op(OP.i32_and)
          .get(tmp).ld8u(2).get(b2).op(OP.i32_eq).op(OP.i32_and).if_();
          b.i32c(3).set(l);
          b.get(s1).i32c(3).op(OP.i32_gt_s).if_();
            b.get(same1Ptr).get(mp).i32c(1).op(OP.i32_shl).op(OP.i32_add).ld16u(0).set(sm);
            b.get(s1).get(sm).get(s1).get(sm).op(OP.i32_lt_s).op(OP.select).set(j);
            b.get(j).get(maxL).get(j).get(maxL).op(OP.i32_lt_s).op(OP.select).set(l);
          b.end();
          emitFastMatchLoop(b, dataPtr, mp, pos, l, maxL, tmp, tmp64);
          b.get(l).set(recLenArg);
          b.get(d).set(recDistArg);
          emitRecordMatch();
          b.get(l).get(maxL).op(OP.i32_eq).get(d).get(bpp).op(OP.i32_eq).op(OP.i32_and).brIf(2);
        b.end();
        b.get(pi).i32c(1).op(OP.i32_add).set(pi);
        b.br(0);
      b.end().end();

      // 2. Run-End Phrase Hash (period-1)
      b.get(s1).i32c(3).op(OP.i32_ge_s)
        .get(s1).get(maxL).op(OP.i32_lt_s).op(OP.i32_and)
        .get(pos).get(s1).op(OP.i32_add).i32c(2).op(OP.i32_add).get(N).op(OP.i32_lt_s).op(OP.i32_and).if_();
        b.get(pos).get(s1).op(OP.i32_add).set(re);
        b.get(dataPtr).get(re).op(OP.i32_add).set(tmp);
        b.get(b0).i32c(24).op(OP.i32_shl)
          .get(tmp).ld8u(0).i32c(16).op(OP.i32_shl).op(OP.i32_or)
          .get(tmp).ld8u(1).i32c(8).op(OP.i32_shl).op(OP.i32_or)
          .get(tmp).ld8u(2).op(OP.i32_or)
          .i32c(-1640531535).op(OP.i32_mul).i32c(16).op(OP.i32_shr_u).set(ph);
        b.get(ph).i32c(2).op(OP.i32_shl).ld32(MEM.PH_HEAD1).set(p);
        b.get(phraseSteps).set(steps);
        b.block().loop();
          b.get(p).i32c(0).op(OP.i32_lt_s).get(steps).i32c(0).op(OP.i32_le_s).op(OP.i32_or).brIf(1);
          b.get(p).get(s1).op(OP.i32_sub).tee(candStart).get(minPos).op(OP.i32_lt_s).brIf(1);
          b.get(candStart).get(pos).op(OP.i32_lt_s)
            .get(dataPtr).get(candStart).op(OP.i32_add).ld8u(0).get(b0).op(OP.i32_eq).op(OP.i32_and)
            .get(same1Ptr).get(candStart).i32c(1).op(OP.i32_shl).op(OP.i32_add).ld16u(0).get(s1).op(OP.i32_ge_s).op(OP.i32_and).if_();
            b.get(s1).set(l);
            emitFastMatchLoop(b, dataPtr, candStart, pos, l, maxL, tmp, tmp64);
            b.get(l).get(s1).op(OP.i32_gt_s).if_();
              b.get(l).set(recLenArg);
              b.get(pos).get(candStart).op(OP.i32_sub).set(recDistArg);
              emitRecordMatch();
            b.end();
          b.end();
          b.get(p).i32c(65535).op(OP.i32_and).i32c(2).op(OP.i32_shl).ld32(MEM.PH_PREV1).tee(next)
            .get(p).op(OP.i32_ge_s).brIf(1);
          b.get(next).set(p);
          b.get(steps).i32c(1).op(OP.i32_sub).set(steps);
          b.br(0);
        b.end().end();
      b.end();

      // 3. Run-End Phrase Hash (period-bpp)
      b.get(bpp).i32c(1).op(OP.i32_gt_s).if_();
        b.get(sameBppPtr).get(pos).i32c(1).op(OP.i32_shl).op(OP.i32_add).ld16u(0).set(sb);
        b.get(sb).get(bpp).op(OP.i32_add).set(runSpan);
        b.get(sb).get(bpp).op(OP.i32_ge_s)
          .get(runSpan).get(maxL).op(OP.i32_lt_s).op(OP.i32_and)
          .get(pos).get(runSpan).op(OP.i32_add).i32c(1).op(OP.i32_add).get(N).op(OP.i32_lt_s).op(OP.i32_and).if_();
          b.get(pos).get(runSpan).op(OP.i32_add).set(re);
          b.get(dataPtr).get(re).op(OP.i32_add).set(tmp);
          b.get(tmp).get(bpp).op(OP.i32_sub).ld8u(0).i32c(24).op(OP.i32_shl)
            .get(tmp).get(bpp).op(OP.i32_sub).ld8u(1).i32c(16).op(OP.i32_shl).op(OP.i32_or)
            .get(tmp).ld8u(0).i32c(8).op(OP.i32_shl).op(OP.i32_or)
            .get(tmp).ld8u(1).op(OP.i32_or)
            .i32c(-1640531535).op(OP.i32_mul).i32c(16).op(OP.i32_shr_u).set(ph);
          b.get(ph).i32c(2).op(OP.i32_shl).ld32(MEM.PH_HEADB).set(p);
          b.get(phraseSteps).set(steps);
          b.block().loop();
            b.get(p).i32c(0).op(OP.i32_lt_s).get(steps).i32c(0).op(OP.i32_le_s).op(OP.i32_or).brIf(1);
            b.get(p).get(runSpan).op(OP.i32_sub).tee(candStart).get(minPos).op(OP.i32_lt_s).brIf(1);
            b.get(candStart).get(pos).op(OP.i32_lt_s).if_();
              b.get(dataPtr).get(candStart).op(OP.i32_add).tee(tmp).ld8u(0).get(b0).op(OP.i32_eq)
                .get(tmp).ld8u(1).get(b1).op(OP.i32_eq).op(OP.i32_and)
                .get(tmp).ld8u(2).get(b2).op(OP.i32_eq).op(OP.i32_and)
                .get(bpp).i32c(4).op(OP.i32_lt_s)
                  .get(tmp).ld8u(3).get(dataPtr).get(pos).op(OP.i32_add).ld8u(3).op(OP.i32_eq).op(OP.i32_or).op(OP.i32_and)
                .get(sameBppPtr).get(candStart).i32c(1).op(OP.i32_shl).op(OP.i32_add).ld16u(0).get(sb).op(OP.i32_ge_s).op(OP.i32_and).if_();
                  b.get(runSpan).set(l);
                  emitFastMatchLoop(b, dataPtr, candStart, pos, l, maxL, tmp, tmp64);
                  b.get(l).get(runSpan).op(OP.i32_ge_s).if_();
                    b.get(l).set(recLenArg);
                    b.get(pos).get(candStart).op(OP.i32_sub).set(recDistArg);
                    emitRecordMatch();
                  b.end();
              b.end();
            b.end();
            b.get(p).i32c(65535).op(OP.i32_and).i32c(2).op(OP.i32_shl).ld32(MEM.PH_PREVB).tee(next)
              .get(p).op(OP.i32_ge_s).brIf(1);
            b.get(next).set(p);
            b.get(steps).i32c(1).op(OP.i32_sub).set(steps);
            b.br(0);
          b.end().end();
        b.end();
      b.end();

      // 4. HC3 near chain (fast: only needed for l=3 matches & very close d <= 4096; BT4 finds all l>=4!)
      b.get(b0).i32c(10).op(OP.i32_shl).get(b1).i32c(5).op(OP.i32_shl).op(OP.i32_xor).get(b2).op(OP.i32_xor)
        .i32c(32767).op(OP.i32_and).set(h3);
      b.get(h3).i32c(2).op(OP.i32_shl).ld32(MEM.HEAD3).set(p);
      b.get(hc3Chain).set(steps);
      b.block().loop();
        b.get(p).get(minPos).op(OP.i32_lt_s).get(steps).i32c(0).op(OP.i32_le_s).op(OP.i32_or).brIf(1);
        b.get(pos).get(p).op(OP.i32_sub).set(d);
        b.get(d).i32c(4096).op(OP.i32_gt_s).get(recBestLen).i32c(3).op(OP.i32_ge_s).op(OP.i32_and).brIf(1);
        b.get(recBestLen).get(maxL).op(OP.i32_eq)
          .get(d).get(maxL).i32c(1).op(OP.i32_shl).ld16u(MEM.REC_SUBLEN).op(OP.i32_ge_s).op(OP.i32_and).brIf(1);
        b.get(recBestLen).i32c(3).op(OP.i32_lt_s).if_();
          b.i32c(1).set(tmp);
        b.else_();
          b.get(d).get(recBestLen).i32c(1).op(OP.i32_shl).ld16u(MEM.REC_SUBLEN).op(OP.i32_lt_s).set(tmp);
        b.end();
        b.get(tmp).if_();
          b.get(dataPtr).get(p).op(OP.i32_add).tee(tmp).ld8u(0).get(b0).op(OP.i32_eq)
            .get(tmp).ld8u(1).get(b1).op(OP.i32_eq).op(OP.i32_and)
            .get(tmp).ld8u(2).get(b2).op(OP.i32_eq).op(OP.i32_and).if_();
            b.i32c(3).set(l);
            emitFastMatchLoop(b, dataPtr, p, pos, l, maxL, tmp, tmp64);
            b.get(l).set(recLenArg);
            b.get(d).set(recDistArg);
            emitRecordMatch();
            b.get(l).i32c(3).op(OP.i32_ge_s).brIf(3);
          b.end();
        b.end();
        b.get(p).i32c(65535).op(OP.i32_and).i32c(2).op(OP.i32_shl).ld32(MEM.PREV3).tee(next)
          .get(p).op(OP.i32_ge_s).brIf(1);
        b.get(next).set(p);
        b.get(steps).i32c(1).op(OP.i32_sub).set(steps);
        b.br(0);
      b.end().end();
      b.get(slot).i32c(2).op(OP.i32_shl).get(h3).i32c(2).op(OP.i32_shl).ld32(MEM.HEAD3).st32(MEM.PREV3);
      b.get(h3).i32c(2).op(OP.i32_shl).get(pos).st32(MEM.HEAD3);

      // 5. LZMA-style BT4 Binary Search Tree
      b.get(maxL).i32c(4).op(OP.i32_ge_s).if_();
        b.get(dataPtr).get(pos).op(OP.i32_add).ld8u(3).set(b3);
        b.get(b0).i32c(24).op(OP.i32_shl)
          .get(b1).i32c(16).op(OP.i32_shl).op(OP.i32_or)
          .get(b2).i32c(8).op(OP.i32_shl).op(OP.i32_or)
          .get(b3).op(OP.i32_or)
          .i32c(-1640531535).op(OP.i32_mul).i32c(16).op(OP.i32_shr_u).set(h4);
        b.get(h4).i32c(2).op(OP.i32_shl).ld32(MEM.ROOT4).set(cur);
        b.get(h4).i32c(2).op(OP.i32_shl).get(pos).st32(MEM.ROOT4);
        b.get(slot).i32c(1).op(OP.i32_shl).tee(ptr1).i32c(1).op(OP.i32_add).set(ptr0);
        b.i32c(0).set(len0);
        b.i32c(0).set(len1);
        b.get(btDepth).set(depth);

        b.block().loop();
          b.get(cur).get(minPos).op(OP.i32_lt_s).get(depth).i32c(0).op(OP.i32_le_s).op(OP.i32_or).if_();
            b.get(ptr0).i32c(2).op(OP.i32_shl).i32c(-1).st32(MEM.SON);
            b.get(ptr1).i32c(2).op(OP.i32_shl).i32c(-1).st32(MEM.SON);
            b.br(2);
          b.end();
          b.get(depth).i32c(1).op(OP.i32_sub).set(depth);

          b.get(len0).get(len1).get(len0).get(len1).op(OP.i32_lt_s).op(OP.select).set(l);
          b.get(l).get(s1).op(OP.i32_lt_s)
            .get(dataPtr).get(cur).op(OP.i32_add).ld8u(0).get(b0).op(OP.i32_eq).op(OP.i32_and).if_();
            b.get(same1Ptr).get(cur).i32c(1).op(OP.i32_shl).op(OP.i32_add).ld16u(0).set(sm);
            b.get(s1).get(sm).get(s1).get(sm).op(OP.i32_lt_s).op(OP.select).set(j);
            b.get(j).get(l).op(OP.i32_gt_s).if_();
              b.get(j).get(maxL).get(j).get(maxL).op(OP.i32_lt_s).op(OP.select).set(l);
            b.end();
          b.end();
          emitFastMatchLoop(b, dataPtr, cur, pos, l, maxL, tmp, tmp64);

          b.get(l).i32c(4).op(OP.i32_ge_s).if_();
            b.get(l).set(recLenArg);
            b.get(pos).get(cur).op(OP.i32_sub).set(recDistArg);
            emitRecordMatch();
          b.end();

          b.get(l).get(maxL).op(OP.i32_eq).if_();
            b.get(cur).i32c(65535).op(OP.i32_and).i32c(1).op(OP.i32_shl).set(cs);
            b.get(ptr1).i32c(2).op(OP.i32_shl).get(cs).i32c(2).op(OP.i32_shl).ld32(MEM.SON).st32(MEM.SON);
            b.get(ptr0).i32c(2).op(OP.i32_shl).get(cs).i32c(1).op(OP.i32_add).i32c(2).op(OP.i32_shl).ld32(MEM.SON).st32(MEM.SON);
            b.br(2);
          b.end();

          b.get(dataPtr).get(cur).get(l).op(OP.i32_add).op(OP.i32_add).ld8u(0)
            .get(dataPtr).get(pos).get(l).op(OP.i32_add).op(OP.i32_add).ld8u(0).op(OP.i32_lt_s).if_();
            b.get(ptr1).i32c(2).op(OP.i32_shl).get(cur).st32(MEM.SON);
            b.get(cur).i32c(65535).op(OP.i32_and).i32c(1).op(OP.i32_shl).i32c(1).op(OP.i32_add).tee(ptr1)
              .i32c(2).op(OP.i32_shl).ld32(MEM.SON).set(cur);
            b.get(l).set(len1);
          b.else_();
            b.get(ptr0).i32c(2).op(OP.i32_shl).get(cur).st32(MEM.SON);
            b.get(cur).i32c(65535).op(OP.i32_and).i32c(1).op(OP.i32_shl).tee(ptr0)
              .i32c(2).op(OP.i32_shl).ld32(MEM.SON).set(cur);
            b.get(l).set(len0);
          b.end();
          b.br(0);
        b.end().end();
      b.end();

      // Emit Pareto segments + AltDC (dominance-pruned: recSublen[al] > 8!)
      b.get(recBestLen).i32c(3).op(OP.i32_ge_s).if_();
        b.get(recBestLen).i32c(1).op(OP.i32_sub).set(k);
        b.block().loop();
          b.get(k).i32c(3).op(OP.i32_lt_s).brIf(1);
          b.get(k).i32c(1).op(OP.i32_add).i32c(1).op(OP.i32_shl).ld16u(MEM.REC_SUBLEN).tee(tmp)
            .get(k).i32c(1).op(OP.i32_shl).ld16u(MEM.REC_SUBLEN).op(OP.i32_lt_s).if_();
              b.get(k).i32c(1).op(OP.i32_shl).get(tmp).st16(MEM.REC_SUBLEN);
          b.end();
          b.get(k).i32c(1).op(OP.i32_sub).set(k);
          b.br(0);
        b.end().end();

        b.get(eLen).i32c(64).op(OP.i32_add).get(maxEdges).op(OP.i32_lt_s).if_();
          b.i32c(3 * 2).ld16u(MEM.REC_SUBLEN).ld8u(MEM.DIST_SYM).set(segDS);
          b.i32c(4).set(k);
          b.block().loop();
            b.get(k).get(recBestLen).op(OP.i32_gt_s).brIf(1);
            b.get(k).i32c(1).op(OP.i32_shl).ld16u(MEM.REC_SUBLEN).ld8u(MEM.DIST_SYM).tee(ds)
              .get(segDS).op(OP.i32_ne).if_();
              b.get(edgesPtr).get(eLen).i32c(2).op(OP.i32_shl).op(OP.i32_add)
                .get(k).i32c(1).op(OP.i32_sub).i32c(16).op(OP.i32_shl)
                .get(k).i32c(1).op(OP.i32_sub).i32c(1).op(OP.i32_shl).ld16u(MEM.REC_SUBLEN).op(OP.i32_or).st32(0);
              b.get(eLen).i32c(1).op(OP.i32_add).set(eLen);
              b.get(ds).set(segDS);
            b.end();
            b.get(k).i32c(1).op(OP.i32_add).set(k);
            b.br(0);
          b.end().end();
          b.get(edgesPtr).get(eLen).i32c(2).op(OP.i32_shl).op(OP.i32_add)
            .get(recBestLen).i32c(16).op(OP.i32_shl)
            .get(recBestLen).i32c(1).op(OP.i32_shl).ld16u(MEM.REC_SUBLEN).op(OP.i32_or).st32(0);
          b.get(eLen).i32c(1).op(OP.i32_add).set(eLen);

          b.get(recAltMask).get(altMaskFilter).op(OP.i32_and).set(mask);
          b.block().loop();
            b.get(mask).op(OP.i32_eqz).brIf(1);
            b.get(mask).op(OP.i32_ctz).set(ds);
            b.get(mask).get(mask).i32c(1).op(OP.i32_sub).op(OP.i32_and).set(mask);
            b.get(ds).i32c(1).op(OP.i32_shl).ld16u(MEM.REC_ALTLEN).tee(al);
            b.i32c(3).op(OP.i32_ge_s).if_();
              b.get(bpp).i32c(1).op(OP.i32_gt_s).get(ds).i32c(3).op(OP.i32_le_s).op(OP.i32_and).if_();
                // bpp>1 0-extra-bit distances (d=1..4): NEVER prune by sublen>8, emit full [3..al] RMQ range (0x4000)!
                b.get(al).i32c(1).op(OP.i32_shl).ld16u(MEM.REC_SUBLEN).ld8u(MEM.DIST_SYM).get(ds).op(OP.i32_ne)
                  .i32c(3 * 2).ld16u(MEM.REC_SUBLEN).ld8u(MEM.DIST_SYM).get(ds).op(OP.i32_ne).op(OP.i32_or).if_();
                  b.get(edgesPtr).get(eLen).i32c(2).op(OP.i32_shl).op(OP.i32_add)
                    .get(al).i32c(0x4000).op(OP.i32_or).i32c(16).op(OP.i32_shl)
                    .get(ds).i32c(1).op(OP.i32_shl).ld16u(MEM.REC_ALTDIST).op(OP.i32_or).st32(0);
                  b.get(eLen).i32c(1).op(OP.i32_add).set(eLen);
                b.end();
              b.else_();
                b.get(al).i32c(1).op(OP.i32_shl).ld16u(MEM.REC_SUBLEN).tee(tmp);
                b.i32c(8).op(OP.i32_gt_s)
                  .get(tmp).ld8u(MEM.DIST_SYM).get(ds).op(OP.i32_ne).op(OP.i32_and).if_();
                  b.get(edgesPtr).get(eLen).i32c(2).op(OP.i32_shl).op(OP.i32_add)
                    .get(al).i32c(0x8000).op(OP.i32_or).i32c(16).op(OP.i32_shl)
                    .get(ds).i32c(1).op(OP.i32_shl).ld16u(MEM.REC_ALTDIST).op(OP.i32_or).st32(0);
                  b.get(eLen).i32c(1).op(OP.i32_add).set(eLen);
                b.end();
              b.end();
            b.end();
            b.br(0);
          b.end().end();
        b.end();
      b.end();
    b.end();

    b.get(pos).i32c(1).op(OP.i32_add).set(pos);
    b.br(0);
  b.end().end();

  b.get(offsetsPtr).get(N).i32c(2).op(OP.i32_shl).op(OP.i32_add).get(eLen).st32(0);
  b.get(eLen);
  return b;
}

// Function 2: scoreRowCandidate
// Evaluates one candidate row placed at outRawPtr[rowOff .. rowOff + rowLen] using exact 1-row backward DP
// against rolling HEAD3/PREV3 (containing previous rows 0..rowOff-1) + 2D-stride/periodic probes
// using the active block's MEM.LIT_COST / MEM.BUCKET_COST / MEM.DIST_SYM_COST!
// Params: (0:rowOff, 1:rowLen, 2:bpp, 3:nProbes, 4:hcSteps, 5:outRawPtr, 6:dpCostPtr) -> f64 (total bits!)
function buildScoreRowFunc() {
  const b = new CodeBuilder([I32, I32, I32, I32, I32, I32, I32]);
  const rowOff = 0, rowLen = 1, bpp = 2, nProbes = 3, hcSteps = 4, outRawPtr = 5, dpCostPtr = 6;

  const x = b.loc(I32), pos = b.loc(I32), maxL = b.loc(I32), minPos = b.loc(I32);
  const b0 = b.loc(I32), b1 = b.loc(I32), b2 = b.loc(I32), tmp = b.loc(I32);
  const pi = b.loc(I32), d = b.loc(I32), mp = b.loc(I32), l = b.loc(I32);
  const h3 = b.loc(I32), p = b.loc(I32), steps = b.loc(I32), next = b.loc(I32);
  const bestC = b.loc(F64), cand = b.loc(F64), dc = b.loc(F64);

  // dpCost[rowLen] = 0
  b.get(dpCostPtr).get(rowLen).i32c(3).op(OP.i32_shl).op(OP.i32_add).f64c(0).stf64(0);

  // Backward loop: x = rowLen - 1 down to 0
  b.get(rowLen).i32c(1).op(OP.i32_sub).set(x);
  b.block().loop();
    b.get(x).i32c(0).op(OP.i32_lt_s).brIf(1);
    b.get(rowOff).get(x).op(OP.i32_add).set(pos);

    // Literal baseline
    b.get(outRawPtr).get(pos).op(OP.i32_add).ld8u(0).tee(b0).i32c(3).op(OP.i32_shl).ldf64(MEM.LIT_COST)
      .get(dpCostPtr).get(x).i32c(1).op(OP.i32_add).i32c(3).op(OP.i32_shl).op(OP.i32_add).ldf64(0)
      .op(OP.f64_add).set(bestC);

    b.get(rowLen).get(x).op(OP.i32_sub).tee(tmp);
    b.i32c(258).get(tmp).i32c(258).op(OP.i32_lt_s).op(OP.select).set(maxL);

    b.get(maxL).i32c(3).op(OP.i32_ge_s).if_();
      b.get(outRawPtr).get(pos).op(OP.i32_add).tee(tmp).ld8u(1).set(b1);
      b.get(tmp).ld8u(2).set(b2);
      b.get(pos).i32c(32768).op(OP.i32_sub).i32c(0).get(pos).i32c(32768).op(OP.i32_gt_s).op(OP.select).set(minPos);

      // Helper to score match (l, d): tests l (and if l >= 4, also l-1!)
      const scoreMatch = () => {
        b.get(d).ld8u(MEM.DIST_SYM).i32c(3).op(OP.i32_shl).ldf64(MEM.DIST_SYM_COST).set(dc);
        b.get(l).ld8u(MEM.LEN_BUCKET).i32c(3).op(OP.i32_shl).ldf64(MEM.BUCKET_COST)
          .get(dc).op(OP.f64_add)
          .get(dpCostPtr).get(x).get(l).op(OP.i32_add).i32c(3).op(OP.i32_shl).op(OP.i32_add).ldf64(0)
          .op(OP.f64_add).tee(cand);
        b.get(bestC).op(OP.f64_lt).if_();
          b.get(cand).set(bestC);
        b.end();
        b.get(l).i32c(4).op(OP.i32_ge_s).if_();
          b.get(l).i32c(1).op(OP.i32_sub).ld8u(MEM.LEN_BUCKET).i32c(3).op(OP.i32_shl).ldf64(MEM.BUCKET_COST)
            .get(dc).op(OP.f64_add)
            .get(dpCostPtr).get(x).get(l).op(OP.i32_add).i32c(1).op(OP.i32_sub).i32c(3).op(OP.i32_shl).op(OP.i32_add).ldf64(0)
            .op(OP.f64_add).tee(cand);
          b.get(bestC).op(OP.f64_lt).if_();
            b.get(cand).set(bestC);
          b.end();
        b.end();
      };

      // 1. Probes (both intra-row d=1,bpp.. and 2D inter-row k*rowLen!)
      b.i32c(0).set(pi);
      b.block().loop();
        b.get(pi).get(nProbes).op(OP.i32_ge_s).brIf(1);
        b.get(pi).i32c(2).op(OP.i32_shl).ld32(MEM.PROBES).set(d);
        b.get(pos).get(d).op(OP.i32_sub).tee(mp).i32c(0).op(OP.i32_lt_s).brIf(1);
        b.get(outRawPtr).get(mp).op(OP.i32_add).tee(tmp).ld8u(0).get(b0).op(OP.i32_eq)
          .get(tmp).ld8u(1).get(b1).op(OP.i32_eq).op(OP.i32_and)
          .get(tmp).ld8u(2).get(b2).op(OP.i32_eq).op(OP.i32_and).if_();
          b.i32c(3).set(l);
          emitFastMatchLoop(b, outRawPtr, mp, pos, l, maxL, tmp);
          scoreMatch();
          b.get(l).get(maxL).op(OP.i32_eq).get(d).get(bpp).op(OP.i32_le_s).op(OP.i32_and).brIf(2);
        b.end();
        b.get(pi).i32c(1).op(OP.i32_add).set(pi);
        b.br(0);
      b.end().end();

      // 2. Rolling HC3 chain over prior rows!
      b.get(b0).i32c(10).op(OP.i32_shl).get(b1).i32c(5).op(OP.i32_shl).op(OP.i32_xor).get(b2).op(OP.i32_xor)
        .i32c(32767).op(OP.i32_and).set(h3);
      b.get(h3).i32c(2).op(OP.i32_shl).ld32(MEM.HEAD3).set(p);
      b.get(hcSteps).set(steps);
      b.block().loop();
        b.get(p).get(minPos).op(OP.i32_lt_s).get(steps).i32c(0).op(OP.i32_le_s).op(OP.i32_or).brIf(1);
        b.get(outRawPtr).get(p).op(OP.i32_add).tee(tmp).ld8u(0).get(b0).op(OP.i32_eq)
          .get(tmp).ld8u(1).get(b1).op(OP.i32_eq).op(OP.i32_and)
          .get(tmp).ld8u(2).get(b2).op(OP.i32_eq).op(OP.i32_and).if_();
          b.i32c(3).set(l);
          emitFastMatchLoop(b, outRawPtr, p, pos, l, maxL, tmp);
          b.get(pos).get(p).op(OP.i32_sub).set(d);
          scoreMatch();
          b.get(l).get(maxL).op(OP.i32_eq).brIf(2);
        b.end();
        b.get(p).i32c(65535).op(OP.i32_and).i32c(2).op(OP.i32_shl).ld32(MEM.PREV3).tee(next)
          .get(p).op(OP.i32_ge_s).brIf(1);
        b.get(next).set(p);
        b.get(steps).i32c(1).op(OP.i32_sub).set(steps);
        b.br(0);
      b.end().end();
    b.end();

    b.get(dpCostPtr).get(x).i32c(3).op(OP.i32_shl).op(OP.i32_add).get(bestC).stf64(0);
    b.get(x).i32c(1).op(OP.i32_sub).set(x);
    b.br(0);
  b.end().end();

  b.get(dpCostPtr).ldf64(0);
  return b;
}

// Function 3: commitRowToHC3
// Inserts finalized row outRawPtr[rowOff .. rowOff + rowLen - 3] into rolling HEAD3/PREV3
// (skips interior of long solid runs so hash chains stay sharp!)
// Params: (0:rowOff, 1:rowLen, 2:outRawPtr) -> i32
function buildCommitRowFunc() {
  const b = new CodeBuilder([I32, I32, I32]);
  const rowOff = 0, rowLen = 1, outRawPtr = 2;
  const x = b.loc(I32), pos = b.loc(I32), lim = b.loc(I32);
  const b0 = b.loc(I32), b1 = b.loc(I32), b2 = b.loc(I32), h3 = b.loc(I32), slot = b.loc(I32), tmp = b.loc(I32);

  // If rowOff == 0, clear HEAD3 & PREV3 to -1!
  b.get(rowOff).op(OP.i32_eqz).if_();
    b.i32c(0).set(x);
    b.block().loop();
      b.get(x).i32c(98304).op(OP.i32_ge_s).brIf(1);
      b.get(x).i32c(2).op(OP.i32_shl).i32c(-1).st32(MEM.HEAD3);
      b.get(x).i32c(1).op(OP.i32_add).set(x);
      b.br(0);
    b.end().end();
  b.end();

  b.get(rowLen).i32c(2).op(OP.i32_sub).set(lim);
  b.i32c(0).set(x);
  b.block().loop();
    b.get(x).get(lim).op(OP.i32_ge_s).brIf(1);
    b.get(rowOff).get(x).op(OP.i32_add).set(pos);
    b.get(outRawPtr).get(pos).op(OP.i32_add).tee(tmp).ld8u(0).set(b0);
    b.get(tmp).ld8u(1).set(b1);
    b.get(tmp).ld8u(2).set(b2);
    // Skip redundant interior of runs (b0 == b1 && b1 == b2 && x > 0 && prev == b0)
    b.get(b0).get(b1).op(OP.i32_eq).get(b1).get(b2).op(OP.i32_eq).op(OP.i32_and)
      .get(x).i32c(0).op(OP.i32_gt_s).op(OP.i32_and).if_();
      b.get(tmp).i32c(1).op(OP.i32_sub).ld8u(0).get(b0).op(OP.i32_eq).if_();
        b.get(x).i32c(1).op(OP.i32_add).set(x);
        b.br(2);
      b.end();
    b.end();
    b.get(b0).i32c(10).op(OP.i32_shl).get(b1).i32c(5).op(OP.i32_shl).op(OP.i32_xor).get(b2).op(OP.i32_xor)
      .i32c(32767).op(OP.i32_and).set(h3);
    b.get(pos).i32c(65535).op(OP.i32_and).set(slot);
    b.get(slot).i32c(2).op(OP.i32_shl).get(h3).i32c(2).op(OP.i32_shl).ld32(MEM.HEAD3).st32(MEM.PREV3);
    b.get(h3).i32c(2).op(OP.i32_shl).get(pos).st32(MEM.HEAD3);
    b.get(x).i32c(1).op(OP.i32_add).set(x);
    b.br(0);
  b.end().end();
  b.i32c(0);
  return b;
}

function compileWasmModule() {
  const fDP = buildBackwardDPFunc();
  const fBG = buildGraphFunc();
  const fSR = buildScoreRowFunc();
  const fCR = buildCommitRowFunc();

  const fns = [
    { fn: fDP, ret: I32, name: 'backwardDP' },
    { fn: fBG, ret: I32, name: 'buildGraph' },
    { fn: fSR, ret: F64, name: 'scoreRow' },
    { fn: fCR, ret: I32, name: 'commitRow' },
  ];

  const typePayload = [];
  uleb(typePayload, fns.length);
  for (const { fn, ret } of fns) {
    typePayload.push(0x60);
    uleb(typePayload, fn.params.length);
    for (const t of fn.params) typePayload.push(t);
    uleb(typePayload, 1);
    typePayload.push(ret);
  }

  const impPayload = [];
  uleb(impPayload, 1);
  impPayload.push(...encStr('env'), ...encStr('mem'), 0x02, 0x00);
  uleb(impPayload, 64);

  const funcPayload = [fns.length, ...fns.map((_, i) => i)];

  const expPayload = [];
  uleb(expPayload, fns.length);
  fns.forEach((f, idx) => expPayload.push(...encStr(f.name), 0x00, idx));

  const codePayload = [fns.length];
  for (const { fn } of fns) codePayload.push(...fn.encodeBody());

  const wasm = [
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
    ...section(1, typePayload),
    ...section(2, impPayload),
    ...section(3, funcPayload),
    ...section(7, expPayload),
    ...section(10, codePayload),
  ];
  return new WebAssembly.Module(Uint8Array.from(wasm));
}

const WASM_MOD = compileWasmModule();
let wasmMem = new WebAssembly.Memory({ initial: 256 });
let wasmInst = new WebAssembly.Instance(WASM_MOD, { env: { mem: wasmMem } });
let u8 = new Uint8Array(wasmMem.buffer);
let u16 = new Uint16Array(wasmMem.buffer);
let i32 = new Int32Array(wasmMem.buffer);
let u32 = new Uint32Array(wasmMem.buffer);
let f32 = new Float32Array(wasmMem.buffer);
let f64 = new Float64Array(wasmMem.buffer);

function refreshViews() {
  const buf = wasmMem.buffer;
  u8 = new Uint8Array(buf);
  u16 = new Uint16Array(buf);
  i32 = new Int32Array(buf);
  u32 = new Uint32Array(buf);
  f32 = new Float32Array(buf);
  f64 = new Float64Array(buf);
}

export function ensureWasmBytes(needed) {
  if (needed <= wasmMem.buffer.byteLength) return;
  const curPages = wasmMem.buffer.byteLength >>> 16;
  const needPages = ((needed + 65535) >>> 16);
  wasmMem.grow(needPages - curPages);
  refreshViews();
}

let tablesReady = false;
export function initWasmTables(LEN_BUCKET, LEN_SYM, LEN_EXTRA, B_LO, B_HI, LOG2_FLOOR, DIST_SYM_LUT, DIST_EBITS) {
  if (tablesReady) return;
  u8.set(LEN_BUCKET, MEM.LEN_BUCKET);
  u16.set(LEN_SYM, MEM.LEN_SYM >>> 1);
  u8.set(LEN_EXTRA, MEM.LEN_EXTRA);
  i32.set(B_LO, MEM.B_LO >>> 2);
  i32.set(B_HI, MEM.B_HI >>> 2);
  u8.set(LOG2_FLOOR, MEM.LOG2);
  u8.set(DIST_SYM_LUT, MEM.DIST_SYM);
  u8.set(DIST_EBITS, MEM.DIST_EBITS);
  tablesReady = true;
}

const align8 = (x) => (x + 7) & ~7;

export function allocateImageArena(N, maxEdges) {
  let ptr = MEM.BASE_DYN;
  const dataPtr = ptr; ptr = align8(ptr + N + 32);
  const offsetsPtr = ptr; ptr = align8(ptr + (N + 2) * 4);
  const edgesPtr = ptr; ptr = align8(ptr + maxEdges * 4);
  // Scratch region aliased cleanly across disjoint phases (buildGraph -> backwardDP phase 1 -> traceback):
  //   buildGraph uses:       same1 (2*(N+2)), sameBpp (2*(N+2))
  //   backwardDP DP uses:    dpLen (2*(N+2)), dpDist (2*(N+2)), dpCost (4*(N+2) f32!)
  //   backwardDP traceback:  reads dpLen/dpDist/dataPtr only; writes outLits/outDists/outPos into dead dpCost!
  const scratchPtr = ptr;
  const same1Ptr = scratchPtr;
  const sameBppPtr = align8(same1Ptr + (N + 2) * 2);
  const dpLenPtr = scratchPtr;
  const dpDistPtr = align8(dpLenPtr + (N + 2) * 2);
  const dpCostPtr = align8(dpDistPtr + (N + 2) * 2);
  const outLitsPtr = dpCostPtr;
  const outDistsPtr = align8(outLitsPtr + (N + 2) * 2);
  const outPosPtr = align8(outDistsPtr + (N + 2) * 2);
  const endBuild = align8(sameBppPtr + (N + 2) * 2);
  const endDpCost = align8(dpCostPtr + (N + 2) * 4);
  const endOut = align8(outPosPtr + (N + 2) * 4);
  ensureWasmBytes(Math.max(endBuild, endDpCost, endOut) + 65536);
  return {
    dataPtr, same1Ptr, sameBppPtr, offsetsPtr, dpCostPtr, dpLenPtr, dpDistPtr,
    outLitsPtr, outDistsPtr, outPosPtr, edgesPtr, maxEdges
  };
}

export function wasmBuildGraph(data, arena, probes, bpp, btDepth, hc3Chain, phraseSteps, altMaskFilter) {
  u8.set(data, arena.dataPtr);
  i32.set(probes, MEM.PROBES >>> 2);
  return wasmInst.exports.buildGraph(
    data.length, bpp, btDepth, hc3Chain, phraseSteps, probes.length, altMaskFilter,
    arena.dataPtr, arena.same1Ptr, arena.sameBppPtr, arena.offsetsPtr, arena.edgesPtr, arena.maxEdges
  );
}

export function wasmBackwardDP(inStart, inEnd, arena, litCost, bucketCost, distSymCost, wantPos) {
  const L = inEnd - inStart;
  const scale = L > 1000000 ? 32 : (L > 400000 ? 128 : 256);
  const lcOff = MEM.LIT_COST >>> 2;
  const bcOff = MEM.BUCKET_COST >>> 2;
  const dcOff = MEM.DIST_SYM_COST >>> 2;
  for (let i = 0; i < 286; i++) u32[lcOff + i] = Math.round(litCost[i] * scale);
  for (let i = 0; i < 29; i++) u32[bcOff + i] = Math.round(bucketCost[i] * scale);
  for (let i = 0; i < 30; i++) u32[dcOff + i] = Math.round(distSymCost[i] * scale);
  const nTok = wasmInst.exports.backwardDP(
    inStart, inEnd, arena.dataPtr, arena.offsetsPtr, arena.edgesPtr,
    arena.dpCostPtr, arena.dpLenPtr, arena.dpDistPtr,
    arena.outLitsPtr, arena.outDistsPtr, arena.outPosPtr, wantPos ? 1 : 0
  );
  return {
    nTok,
    litsView: u16.subarray(arena.outLitsPtr >>> 1, (arena.outLitsPtr >>> 1) + nTok),
    distsView: u16.subarray(arena.outDistsPtr >>> 1, (arena.outDistsPtr >>> 1) + nTok),
    posView: wantPos ? i32.subarray(arena.outPosPtr >>> 2, (arena.outPosPtr >>> 2) + nTok) : null,
    llCounts: u32.subarray(MEM.LL_COUNTS >>> 2, (MEM.LL_COUNTS >>> 2) + 286),
    dCounts: u32.subarray(MEM.D_COUNTS >>> 2, (MEM.D_COUNTS >>> 2) + 30),
  };
}

// Round-2 Centered 2-Row Lookahead Block-Cost-Aware Per-Row Filter Re-Selection in WASM!
// Starts from initRaw (coherent Viterbi bands), evaluates all 5 PNG filters for row y
// using exact 1-row DP on BOTH row y AND row y+1 (preserving 2D-stride vertical matches!)
// against the live 32K sliding window and actual block Huffman bit-cost models!
export function wasmJointRowFilter(all5, initRaw, h, rowLen, bpp, blockModels, probes, hcSteps = 6, switchPenBits = 12, useLookahead = true) {
  const N = h * rowLen;
  const outPtr = MEM.BASE_DYN;
  const dpPtr = align8(outPtr + N + 16);
  ensureWasmBytes(dpPtr + (rowLen + 8) * 8 + 65536);
  u8.set(initRaw, outPtr);
  i32.set(probes, MEM.PROBES >>> 2);
  i32.fill(-1, MEM.HEAD3 >>> 2, (MEM.HEAD3 >>> 2) + 32768);
  i32.fill(-1, MEM.PREV3 >>> 2, (MEM.PREV3 >>> 2) + 65536);

  let curBlk = -1;
  const rowChoices = new Uint8Array(h);
  for (let y = 0; y < h; y++) {
    const rowOff = y * rowLen;
    let bi = curBlk >= 0 ? curBlk : 0;
    while (bi + 1 < blockModels.length && rowOff >= blockModels[bi].inEnd) bi++;
    if (bi !== curBlk) {
      curBlk = bi;
      f64.set(blockModels[bi].litCost, MEM.LIT_COST >>> 3);
      f64.set(blockModels[bi].bucketCost, MEM.BUCKET_COST >>> 3);
      f64.set(blockModels[bi].distSymCost, MEM.DIST_SYM_COST >>> 3);
    }

    const curT = initRaw[rowOff];
    const hasNext = useLookahead && (y + 1 < h);
    let bestT = curT;
    let bestBits = 1e30;
    for (let t = 0; t < 5; t++) {
      u8.set(all5[t].subarray(rowOff, rowOff + rowLen), outPtr + rowOff);
      let bits = wasmInst.exports.scoreRow(rowOff, rowLen, bpp, probes.length, hcSteps, outPtr, dpPtr);
      if (hasNext) {
        bits += wasmInst.exports.scoreRow(rowOff + rowLen, rowLen, bpp, probes.length, 0, outPtr, dpPtr);
      }
      if (t !== curT) bits += switchPenBits;
      if (bits < bestBits) {
        bestBits = bits;
        bestT = t;
      }
    }
    rowChoices[y] = bestT;
    if (bestT !== 4) {
      u8.set(all5[bestT].subarray(rowOff, rowOff + rowLen), outPtr + rowOff);
    }
    wasmInst.exports.commitRow(rowOff, rowLen, outPtr);
  }
  const out = u8.slice(outPtr, outPtr + N);
  const hints = [];
  for (let y = 1; y < h; y++) if (rowChoices[y] !== rowChoices[y - 1]) hints.push(y * rowLen);
  return { raw: out, hints, rowChoices };
}
