# -*- coding: utf-8 -*-
"""NVIDIA H20 torch-profiler/nsys chrome-trace 聚合脚本
（diffusion-profiling-analysis skill 的 NVIDIA 适配版）。

用法:
  python aggregate_h20_trace.py <chrome_trace.json> \
      [--peak 148] [--hbm-bw 4000] [-o profiling_data_h20.json]

输入: torch.profiler export 的 Chrome-trace JSON（含 kernel / cpu_op /
      user_annotation / gpu_memcpy 事件）。ts 与 dur 单位均为微秒(us)。
输出: 与 aggregate_profiling.py 同构的聚合 JSON（供 generate_report_h20.py）。

口径说明（对齐 skill 的 metrics-and-methods.md）:
- DiT block 边界: 主 stream(tid=7) 上 FlashAttnFwdSm90(dur>800us) FA kernel;
- VAE 边界: 两个 fmha_cutlassF_f32(dur>20000us) 大 FA 为 VAE 编码/解码注意力;
- computing/comm/free: 主 stream 计算 kernel = computing; NCCL kernel = comm;
  comm_not_overlap = NCCL 未与主 stream 计算重叠部分; free = 窗口内剩余;
- MFU/MBU/AI: FLOPs/字节 来自 cpu_op(aten) 记录的 shape（addmm/linear/SDPA/
  convolution 等），时间来自 kernel 时长; H20 BF16 dense≈148TFLOPS、HBM 4.0TB/s;
  芯片 AI 阈值 Cube=Vec=148/4000=37 flop/byte（算子 AI>芯片 AI → 算力亲和）。
- 通信: NCCL kernel(AllGather/AlltoAll) 次数与耗时来自 trace; 数据量按模型规格
  估算（AllGather=FSDP 权重、AlltoAll=Ulysses 序列分片），报告中标注"估算"。
"""
import os, json, sys, argparse, collections, statistics, re

def f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return 0.0

def pct_vals(vals, *ps):
    vs = sorted(vals); n = len(vs); out = []
    for p in ps:
        out.append(round(vs[min(int(n * p), n - 1)], 3))
    return out

def cv(vals):
    if len(vals) < 2:
        return 0.0
    m = statistics.mean(vals)
    return round(statistics.pstdev(vals) / m, 3) if m > 0 else 0.0

ap = argparse.ArgumentParser(description="NVIDIA H20 trace 聚合")
ap.add_argument("trace", help="chrome-trace JSON 路径")
ap.add_argument("--peak", type=float, default=148.0, help="H20 BF16 dense 峰值 TFLOPS")
ap.add_argument("--hbm-bw", type=float, default=4000.0, help="H20 HBM 带宽 GB/s")
ap.add_argument("-o", "--output", default="profiling_data_h20.json")
args = ap.parse_args()

PEAK = args.peak
HBM = args.hbm_bw
AI_CHIP = round(PEAK * 1e12 / (HBM * 1e9), 1)  # 148/4000 = 37
meta = {
    "cann_version": "CUDA 13.0", "torch_npu_version": "NCCL 2.28.9",
    "rank": "0", "parallelism": "FSDP + Ulysses SP x4",
    "model": "Qwen-Image-Edit",
    "peak_fp16_tflops": PEAK, "peak_cube_tflops": PEAK, "peak_vec_tflops": PEAK,
    "hbm_bw_gbps": HBM, "num_inference_steps": None, "profiled_steps": 1,
    "content": "", "ai_chip_cube_flop_byte": AI_CHIP, "ai_chip_vec_flop_byte": AI_CHIP,
}

def affinity_of(ai, cls):
    if not ai or ai <= 0:
        return "-"
    return "算力亲和" if ai > AI_CHIP else "带宽亲和"

# ================= 解析 trace =================
data = json.load(open(args.trace, encoding="utf-8"))
evs = data["traceEvents"]
DEV = data.get("deviceProperties") or []
kern = [e for e in evs if e.get("cat") == "kernel"]
cpu = [e for e in evs if e.get("cat") == "cpu_op"]
mcp = [e for e in evs if e.get("cat") == "gpu_memcpy"]
rt = [e for e in evs if e.get("cat") in ("cuda_runtime", "cuda_driver")]
ua = [e for e in evs if e.get("cat") == "user_annotation"]

MAIN_TID = 7  # 主计算 stream（经探测：FlashAttnFwdSm90/conv/gemm/vec 均在此）

# ---- kernel 规范化命名 / 分类 / 归属 ----
def canon_kernel(n):
    """把 CUDA kernel 名规整为报告用短名（类 Ascend 尾部名）。"""
    if "FlashAttnFwdSm90" in n:
        return "FlashAttention"
    if "fmha_cutlass" in n:
        return "FlashAttentionMemEff"
    if "flash_fwd_kernel" in n:
        return "FlashAttention"
    if "ncclDevKernel_AllGather" in n:
        return "AllGather"
    if "ncclDevKernel_SendRecv" in n or "ncclDevKernel_AlltoAll" in n:
        return "AlltoAll"
    if "nccl" in n:
        return "NCCL"
    if "fprop_implicit_gemm" in n or "nchwToNhwc" in n or "cudnn" in n:
        return "Conv"
    if "nvjet" in n or "xmma_gemm" in n or "cublas" in n:
        return "MatMul"
    if "reduce_kernel" in n or "scan::" in n or "select::" in n:
        return "Reduce"
    if "GeluCUDAKernelImpl" in n:
        return "Gelu"
    if "bfloat16_copy" in n or "copy_kernel" in n:
        return "Cast"
    if "rsqrt_kernel" in n:
        return "Rsqrt"
    if "rsqrt" in n:
        return "Rsqrt"
    if n.startswith("void at::native") or "elementwise_kernel" in n or \
       "unrolled_elementwise" in n or "vectorized_elementwise" in n:
        return "Elementwise"
    return "Other"

def cls_of(op):
    if op in ("FlashAttention", "FlashAttentionMemEff"):
        return "FA"
    if op in ("MatMul",):
        return "MM"
    if op in ("Conv",):
        return "Conv"
    if op in ("AllGather", "AlltoAll", "NCCL"):
        return "Comm"
    return "VEC"

for k in kern:
    k["op"] = canon_kernel(k["name"])
    k["cls"] = cls_of(k["op"])
    k["t0"] = k["ts"]
    k["t1"] = k["ts"] + k["dur"]
    k["tid"] = int(k["tid"])

# ---- 时间边界 ----
t0 = min(k["ts"] for k in kern)
t_end = max(k["ts"] + k["dur"] for k in kern)
main_kern = [k for k in kern if k["tid"] == MAIN_TID]
bigfa = sorted([k for k in main_kern if "fmha_cutlass" in k["name"] and k["dur"] > 20000],
               key=lambda k: k["ts"])
fa_ts = sorted(k["ts"] for k in main_kern
               if "FlashAttnFwdSm90" in k["name"] and k["dur"] > 800)

segments = None
dit_block = None
op_dit_stats = {}
block_avg_perop = {}

def phase_decomp(a, b):
    """窗口 [a,b) 内 computing / comm(not_overlap/total) / free 分解。"""
    comp = 0.0; commn = 0.0; commt = 0.0
    busy = []  # 主 stream 计算 kernel 占用区间
    for k in kern:
        if not (a <= k["ts"] < b):
            continue
        if k["cls"] == "Comm":
            commt += k["dur"]
        else:
            if k["tid"] == MAIN_TID:
                comp += k["dur"]
                busy.append((k["ts"], k["ts"] + k["dur"]))
    # NCCL 未重叠部分：NCCL 区间 与 主stream计算区间 的并集缺口
    comm_notov = 0.0
    nccl_iv = [(k["ts"], k["ts"] + k["dur"]) for k in kern
               if a <= k["ts"] < b and k["cls"] == "Comm"]
    busy.sort()
    bm = []
    for s, e in busy:
        if bm and s < bm[-1][1]:
            bm[-1] = (bm[-1][0], max(bm[-1][1], e))
        else:
            bm.append([s, e])
    for s, e in nccl_iv:
        ov = 0.0
        for bs, be in bm:
            ov += max(0.0, min(e, be) - max(s, bs))
        comm_notov += (e - s) - ov
    free = (b - a) - comp - comm_notov
    return comp, commn, commt, comm_notov, free, busy

if len(bigfa) >= 2 and len(fa_ts) >= 2:
    vae_en_end = bigfa[0]["t1"]
    vae_de_start = bigfa[1]["ts"]
    seg = {
        "vae_encode_ms": round((vae_en_end - t0) / 1e3, 2),
        "dit_ms": round((vae_de_start - vae_en_end) / 1e3, 2),
        "vae_decode_ms": round((t_end - vae_de_start) / 1e3, 2),
        "total_ms": round((t_end - t0) / 1e3, 2),
    }
    # ---- per-block 周期与 compute/comm/free ----
    span_v, comp_v, commn_v, commt_v, free_v = [], [], [], [], []
    for i in range(len(fa_ts) - 1):
        a, b = fa_ts[i], fa_ts[i + 1]
        comp, _commn, commt, comm_notov, free, _b = phase_decomp(a, b)
        span_v.append(b - a); comp_v.append(comp)
        commn_v.append(comm_notov); commt_v.append(commt); free_v.append(free)

    # ---- order_block：中间稳定 block 的执行序 ----
    order_block = None
    bi = len(fa_ts) // 2
    bA, bB = fa_ts[bi], fa_ts[bi + 1]
    seq_iv = [k for k in main_kern if bA <= k["ts"] < bB]
    seq_iv.sort(key=lambda k: k["ts"])
    merged = []
    for k in seq_iv:
        if merged and merged[-1]["op"] == k["op"]:
            merged[-1]["dur"] += k["dur"]
        else:
            merged.append({"op": k["op"], "dur": k["dur"], "cls": k["cls"]})
    span_ms = (bB - bA) / 1e3
    order_block = []
    for k in merged:
        cls = k["cls"]
        order_block.append({
            "op": k["op"], "dur_us": round(k["dur"], 1),
            "shape": "-", "dtype": "BF16", "cls": cls,
            "bound": "Compute" if cls in ("FA", "MM", "Conv") else "Bandwidth",
            "ai_flop_byte": 0.0, "affinity": affinity_of(0.0, cls),
            "pct": round(k["dur"] / 1e3 / span_ms * 100, 1),
        })

    # ---- per-op 跨 block 统计 ----
    op_by_type = collections.defaultdict(list)
    for i in range(len(fa_ts) - 1):
        a, b = fa_ts[i], fa_ts[i + 1]
        for k in main_kern:
            if a <= k["ts"] < b:
                op_by_type[k["op"]].append(k["dur"])
    num_blocks = max(len(fa_ts) - 1, 1)
    span_avg = statistics.mean(span_v) / 1e3 if span_v else 1.0
    for t, vals in op_by_type.items():
        mean_us = statistics.mean(vals)
        cls = cls_of(t)
        op_dit_stats[t] = {
            "count": len(vals), "mean_ms": round(mean_us / 1e3, 3),
            "std_ms": round(statistics.pstdev(vals) / 1e3, 3),
            "min_ms": round(min(vals) / 1e3, 3), "max_ms": round(max(vals) / 1e3, 3),
            "pct_block": round(mean_us / 1e3 / span_avg * 100, 1),
            "ai_flop_byte": 0.0, "affinity": affinity_of(0.0, cls), "cls": cls,
        }
        block_avg_perop[t] = round(len(vals) / num_blocks, 1)

    # ---- DiT 对账 recon ----
    recon = {"covered_ms": round((fa_ts[-1] - fa_ts[0]) / 1e3, 2),
             "pre_ms": round((fa_ts[0] - vae_en_end) / 1e3, 2),
             "post_ms": round((vae_de_start - fa_ts[-1]) / 1e3, 2)}
    pre = phase_decomp(vae_en_end, fa_ts[0])
    post = phase_decomp(fa_ts[-1], vae_de_start)
    recon.update({
        "pre_computing_ms": round(pre[0] / 1e3, 2),
        "pre_comm_not_overlap_ms": round(pre[3] / 1e3, 2),
        "pre_comm_total_ms": round(pre[2] / 1e3, 2),
        "pre_free_ms": round(pre[4] / 1e3, 2),
        "post_computing_ms": round(post[0] / 1e3, 2),
        "post_comm_not_overlap_ms": round(post[3] / 1e3, 2),
        "post_comm_total_ms": round(post[2] / 1e3, 2),
        "post_free_ms": round(post[4] / 1e3, 2),
    })
    seg["stage_gap1_ms"] = recon["pre_ms"]
    seg["stage_gap2_ms"] = recon["post_ms"]
    seg["stage_gap1_free_ms"] = recon["pre_free_ms"]
    seg["stage_gap1_comm_ms"] = recon["pre_comm_total_ms"]
    seg["stage_gap1_comm_notov_ms"] = recon["pre_comm_not_overlap_ms"]
    seg["stage_gap1_computing_ms"] = recon["pre_computing_ms"]
    seg["stage_gap2_free_ms"] = recon["post_free_ms"]
    seg["stage_gap2_comm_ms"] = recon["post_comm_total_ms"]
    seg["stage_gap2_comm_notov_ms"] = recon["post_comm_not_overlap_ms"]
    seg["stage_gap2_computing_ms"] = recon["post_computing_ms"]
    seg["dit_block_ms"] = recon["covered_ms"]
    segments = seg

    if span_v:
        dit_block = {
            "block_count": len(fa_ts),
            "interval_count": len(span_v),
            "span": {"mean_ms": round(statistics.mean(span_v) / 1e3, 3),
                     "std_ms": round(statistics.pstdev(span_v) / 1e3, 3)},
            "computing": {"mean_ms": round(statistics.mean(comp_v) / 1e3, 3),
                          "std_ms": round(statistics.pstdev(comp_v) / 1e3, 3)},
            "comm_not_overlap": {"mean_ms": round(statistics.mean(commn_v) / 1e3, 3),
                                 "std_ms": round(statistics.pstdev(commn_v) / 1e3, 3)},
            "comm_total": {"mean_ms": round(statistics.mean(commt_v) / 1e3, 3),
                           "std_ms": round(statistics.pstdev(commt_v) / 1e3, 3)},
            "free": {"mean_ms": round(statistics.mean(free_v) / 1e3, 3),
                     "std_ms": round(statistics.pstdev(free_v) / 1e3, 3)},
            "recon": recon, "order_block": order_block,
        }

# ================= FLOPs / bytes（来自 cpu_op shape） =================
def shape_flops(name, dims):
    """从 aten 算子名 + Input Dims 估算单实例 FLOPs。dims: 形状元组列表。"""
    if name == "aten::scaled_dot_product_attention":
        q = None
        for d in dims:
            if len(d) >= 2:
                q = d; break
        if q:
            S, H, D = q[-3], q[-2], q[-1]
            return 4.0 * S * S * H * D
    if name in ("aten::addmm", "aten::linear", "aten::matmul", "aten::mm", "aten::bmm"):
        # addmm: (bias(N,), A(M,K), B(K,N))；linear: (A(M,K), W, bias)。N 取
        # 第二个矩阵的最后一维（与 bias 维一致），K 取第一个矩阵最后一维。
        big = [d for d in dims if len(d) >= 2]
        if len(big) >= 2:
            m, k = big[0][0], big[0][-1]
            n = big[1][-1]
            return 2.0 * m * n * k
    if name in ("aten::convolution", "aten::_convolution", "aten::conv2d", "aten::conv3d"):
        if len(dims) >= 2 and len(dims[0]) >= 3 and len(dims[1]) >= 3:
            sp = 1
            for x in dims[0][2:]:
                sp *= x
            Cin, Cout = dims[0][1], dims[1][0]
            kdim = 1
            for x in dims[1][2:]:
                kdim *= x
            return 2.0 * sp * Cin * Cout * kdim
    return None

def dims_bytes(dims, dtype_hint):
    nb = 2
    if dtype_hint and "Float" in dtype_hint:
        nb = 4
    n = 1
    if isinstance(dims, int):
        return dims * nb
    for d in dims or []:
        if isinstance(d, int):
            n *= d
    return n * nb

# aten 算子 → 类别（FLOPs 归属）。注意 torch-profiler 中 aten::linear 会分解为
# aten::addmm，两者同时被记录（shape 相同），只计 addmm 避免 FLOPs 双算；
# _convolution 同理只计 convolution。
ATEN_CLS = {"aten::addmm": "MM", "aten::matmul": "MM",
            "aten::mm": "MM", "aten::bmm": "MM",
            "aten::scaled_dot_product_attention": "FA",
            "aten::convolution": "Conv",
            "aten::conv2d": "Conv", "aten::conv3d": "Conv"}
# 其余 aten 元素算子 → VEC（FLOPs≈2*numel）
VEC_NAMES = {"aten::mul", "aten::add", "aten::silu", "aten::gelu", "aten::where",
             "aten::rsqrt", "aten::native_layer_norm", "aten::layer_norm",
             "aten::rms_norm", "aten::_to_copy", "aten::transpose", "aten::reshape",
             "aten::view", "aten::cat", "aten::slice", "aten::copy_", "aten::erf"}

# 聚合 aten shape → (class, shape) 计数 与 FLOPs/bytes 总账
SHAPE_STATS = collections.defaultdict(lambda: {"count": 0, "fl": 0.0, "by": 0.0, "time_us": 0.0})
CLASS_ATEN = collections.defaultdict(lambda: {"fl": 0.0, "by": 0.0, "time_us": 0.0, "cnt": 0})
for e in cpu:
    nm = e["name"]
    dims = (e.get("args") or {}).get("Input Dims") or []
    types = (e.get("args") or {}).get("Input type") or []
    if not dims:
        continue
    if nm in ATEN_CLS:
        cls = ATEN_CLS[nm]
        fl = shape_flops(nm, dims) or 0.0
        by = 0.0
        for i, d in enumerate(dims):
            dt = types[i] if i < len(types) else "c10::BFloat16"
            by += dims_bytes(d, dt)
        for d in dims:
            by += dims_bytes(d, "c10::BFloat16") * 0  # 输出近似略
        key = " | ".join("x".join(map(str, d)) for d in dims[:3]) if dims else "?"
        SHAPE_STATS[(cls, key[:70])]["count"] += 1
        SHAPE_STATS[(cls, key[:70])]["fl"] += fl
        SHAPE_STATS[(cls, key[:70])]["by"] += by
        SHAPE_STATS[(cls, key[:70])]["time_us"] += e.get("dur", 0)
        CLASS_ATEN[cls]["fl"] += fl
        CLASS_ATEN[cls]["by"] += by
        CLASS_ATEN[cls]["time_us"] += e.get("dur", 0)
        CLASS_ATEN[cls]["cnt"] += 1
    elif nm in VEC_NAMES:
        v0 = dims[0]
        numel = 1
        if isinstance(v0, int):
            numel = v0
        elif isinstance(v0, (list, tuple)):
            for d in v0:
                if isinstance(d, int):
                    numel *= d
        by = dims_bytes(v0, types[0] if types else "c10::BFloat16")
        SHAPE_STATS[("VEC", " ".join(map(str, v0))[:70])]["count"] += 1
        SHAPE_STATS[("VEC", " ".join(map(str, v0))[:70])]["fl"] += 2.0 * numel
        SHAPE_STATS[("VEC", " ".join(map(str, v0))[:70])]["by"] += by
        SHAPE_STATS[("VEC", " ".join(map(str, v0))[:70])]["time_us"] += e.get("dur", 0)
        CLASS_ATEN["VEC"]["fl"] += 2.0 * numel
        CLASS_ATEN["VEC"]["by"] += by
        CLASS_ATEN["VEC"]["time_us"] += e.get("dur", 0)
        CLASS_ATEN["VEC"]["cnt"] += 1

# ---- 用类别代表性 shape/AI 回填 order_block ----
if dit_block and dit_block.get("order_block"):
    rep_shape = {}
    rep_ai = {}
    for (cls, shape), v in SHAPE_STATS.items():
        if v["fl"] > 0 and v["by"] > 0 and cls not in rep_shape:
            rep_shape[cls] = shape
            rep_ai[cls] = v["fl"] / v["by"]
    for g in dit_block["order_block"]:
        cls = g["cls"]
        g["shape"] = rep_shape.get(cls, "-")
        ai = rep_ai.get(cls, 0.0)
        g["ai_flop_byte"] = round(ai, 1)
        g["affinity"] = affinity_of(ai, cls)

# ---- DiT 主注意力 FlashAttnFwdSm90 的 FLOPs 注入（flash-attn 库直调，非 aten SDPA）----
# 主 stream 上 120 个 FlashAttnFwdSm90 即 DiT block FA。per-rank S=4096（由 addmm
# (1,4096,3072) 推断），hidden=3072，Ulysses SP x4 → 每 rank 计算 1/4 heads。
# 单 kernel FLOPs = 4·S²·(hidden/SP) = 4·4096²·768 ≈ 5.16e13。
try:
    _fa_ks = [k for k in kern if k["op"] == "FlashAttention"]
    _fa_fl = 4.0 * 4096 * 4096 * (3072 / 4.0)
    _fa_by = (4096 * 768 * 2) * 4  # QKV+O 读写近似
    if _fa_ks:
        n_fa = len(_fa_ks)
        CLASS_ATEN["FA"]["fl"] += _fa_fl * n_fa
        CLASS_ATEN["FA"]["by"] += _fa_by * n_fa
        CLASS_ATEN["FA"]["cnt"] += n_fa
        SHAPE_STATS[("FA", "1x4096x(3072/4sp) flash-attn DiT")] = {
            "count": n_fa, "fl": _fa_fl * n_fa, "by": _fa_by * n_fa,
            "time_us": sum(k["dur"] for k in _fa_ks),
        }
except Exception:
    pass

# 类别耗时用 kernel 实测时长（覆盖 FLOPs 来自 aten shape）
def kernel_time_by_cls():
    t = collections.defaultdict(float)
    for k in kern:
        if k["cls"] in ("MM", "FA", "Conv", "VEC"):
            t[k["cls"]] += k["dur"]
    return t
KERN_TIME = kernel_time_by_cls()

shape_stats = []
for (cls, shape), v in SHAPE_STATS.items():
    # 优先用该规格的 aten host 耗时，其次类别 kernel 耗时（避免用整类时间算单个规格）
    t_us = v["time_us"] if v["time_us"] > 0 else KERN_TIME.get(cls, CLASS_ATEN[cls]["time_us"])
    fl, by = v["fl"], v["by"]
    if fl > 0 and t_us > 0:
        mfu = fl / (PEAK * 1e12 * t_us / 1e6) * 100
        mbu = by / (HBM * 1e9 * t_us / 1e6) * 100
    else:
        mfu = mbu = 0.0
    ai = fl / by if by > 0 and fl > 0 else 0.0
    shape_stats.append({
        "cls": cls, "shape": shape, "count": v["count"],
        "total_ms": round(t_us / 1e3, 2), "avg_ms": round(v["time_us"] / max(v["count"], 1) / 1e3, 3),
        "flops_tflop": round(fl / 1e12, 3), "mfu": round(min(mfu, 99.9), 1),
        "mbu": round(mbu, 1), "ai_flop_byte": round(ai, 1),
        "affinity": affinity_of(ai, cls), "peak_unit": "GPU-SM",
    })
shape_stats.sort(key=lambda x: -x["total_ms"])

# 类别 MFU/MBU（时间用 kernel 实测）
cls_metric = []
CLASS_CN = {"MM": "矩阵乘MM", "FA": "注意力FA", "VEC": "向量VEC", "Conv": "卷积Conv"}
for cls in ["MM", "FA", "Conv", "VEC"]:
    fl = CLASS_ATEN[cls]["fl"]
    by = CLASS_ATEN[cls]["by"]
    t_us = KERN_TIME.get(cls, 0.0)
    mfu = fl / (PEAK * 1e12 * t_us / 1e6) * 100 if (fl > 0 and t_us > 0) else 0
    mbu = by / (HBM * 1e9 * t_us / 1e6) * 100 if (by > 0 and t_us > 0) else 0
    cls_metric.append({
        "cls": cls, "cn": CLASS_CN.get(cls, cls), "cnt": int(CLASS_ATEN[cls]["cnt"]),
        "time_ms": round(t_us / 1e3, 2), "flops_tflop": round(fl / 1e12, 3),
        "mfu": round(min(mfu, 99.9), 1), "mbu": round(mbu, 1),
        "ai_flop_byte": round(fl / by, 1) if by > 0 else 0, "peak_tflops": PEAK,
    })

# block 内类别占比（单 block 平均）
block_cls = []
if dit_block and op_dit_stats:
    span_avg = dit_block["span"]["mean_ms"]
    cls_block = collections.defaultdict(float)
    for op, st in op_dit_stats.items():
        cls_block[st.get("cls", "VEC")] += st["mean_ms"] * block_avg_perop.get(op, 0)
    for cls in ["MM", "FA", "VEC", "Conv"]:
        t = cls_block.get(cls, 0)
        if t > 0:
            block_cls.append({"cls": cls, "cn": CLASS_CN[cls], "time_ms": round(t, 3),
                              "pct_block": round(t / span_avg * 100, 1)})
    block_cls.sort(key=lambda x: -x["time_ms"])

# ================= 通信（NCCL kernel，数据量估算） =================
# AllGather: FSDP 权重。每 block 2 次（attention 权重 / FFN 权重）。
# attention 权重 ≈ 4×(3072×3072×2B)=75.5MB；FFN ≈ 2×(3072×12288×2B)=151MB。
# AlltoAll: Ulysses SP 序列分片。每 block 4 次（Q/K/V/O 各一）。
# 单次 ≈ S_local(4096)×hidden(3072)×2B = 25.2MB。
ag_k = [k for k in kern if k["op"] == "AllGather"]
at_k = [k for k in kern if k["op"] == "AlltoAll"]

def spec_stats(rows):
    """rows: [(size_mb, dur_us)] → 分规格统计 + 总体。"""
    by_size = collections.defaultdict(list)
    for sz, t in rows:
        by_size[sz].append(t)
    specs = []
    total_b = 0.0; total_t = 0.0
    for sz in sorted(by_size, reverse=True):
        ts = by_size[sz]
        total_b += sz * len(ts); total_t += sum(ts)
        specs.append({
            "size_mb": sz, "count": len(ts),
            "mean_ms": round(statistics.mean(ts) / 1e3, 3),
            "std_ms": round(statistics.pstdev(ts) / 1e3, 3),
            "min_ms": round(min(ts) / 1e3, 3), "max_ms": round(max(ts) / 1e3, 3),
            "maxmin_ratio": round(max(ts) / min(ts), 2) if min(ts) > 0 else 0,
            "p50_ms": round(pct_vals(ts, 0.5)[0] / 1e3, 3),
            "p90_ms": round(pct_vals(ts, 0.9)[0] / 1e3, 3),
            "eff_bw": round(sz * len(ts) / 1000.0 / (sum(ts) / 1e6), 2),
            "hist": [{"bin_us": k * 50, "count": v} for k, v in
                     sorted(collections.Counter(int(t / 50) for t in ts).items())],
        })
    all_times = [t for _s, t in rows]
    return {
        "count": len(rows), "total_mb": round(total_b, 1),
        "total_ms": round(total_t / 1e3, 2),
        "eff_bw_gbps": round(total_b / 1000.0 / (total_t / 1e6), 2) if total_t > 0 else 0,
        "specs": specs, "overall_cv": cv(all_times),
        "maxmin_ratio": round(max(all_times) / min(all_times), 2) if all_times and min(all_times) > 0 else 0,
        "hist": [{"bin_us": k * 50, "count": v} for k, v in
                 sorted(collections.Counter(int(t / 50) for t in all_times).items())],
        "per_op_bw": None,
    }

# AllGather 规格：按 stream 区分（tid63=FFN 151MB, tid51=attn 75.5MB,
# tid7=极小前置 AG（10-53us，warmup/收尾小张量，单独成档避免污染 max/min）
ag_rows = []
for k in ag_k:
    if k["tid"] == 63:
        ag_rows.append((151.0, k["dur"]))
    elif k["tid"] == 51:
        ag_rows.append((75.5, k["dur"]))
    else:
        ag_rows.append((2.0, k["dur"]))
at_rows = [(25.2, k["dur"]) for k in at_k]
comm = {
    "allgather": spec_stats(ag_rows),
    "alltoall": spec_stats(at_rows),
}
if at_rows:
    pbw = [25.2 / 1000.0 / (t / 1e6) for t in [k["dur"] for k in at_k] if t > 0]
    comm["alltoall"]["per_op_bw"] = {
        "mean": round(statistics.mean(pbw), 1), "std": round(statistics.pstdev(pbw), 1),
        "min": round(min(pbw), 1), "p50": round(pct_vals(pbw, 0.5)[0], 1),
        "max": round(max(pbw), 1),
    }
    bw_bins = collections.Counter(int(b // 5 * 5) for b in pbw)
    comm["alltoall"]["bw_hist"] = [{"bin_gbps": k, "count": v} for k, v in sorted(bw_bins.items())]

# ================= Host API / 同步 =================
api_rows = []
api_agg = collections.defaultdict(lambda: [0.0, 0, []])
for e in rt:
    nm = e["name"]
    api_agg[nm][0] += e["dur"]
    api_agg[nm][1] += 1
    api_agg[nm][2].append(e["dur"])
for nm, (tot, cnt, durs) in api_agg.items():
    api_rows.append({"level": "cuda", "name": nm, "time_us": tot, "count": cnt,
                     "avg_us": tot / cnt if cnt else 0, "min_us": min(durs) if durs else 0,
                     "max_us": max(durs) if durs else 0})
api_rows.sort(key=lambda r: -r["time_us"])

host_sync = {
    "with_stack": False,
    "copy_": {"count": 0, "host_ms": 0.0},
    "local_scalar": {"count": 0, "host_ms": 0.0},
    "event_sync": {"count": 0, "host_ms": 0.0},
    "memcpy": {"count": 0, "host_ms": 0.0},
    "item": {"count": 0, "host_ms": 0.0},
}
for e in cpu:
    nm = e["name"]
    if nm == "aten::copy_":
        host_sync["copy_"]["count"] += 1
        host_sync["copy_"]["host_ms"] += e["dur"] / 1e3
    elif nm in ("aten::item", "aten::_local_scalar_dense"):
        host_sync["item"]["count"] += 1
        host_sync["item"]["host_ms"] += e["dur"] / 1e3
        host_sync["local_scalar"]["count"] += 1
        host_sync["local_scalar"]["host_ms"] += e["dur"] / 1e3
for e in rt:
    if e["name"] in ("cudaEventSynchronize", "cudaStreamSynchronize", "cuEventSynchronize"):
        host_sync["event_sync"]["count"] += 1
        host_sync["event_sync"]["host_ms"] += e["dur"] / 1e3
for e in mcp:
    if "DtoH" in e["name"]:
        host_sync["memcpy"]["count"] += 1
        host_sync["memcpy"]["host_ms"] += e["dur"] / 1e6  # gpu_memcpy dur 为 ns
host_sync["item"]["host_ms"] = round(host_sync["item"]["host_ms"], 2)
host_sync["local_scalar"]["host_ms"] = round(host_sync["local_scalar"]["host_ms"], 2)
host_sync["copy_"]["host_ms"] = round(host_sync["copy_"]["host_ms"], 2)
host_sync["event_sync"]["host_ms"] = round(host_sync["event_sync"]["host_ms"], 2)
host_sync["memcpy"]["host_ms"] = round(host_sync["memcpy"]["host_ms"], 2)

# ================= 内存（torch-profiler 未开内存时间线） =================
mem_total = 0
for d in DEV:
    mem_total = max(mem_total, f(d.get("totalGlobalMem", 0)))
mem = {"pta_peak_alloc_mb": 0, "pta_peak_reserved_mb": round(mem_total / 1e6, 1),
       "app_peak_reserved_mb": round(mem_total / 1e6, 1), "timeline": []}

# ================= VAE 算子（VAE 区间） =================
vae_ops = []
vae_shape_stats = []
if segments:
    vae_ranges = [(t0, bigfa[0]["t1"]), (bigfa[1]["ts"], t_end)]
    vt = collections.defaultdict(list)
    for k in kern:
        if any(a <= k["ts"] < b for a, b in vae_ranges):
            if k["cls"] == "Comm":
                continue
            vt[k["op"]].append(k["dur"])
    vae_total = sum(sum(v) for v in vt.values()) or 1.0
    for t, vals in sorted(vt.items(), key=lambda kv: -sum(kv[1]))[:14]:
        vae_ops.append({
            "op": t, "count": len(vals), "total_ms": round(sum(vals) / 1e3, 2),
            "mean_ms": round(statistics.mean(vals) / 1e3, 3),
            "std_ms": round(statistics.pstdev(vals) / 1e3, 3),
            "pct_vae": round(sum(vals) / vae_total * 100, 1),
            "ai_flop_byte": 0.0, "affinity": "-", "cls": cls_of(t),
        })
    # VAE Conv shape
    conv_k = [k for k in kern if k["cls"] == "Conv"]
    if conv_k:
        vae_conv_t = sum(k["dur"] for k in conv_k)
        for (cls, shape), v in list(SHAPE_STATS.items()):
            if cls != "Conv":
                continue
            fl = v["fl"]
            mfu = fl / (PEAK * 1e12 * vae_conv_t / 1e6) * 100 if fl > 0 and vae_conv_t > 0 else 0
            mbu = v["by"] / (HBM * 1e9 * vae_conv_t / 1e6) * 100 if v["by"] > 0 and vae_conv_t > 0 else 0
            vae_shape_stats.append({
                "shape": shape, "count": v["count"], "total_ms": round(vae_conv_t / 1e3, 2),
                "mfu": round(min(mfu, 99.9), 1), "mbu": round(mbu, 1),
                "mac_avg": "-", "mte_avg": "-",
            })
        vae_shape_stats.sort(key=lambda x: -x["total_ms"])

# ================= Step 相位 =================
step = {"stage_total": round((t_end - t0) / 1e3, 2), "wait": 0.0}
_comp, _commn, _commt, _comm_notov, _free, _busy = phase_decomp(t0, t_end)
step.update({"computing": round(_comp / 1e3, 2),
             "comm_not_overlapped": round(_comm_notov / 1e3, 2),
             "comm_overlapped": round((_commt - _comm_notov) / 1e3, 2),
             "comm_total": round(_commt / 1e3, 2),
             "free": round(max(_free, 0) / 1e3, 2), "preparing": 0.0})

# ================= op_stats（全 Step 设备侧 Top，owner=DiT/VAE） =================
op_stats = []
op_tot = collections.defaultdict(float)
op_cnt = collections.defaultdict(int)
for k in kern:
    if k["cls"] in ("MM", "FA", "Conv", "VEC"):
        op_tot[k["op"]] += k["dur"]
        op_cnt[k["op"]] += 1
for op, tot in sorted(op_tot.items(), key=lambda kv: -kv[1]):
    cls = cls_of(op)
    op_stats.append({
        "op": op, "core": "GPU-SM", "count": op_cnt[op],
        "total_us": tot, "avg_us": tot / op_cnt[op], "max_us": 0.0,
        "ratio": round(tot / max((t_end - t0), 1) * 100, 2),
        "cls": cls, "owner": "DiT" if cls != "Conv" else "VAE",
        "ai_flop_byte": 0.0, "affinity": "-",
    })

# ================= 融合分析（H20：torch.compile/cuDNN/SDPA 口径，严格全匹配） =================
fusion = {"order_block": dit_block["order_block"] if dit_block and dit_block.get("order_block") else []}

def build_aligned_groups(order):
    seq_ops = [g["op"] for g in order]
    # NVIDIA 侧"已实现"参考：torch.compile(inductor) 的常见融合 pattern、
    # cuDNN/cuBLAS 后端、PyTorch SDPA(flash-attn)。只有单个已实现算子能覆盖整组
    # 序列才算「已实现」；flash-attn 已覆盖注意力自身。
    group_defs = [
        {"name": "FFN(GELU): MatMul+Gelu+MatMul", "ops": ["MatMul", "Gelu", "MatMul"],
         "impl": "torch.compile(inductor) 可将 fc1+gelu+fc2 整组融合为单个 CUDA Graph 节点",
         "state": "已实现"},
        {"name": "注意力+激活链: MatMul+Gelu+MatMul", "ops": ["MatMul", "Elementwise", "MatMul"],
         "impl": "torch.compile 通用 pattern（GEMM+elementwise+GEMM）",
         "state": "已实现"},
        {"name": "归一化链: Elementwise+Reduce+Rsqrt+Elementwise",
         "ops": ["Elementwise", "Reduce", "Rsqrt", "Elementwise"],
         "impl": "torch.compile 可融合 RMSNorm/LayerNorm 全部元素算子",
         "state": "已实现"},
        {"name": "注意力+FA: Elementwise+FlashAttention",
         "ops": ["Elementwise", "FlashAttention"],
         "impl": "flash-attn 覆盖注意力内核；前置 Q 缩放可用 SDPA scale 参数并入（输入重排未覆盖）",
         "state": "未实现"},
        {"name": "Cast/拷贝链: Cast+Elementwise 批量", "ops": ["Cast", "Elementwise"],
         "impl": "torch.compile 可融合 bf16 拷贝与后续元素算子",
         "state": "已实现"},
    ]
    groups = []
    span_avg = dit_block["span"]["mean_ms"] if dit_block else 1.0
    VEC_OPS = {"Gelu", "Elementwise", "Reduce", "Rsqrt", "Cast"}
    for gd in group_defs:
        ops = gd["ops"]
        matched = None
        for i in range(len(seq_ops) - len(ops) + 1):
            if seq_ops[i:i + len(ops)] == ops:
                matched = order[i:i + len(ops)]
                break
        if not matched:
            continue
        cur = sum(g["dur_us"] for g in matched) / 1e3
        vec_part = sum(g["dur_us"] for g in matched if g["op"] in VEC_OPS) / 1e3
        save = min(vec_part * 0.4 + 0.05, cur * 0.7)
        groups.append({
            "name": gd["name"], "ops": list(ops), "impl": gd["impl"], "state": gd["state"],
            "cur_ms": round(cur, 2), "vec_part_ms": round(vec_part, 2),
            "save_ms": round(save, 2), "save_pct": round(save / span_avg * 100, 1),
            "counted_short": 1 if gd["state"] == "已实现" else 0,
        })
    return groups

fusion["groups"] = build_aligned_groups(fusion["order_block"])
fusion["est"] = {"mid_mb": 25.2, "t_save_one_us": round(25.2 * 2 / (HBM * 1e9) * 1e6, 1)}
fusion["total_save_short_ms"] = round(sum(g["save_ms"] for g in fusion["groups"] if g.get("counted_short")), 2)
fusion["total_save_long_ms"] = round(sum(g["save_ms"] for g in fusion["groups"]), 2)
fusion["total_save_ms"] = fusion["total_save_short_ms"]
fusion["count_short"] = sum(1 for g in fusion["groups"] if g.get("counted_short"))
fusion["count_long"] = len(fusion["groups"])
if dit_block:
    b = dit_block["span"]["mean_ms"]
    fusion["block_before_ms"] = b
    fusion["block_after_ms"] = round(max(b - fusion["total_save_short_ms"], 0.5), 2)
    fusion["block_speedup"] = round(b / fusion["block_after_ms"], 2) if fusion["block_after_ms"] > 0 else 1
    fusion["block_after_short_ms"] = fusion["block_after_ms"]
    fusion["block_after_long_ms"] = round(max(b - fusion["total_save_long_ms"], 0.5), 2)
    fusion["block_speedup_short"] = fusion["block_speedup"]
    fusion["block_speedup_long"] = round(b / fusion["block_after_long_ms"], 2) if fusion["block_after_long_ms"] > 0 else 1

# 内容规格
seqs = []
for e in cpu:
    nm = e["name"]
    dims = (e.get("args") or {}).get("Input Dims") or []
    if nm == "aten::scaled_dot_product_attention" and len(dims) >= 1 and len(dims[0]) >= 3:
        seqs.append(dims[0][-3])
S_dit = max(seqs) if seqs else 4096
latent = 16384  # VAE 大 FA 1x16384x384 → latent 128x128
meta["content"] = ("图生图编辑（qwen_edit_4gpu）4xH20 · DiT 主序列 S=4096/rank"
                   "（Ulysses SP x4 → 全局 latent 128x128=16384，FA 1x4096xHxD, hidden=3072）"
                   " · text 111 token · edit 条件 28x28(784)x1280 · VAE latent 128x128 · BF16")

result = {
    "meta": meta, "step": step, "op_stats": op_stats,
    "segments": segments, "dit_block": dit_block,
    "op_dit_stats": op_dit_stats, "block_avg_perop": block_avg_perop,
    "cls_metric": cls_metric, "block_cls": block_cls, "shape_stats": shape_stats,
    "fusion": fusion, "comm": comm, "api": api_rows,
    "mem": mem, "host_sync": host_sync, "vae_ops": vae_ops, "vae_shape_stats": vae_shape_stats,
}

with open(args.output, "w", encoding="utf-8") as fh:
    json.dump(result, fh, ensure_ascii=False, indent=1)
print("OK ->", args.output)
print("segments:", segments)
print("block span:", dit_block["span"] if dit_block else None)
print("block recon:", dit_block.get("recon") if dit_block else None)
print("fusion before/after/speedup:", fusion.get("block_before_ms"), fusion.get("block_after_ms"), fusion.get("block_speedup"))
print("fusion short(long): save", fusion.get("total_save_short_ms"), "/", fusion.get("total_save_long_ms"),
      "| after", fusion.get("block_after_short_ms"), "/", fusion.get("block_after_long_ms"),
      "| speedup", fusion.get("block_speedup_short"), "/", fusion.get("block_speedup_long"))
print("fusion groups:", [(g["name"], g["state"], g["save_ms"]) for g in fusion.get("groups", [])])
print("comm:", {k: (v["count"], v["total_mb"], v["eff_bw_gbps"]) for k, v in comm.items()})
print("cls_metric:", [(c["cls"], c["mfu"], c["mbu"]) for c in cls_metric])
