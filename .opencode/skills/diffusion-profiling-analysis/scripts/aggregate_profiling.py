# -*- coding: utf-8 -*-
"""昇腾 Profiling 聚合脚本（diffusion-profiling-analysis skill）。

用法：
  python aggregate_profiling.py <profiling_dir> \
      [--peak-fp16 425] [--peak-cube 378] [--peak-vec 47] [--hbm-bw 1400] \
      [-o profiling_data.json]

输入：昇腾 profiling 目录（含 ASCEND_PROFILER_OUTPUT/ 与 msprof_*.db）。
输出：聚合 JSON（供 generate_report.py 生成 HTML）。

保留的会话逻辑：
- 主 stream(pid 547206560, tid=54) 两个 >20ms 大 FA 为 VAE encode/decode 边界；
- DiT 区间内 FA>0.8ms 为 block 边界；
- compute/comm/free 用 Overlap Analysis(pid 547207104)；
- TASK.startNs = trace.ts × 1000；通信数据量 = COMMUNICATION_OP.count × dtype 字节；
- op owner(DiT/VAE)；MFU/MBU/AI；Bound 判定；融合组按执行序连续区间对齐、
  save% 以 block 周期为基准、前后统一 span 口径。

v2 变更：
- 算子名用 profiling 全名 `_` 分割的尾部（如 aclnnAddmm_MatMulV3Common_MatMulV3 → MatMulV3），
  shape/dtype 均来自 SQLite COMPUTE_TASK_INFO 全名（不截断）；
- 单 block 执行序与 per-op 统计改由 SQLite 任务行（全名+shape）构建；
- 增加计算强度 AI(flop/byte) 与芯片亲和性判定（Cube/Vec 阈值）：
  算子 AI > 芯片 AI → 算力亲和，否则带宽亲和；
- block 对账：DiT 总时长 = block 覆盖(Σ FA→FA 周期) + 首 block 前置准备 + 收尾，
  保证 block 数×单 block 耗时与概览 DiT 耗时自洽（给出 pre/covered/post 分解）。
"""
import csv, json, os, sys, glob, argparse, collections, statistics, sqlite3

def f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return 0.0

def pct_vals(vals, *ps):
    vs = sorted(vals)
    n = len(vs)
    out = []
    for p in ps:
        out.append(round(vs[min(int(n * p), n - 1)], 3))
    return out

def cv(vals):
    if len(vals) < 2:
        return 0.0
    m = statistics.mean(vals)
    return round(statistics.pstdev(vals) / m, 3) if m > 0 else 0.0

# ================= CLI =================
ap = argparse.ArgumentParser(description="昇腾 Profiling 数据聚合")
ap.add_argument("profiling_dir", help="profiling 目录（含 ASCEND_PROFILER_OUTPUT/ 与 msprof_*.db）")
ap.add_argument("--peak-fp16", type=float, default=425.0, help="FP16 整卡峰值 TFLOPS")
ap.add_argument("--peak-cube", type=float, default=378.0, help="Cube 峰值 TFLOPS")
ap.add_argument("--peak-vec", type=float, default=47.0, help="Vector 峰值 TFLOPS")
ap.add_argument("--hbm-bw", type=float, default=1400.0, help="HBM 带宽 GB/s（MBU/融合收益分母）")
ap.add_argument("-o", "--output", default="profiling_data.json", help="输出 JSON 路径")
args = ap.parse_args()

ROOT = args.profiling_dir
if not os.path.isdir(ROOT):
    sys.exit("profiling 目录不存在: %s" % ROOT)

# 自动定位子目录
AO = os.path.join(ROOT, "ASCEND_PROFILER_OUTPUT")
if not os.path.isdir(AO):
    sys.exit("未找到 ASCEND_PROFILER_OUTPUT/，请确认是 profiling 目录")
db_cands = glob.glob(os.path.join(ROOT, "PROF_*", "msprof_*.db")) + \
           glob.glob(os.path.join(ROOT, "msprof_*.db"))
if not db_cands:
    sys.exit("未找到 msprof_*.db")
DB = db_cands[0]
TRACE = os.path.join(AO, "trace_view.json")

# 元信息（尝试从 profiler_info_0.json 读版本，失败用默认）
meta = {
    "cann_version": "9.0.0", "torch_npu_version": "2.10.0", "rank": "0",
    "parallelism": "", "model": "",
    "peak_fp16_tflops": args.peak_fp16, "peak_cube_tflops": args.peak_cube,
    "peak_vec_tflops": args.peak_vec, "hbm_bw_gbps": args.hbm_bw,
    "num_inference_steps": None, "profiled_steps": None, "content": "",
}
info_path = os.path.join(ROOT, "profiler_info_0.json")
if os.path.exists(info_path):
    try:
        info = json.load(open(info_path, encoding="utf-8"))
        meta["cann_version"] = info.get("cann_version", meta["cann_version"])
        meta["torch_npu_version"] = info.get("torch_npu_version", meta["torch_npu_version"])
        meta["rank"] = info.get("rank_id", "0")
    except Exception:
        pass

# 芯片 AI 阈值（flop/byte，亲和性判据：算子 AI > 芯片 AI → 算力亲和）
AI_CHIP_CUBE = round(args.peak_cube * 1e12 / (args.hbm_bw * 1e9), 1)  # 378T/1400G = 270
AI_CHIP_VEC = round(args.peak_vec * 1e12 / (args.hbm_bw * 1e9), 1)    # 47T/1400G = 33.6
meta["ai_chip_cube_flop_byte"] = AI_CHIP_CUBE
meta["ai_chip_vec_flop_byte"] = AI_CHIP_VEC

def affinity_of(ai, cls):
    """算子 AI > 芯片 AI → 算力亲和；否则带宽亲和。"""
    th = AI_CHIP_CUBE if cls in ("MM", "FA", "Conv") else AI_CHIP_VEC
    if not ai or ai <= 0:
        return "-"
    return "算力亲和" if ai > th else "带宽亲和"

def _top(counter, default):
    return counter.most_common(1)[0][0] if counter else default

# profiling_meta.txt（父目录或同级）→ 并行策略/step
for cand in (os.path.join(os.path.dirname(ROOT), "profiling_meta.txt"),
             os.path.join(ROOT, "profiling_meta.txt")):
    if os.path.exists(cand):
        try:
            pm = {}
            for line in open(cand, encoding="utf-8"):
                if "=" in line:
                    k, v = line.strip().split("=", 1)
                    pm[k.strip()] = v.strip()
            if pm.get("use_cfg_parallel") == "True":
                meta["parallelism"] = "CFG x%s" % pm.get("cfg_degree", "?")
            if pm.get("sp_ulysses_degree") and pm.get("sp_ulysses_degree") != "1":
                meta["parallelism"] += (" + " if meta["parallelism"] else "") + \
                    "Ulysses SP x%s" % pm["sp_ulysses_degree"]
            if pm.get("sp_ring_degree") and pm.get("sp_ring_degree") != "1":
                meta["parallelism"] += (" + " if meta["parallelism"] else "") + \
                    "Ring SP x%s" % pm["sp_ring_degree"]
            meta["num_inference_steps"] = int(pm["num_inference_steps"]) if pm.get("num_inference_steps") else None
        except Exception:
            pass
        break

# ================= 1. step trace =================
step = {}
_STEP_MAP = {
    "Computing": "computing", "Communication(Not Overlapped)": "comm_not_overlapped",
    "Overlapped": "comm_overlapped", "Communication": "comm_total", "Free": "free",
    "Stage": "stage_total", "Preparing": "preparing",
}
with open(os.path.join(AO, "step_trace_time.csv")) as fh:
    for r in csv.DictReader(fh):
        for k in r:
            if k in _STEP_MAP:
                step[_STEP_MAP[k]] = f(r[k])
        break
step.setdefault("wait", 0.0)

# ================= 2. op_statistic =================
op_stats = []
OP_CLASSES = {
    "MatMulV3": "MM", "Conv3DV2": "Conv", "FlashAttentionScore": "FA",
    "Mul": "VEC", "PadV3": "VEC", "AdaLayerNormV2": "VEC", "Cast": "VEC", "Add": "VEC",
    "Transpose": "VEC", "ConcatD": "VEC", "Addcmul": "VEC", "Gelu": "VEC", "RealDiv": "VEC",
    "RotaryPositionEmbedding": "VEC", "Swish": "VEC", "TensorMove": "VEC", "SelectV2": "VEC",
    "RmsNorm": "VEC", "BatchMatMulV3": "MM", "Conv2DV2": "Conv", "LpNormV2": "VEC",
    "ResizeNearestNeighborV2": "VEC", "BroadcastTo": "VEC", "ViewCopy": "VEC",
}
# 算子归属：DiT / VAE（按 trace 时间窗统计）
OP_OWNER = {
    "MatMulV3": "DiT", "FlashAttentionScore": "DiT", "AdaLayerNormV2": "DiT",
    "ConcatD": "DiT", "Addcmul": "DiT", "Gelu": "DiT", "RotaryPositionEmbedding": "DiT",
    "SelectV2": "DiT", "RmsNorm": "DiT", "BatchMatMulV3": "DiT", "Neg": "DiT",
    "EqScalar": "DiT", "SoftmaxV2": "DiT", "IsNegInf": "DiT",
    "Conv3DV2": "VAE", "Conv2DV2": "VAE", "PadV3": "VAE", "RealDiv": "VAE",
    "LpNormV2": "VAE", "ResizeNearestNeighborV2": "VAE", "Swish": "VAE", "Mul": "VAE",
    "Add": "VAE", "Muls": "VAE", "Adds": "VAE",
}
with open(os.path.join(AO, "op_statistic.csv")) as fh:
    for r in csv.DictReader(fh):
        op_stats.append({
            "op": r["OP Type"], "core": r["Core Type"], "count": int(r["Count"]),
            "total_us": f(r["Total Time(us)"]), "avg_us": f(r["Avg Time(us)"]),
            "max_us": f(r["Max Time(us)"]), "ratio": f(r["Ratio(%)"]),
            "cls": OP_CLASSES.get(r["OP Type"], "Other"),
            "owner": OP_OWNER.get(r["OP Type"], "DiT"),
            "ai_flop_byte": 0.0, "affinity": "-",
        })

# ================= 3. kernel_details =================
rows = []
with open(os.path.join(AO, "kernel_details.csv"), encoding="utf-8", errors="replace") as fh:
    for r in csv.DictReader(fh):
        rows.append(r)

def classify_kernel(r):
    n = r["Name"]; c = r["Accelerator Core"]
    if c == "COMMUNICATION":
        return "Comm"
    if "FlashAttention" in n:
        return "FA"
    if "Addmm" in n or "MatMul" in n or "Matmul" in n:
        return "MM"
    if "Conv" in n:
        return "Conv"
    if c == "AI_VECTOR_CORE":
        return "VEC"
    return "Other"

def bound_of(r):
    c = r["Accelerator Core"]
    if c in ("AI_CORE", "MIX_AIC"):
        mac = f(r["aic_mac_ratio"]); scalar = f(r["aic_scalar_ratio"])
        mte = max(f(r["aic_mte1_ratio"]), f(r["aic_mte2_ratio"]), f(r["aic_mte3_ratio"]))
    else:
        mac = f(r["aiv_vec_ratio"]); scalar = f(r["aiv_scalar_ratio"])
        mte = max(f(r["aiv_mte2_ratio"]), f(r["aiv_mte3_ratio"]))
    m = max(mac, mte, scalar)
    if m < 0.4:
        return "Balanced"
    if mac == m:
        return "Compute"
    if mte == m:
        return "Bandwidth"
    return "Scalar"

def tail_of(nm):
    return nm.split("_")[-1] if "_" in nm else nm

CLASS_CN = {"FA": "注意力FA", "MM": "矩阵乘MM", "VEC": "向量VEC", "Conv": "卷积Conv", "Comm": "通信", "Other": "其他"}

# tail → 类别 / Bound（来自 kernel_details 全名）
TAIL_CLS = collections.defaultdict(collections.Counter)
TAIL_BOUND = collections.defaultdict(collections.Counter)
for r in rows:
    t = tail_of(r["Name"])
    TAIL_CLS[t][classify_kernel(r)] += 1
    TAIL_BOUND[t][bound_of(r)] += 1

def tail_cls(t):
    return _top(TAIL_CLS.get(t), "Other")

def tail_bound(t):
    return _top(TAIL_BOUND.get(t), "-")

# ================= 3.5 FLOPs / bytes 工具（供 order_block / vae / shape 用）=================
def parse_shape(s):
    if not s or s == "N/A":
        return None
    s = s.strip().strip('"')
    out = []
    for part in s.split(";"):
        part = part.strip()
        if not part:
            continue
        try:
            out.append(tuple(int(x) for x in part.split(",") if x.strip() != ""))
        except ValueError:
            continue
    return out

def shape_flops(name, in_shapes, out_shapes):
    ish = in_shapes or []
    osh = out_shapes or []
    if "FlashAttention" in name:
        q = None
        for s in ish:
            if len(s) >= 2:
                q = s; break
        if q:
            if len(q) == 4:
                S, H, D = q[-3], q[-2], q[-1]
            elif len(q) == 3:
                S, H, D = q[0], q[1], q[2]
            else:
                S, D = q[-2], q[-1]
                H = 1
            return 4.0 * S * S * H * D
    if ("Addmm" in name or "MatMul" in name or "Matmul" in name) and len(ish) >= 2 and len(ish[0]) >= 2 and len(ish[1]) >= 2:
        return 2.0 * ish[0][0] * ish[1][0] * ish[0][-1]
    if "Conv" in name and len(ish) >= 2 and len(ish[0]) >= 3 and len(ish[1]) >= 3:
        Cin = ish[0][1]; Cout = ish[1][0]
        kdim = 1
        for x in ish[1][2:]:
            kdim *= x
        spatial = 1
        for x in ish[0][2:]:
            spatial *= x
        return 2.0 * spatial * Cin * Cout * kdim
    return None

def tensor_bytes(shape, dtype):
    nb = {"DT_BF16": 2, "DT_FLOAT": 4, "DT_INT32": 4, "DT_INT64": 8}.get(dtype, 2)
    n = 1
    for x in shape:
        n *= x
    return n * nb

def flops_bytes(name, ish_str, idt_str, osh_str, odt_str):
    """按单个实例估算 FLOPs 与读写字节（含 VEC 兜底 2·numel）。"""
    ish = parse_shape(ish_str); osh = parse_shape(osh_str)
    fl = shape_flops(name, ish, osh)
    if fl is None and osh and len(osh[0]) >= 1:
        numel = 1
        for x in osh[0]:
            numel *= x
        fl = 2.0 * numel
    if fl is None and ish and len(ish[0]) >= 1:
        numel = 1
        for x in ish[0]:
            numel *= x
        fl = 2.0 * numel
    dt = (idt_str or "").split(";") if idt_str else []
    byt = 0.0
    for i, s in enumerate(ish or []):
        d = dt[i].strip().replace("DT_", "") if i < len(dt) else "BF16"
        d = "DT_" + d if d and not d.startswith("DT_") else d
        byt += tensor_bytes(s, d)
    for s in (osh or []):
        byt += tensor_bytes(s, "DT_BF16")
    return (fl or 0.0), byt

# 每 tail（kernel 名尾部）聚合 FLOPs/bytes/耗时 → op_stats 与 shape 的 AI 来源
TAIL_AI = {}
_tail_agg = collections.defaultdict(lambda: [0.0, 0.0, 0.0])
for r in rows:
    t = tail_of(r["Name"])
    fl, byt = flops_bytes(r["Name"], r["Input Shapes"], r["Input Data Types"],
                          r["Output Shapes"], r["Output Data Types"])
    _tail_agg[t][0] += fl; _tail_agg[t][1] += byt
for t, (fl, byt, _) in _tail_agg.items():
    TAIL_AI[t] = (fl / byt) if byt > 0 and fl > 0 else 0.0
# 注入 op_stats（OP Type 即 kernel 尾部）
for op in op_stats:
    ai = TAIL_AI.get(op["op"], 0.0)
    op["ai_flop_byte"] = round(ai, 1)
    op["affinity"] = affinity_of(ai, op["cls"])

# ================= 4. 通信（SQLite） =================
con = sqlite3.connect(DB)
cur = con.cursor()
strmap = dict(cur.execute("SELECT id, value FROM STRING_IDS").fetchall())
dtype_bytes = {0:1,1:2,2:4,3:2,4:4,5:8,6:8,7:1,8:2,9:4,10:8,11:2,12:16,14:1,15:1,16:1,17:1}
comm_rows = cur.execute("SELECT opName, startNs, endNs, dataType, count FROM COMMUNICATION_OP").fetchall()

alltoall_times = []
allgather_groups = collections.defaultdict(list)
for opName, st, en, dt, count in comm_rows:
    nm = strmap.get(opName, str(opName))
    t_us = ((en or 0) - (st or 0)) / 1e3
    if "alltoall" in nm:
        alltoall_times.append(((count or 0) * dtype_bytes.get(dt, 2), t_us))
    elif "allGather" in nm:
        sz = (count or 0) * dtype_bytes.get(dt, 2)
        allgather_groups[sz].append(t_us)

def comm_stats(items):
    by_size = collections.defaultdict(list)
    for sz, t in items:
        by_size[sz].append(t)
    specs = []
    total_b = 0.0; total_t = 0.0
    for sz in sorted(by_size, reverse=True):
        ts = by_size[sz]
        total_b += sz * len(ts); total_t += sum(ts)
        specs.append({
            "size_mb": round(sz / 1e6, 1), "count": len(ts),
            "mean_ms": round(statistics.mean(ts) / 1e3, 3),
            "std_ms": round(statistics.pstdev(ts) / 1e3, 3),
            "min_ms": round(min(ts) / 1e3, 3), "max_ms": round(max(ts) / 1e3, 3),
            "maxmin_ratio": round(max(ts) / min(ts), 2) if min(ts) > 0 else 0,
            "p50_ms": round(pct_vals(ts, 0.5)[0] / 1e3, 3),
            "p90_ms": round(pct_vals(ts, 0.9)[0] / 1e3, 3),
            "eff_bw": round(sz * len(ts) / 1e9 / (sum(ts) / 1e6), 2),
            # 同规格耗时分布（4.3 章节每类通信只呈现此图）
            "hist": [{"bin_us": k * 100, "count": v} for k, v in
                     sorted(collections.Counter(int(t / 100) for t in ts).items())],
        })
    all_times = [t for sz, t in items]
    return {
        "count": len(items), "total_mb": round(total_b / 1e6, 1),
        "total_ms": round(total_t / 1e3, 2), "eff_bw_gbps": round(total_b / 1e9 / (total_t / 1e6), 2),
        "specs": specs, "overall_cv": cv(all_times),
        "maxmin_ratio": round(max(all_times) / min(all_times), 2) if all_times and min(all_times) > 0 else 0,
        "hist": [{"bin_us": k * 100, "count": v} for k, v in sorted(collections.Counter(int(t / 100) for t in all_times).items())],
        "per_op_bw": None,
    }

comm = {
    "allgather": comm_stats([(sz, t) for sz, ts in allgather_groups.items() for t in ts]),
    "alltoall": comm_stats(alltoall_times),
}
if alltoall_times:
    sz0 = alltoall_times[0][0]
    pbw = [sz / 1e9 / (t / 1e6) for sz, t in alltoall_times if t > 0]
    comm["alltoall"]["per_op_bw"] = {
        "mean": round(statistics.mean(pbw), 1), "std": round(statistics.pstdev(pbw), 1),
        "min": round(min(pbw), 1), "p50": round(pct_vals(pbw, 0.5)[0], 1), "max": round(max(pbw), 1),
    }
    bw_bins = collections.Counter(int(b // 5 * 5) for b in pbw)
    comm["alltoall"]["bw_hist"] = [{"bin_gbps": k, "count": v} for k, v in sorted(bw_bins.items())]

# ================= 5. Host API =================
api_rows = []
with open(os.path.join(AO, "api_statistic.csv")) as fh:
    for r in csv.DictReader(fh):
        api_rows.append({"level": r["Level"], "name": r["API Name"], "time_us": f(r["Time(us)"]),
                         "count": int(r["Count"]), "avg_us": f(r["Avg(us)"]),
                         "min_us": f(r["Min(us)"]), "max_us": f(r["Max(us)"])})
api_rows.sort(key=lambda r: -r["time_us"])

# ================= 6. 内存 =================
mem = {"pta_peak_alloc_mb": 0, "pta_peak_reserved_mb": 0, "app_peak_reserved_mb": 0, "timeline": []}
mem_rows = []
with open(os.path.join(AO, "memory_record.csv")) as fh:
    for r in csv.DictReader(fh):
        mem_rows.append(r)
        if r["Component"] == "PTA":
            mem["pta_peak_alloc_mb"] = max(mem["pta_peak_alloc_mb"], f(r["Total Allocated(MB)"]))
            mem["pta_peak_reserved_mb"] = max(mem["pta_peak_reserved_mb"], f(r["Total Reserved(MB)"]))
        elif r["Component"] == "APP":
            mem["app_peak_reserved_mb"] = max(mem["app_peak_reserved_mb"], f(r["Total Reserved(MB)"]))
pta_alloc = sorted((f(r["Timestamp(us)"]), f(r["Total Allocated(MB)"])) for r in mem_rows if r["Component"] == "PTA")
if pta_alloc:
    base = pta_alloc[0][0]
    bins = collections.defaultdict(float)
    for t, a in pta_alloc:
        bins[int((t - base) // 200000)] = max(bins[int((t - base) // 200000)], a)
    mem["timeline"] = [{"ms": k * 200, "alloc_mb": round(v, 1)} for k, v in sorted(bins.items())]
for k in ("pta_peak_alloc_mb", "pta_peak_reserved_mb", "app_peak_reserved_mb"):
    mem[k] = round(mem[k], 1)

# ================= 7. trace: 三段划分 + DiT block =================
data = json.load(open(TRACE, encoding="utf-8"))

# 关联 TASK + COMPUTE_TASK_INFO 获取 per-op 全名 + shape/dtype（TASK.startNs = trace.ts*1000）
con2 = sqlite3.connect(DB)
cur2 = con2.cursor()
_strmap = dict(cur2.execute("SELECT id, value FROM STRING_IDS").fetchall())
def S_(i):
    try:
        return _strmap.get(i, str(i))
    except Exception:
        return str(i)
# 主 stream 一般为 54，取该 stream 的 task
try:
    stream_id = cur2.execute("SELECT DISTINCT streamId FROM TASK WHERE taskType=81 LIMIT 1").fetchone()
    MAIN_TID = stream_id[0] if stream_id else 54
except Exception:
    MAIN_TID = 54
_task_rows = cur2.execute(
    "SELECT t.startNs, t.endNs, t.streamId, c.name, c.inputShapes, c.inputDataTypes, c.outputShapes, c.outputDataTypes "
    "FROM TASK t JOIN COMPUTE_TASK_INFO c ON t.globalTaskId=c.globalTaskId WHERE t.streamId=? ORDER BY t.startNs",
    (MAIN_TID,)).fetchall()
con2.close()

dev = [(float(e["ts"]), e.get("dur", 0), e["name"], e["tid"]) for e in data if e["ph"] == "X" and e["pid"] == 547206560]
dev.sort()
t0 = dev[0][0]
bigfa = [(ts, dur, nm) for ts, dur, nm, tid in dev if "FlashAttentionScore" in nm and dur > 20000]
segments = None
dit_block = None
op_dit_stats = {}
block_avg_perop = {}
if len(bigfa) >= 2:
    vae_en_end = bigfa[0][0] + bigfa[0][1]
    vae_de_start = bigfa[1][0]
    t_end = max(ts + dur for ts, dur, nm, tid in dev)
    segments = {
        "vae_encode_ms": round((vae_en_end - t0) / 1e3, 2),
        "dit_ms": round((vae_de_start - vae_en_end) / 1e3, 2),
        "vae_decode_ms": round((t_end - vae_de_start) / 1e3, 2),
        "total_ms": round((t_end - t0) / 1e3, 2),
    }
    fa_ts = [ts for ts, dur, nm, tid in dev if vae_en_end <= ts < vae_de_start and tid == MAIN_TID
             and "FlashAttentionScore" in nm and dur > 800]

    # ---- 单 block 执行序（中间稳定 block，SQLite 全名 + shape）----
    order_block = None
    if len(fa_ts) > 1:
        bi = len(fa_ts) // 2
        bA, bB = fa_ts[bi], fa_ts[bi + 1]
        seq = []
        for st, en, stid, nm, ish, idt, osh, odt in _task_rows:
            if bA * 1000 <= st < bB * 1000:
                full = S_(nm)
                t = tail_of(full)
                if t in ("DAVID", "CCU"):
                    continue
                dur = (en - st) / 1e3
                if seq and seq[-1]["op"] == t:
                    seq[-1]["dur_us"] += dur
                else:
                    cls = tail_cls(t)
                    fl, byt = flops_bytes(full, S_(ish), S_(idt), S_(osh), S_(odt))
                    ai = (fl / byt) if byt > 0 and fl > 0 else 0.0
                    seq.append({
                        "op": t, "dur_us": round(dur, 1),
                        "shape": S_(ish).strip().strip('"')[:66],
                        "dtype": S_(idt).replace("DT_", "")[:28],
                        "cls": cls, "bound": tail_bound(t),
                        "ai_flop_byte": round(ai, 1), "affinity": affinity_of(ai, cls),
                    })
        span_ms = (bB - bA) / 1e3
        for g in seq:
            g["pct"] = round(g["dur_us"] / 1e3 / span_ms * 100, 1)
        order_block = seq

    # ---- per-op 跨 block 统计（tail 名）----
    op_by_type = collections.defaultdict(list)
    op_reps = collections.defaultdict(list)
    for i in range(len(fa_ts) - 1):
        bA, bB = fa_ts[i], fa_ts[i + 1]
        for st, en, stid, nm, ish, idt, osh, odt in _task_rows:
            if bA * 1000 <= st < bB * 1000:
                full = S_(nm)
                t = tail_of(full)
                if t in ("DAVID", "CCU"):
                    continue
                op_by_type[t].append((en - st) / 1e3)
                op_reps[t].append((full, S_(ish), S_(idt), S_(osh), S_(odt)))

    # ---- block 周期 / compute / comm / free（Overlap Analysis pid 547207104）----
    overlap = [(float(e["ts"]), e.get("dur", 0), e["name"]) for e in data if e["ph"] == "X" and e["pid"] == 547207104]
    overlap.sort()
    span_v, comp_v, commn_v, commt_v, free_v = [], [], [], [], []
    for i in range(len(fa_ts) - 1):
        bA, bB = fa_ts[i], fa_ts[i + 1]
        comp = free = commn = commt = 0.0
        for ts, dur, nm in overlap:
            if bA <= ts < bB:
                if nm == "Computing": comp += dur
                elif nm == "Free": free += dur
                elif nm == "Communication(Not Overlapped)": commn += dur
                elif nm == "Communication": commt += dur
        span_v.append(bB - bA); comp_v.append(comp); commn_v.append(commn)
        commt_v.append(commt); free_v.append(free)

    # ---- block 对账：DiT = 前置 + block覆盖 + 收尾 ----
    recon = {"covered_ms": 0.0, "pre_ms": 0.0, "post_ms": 0.0,
             "pre_computing_ms": 0.0, "pre_comm_not_overlap_ms": 0.0,
             "pre_comm_total_ms": 0.0, "pre_free_ms": 0.0,
             "post_computing_ms": 0.0, "post_comm_not_overlap_ms": 0.0,
             "post_comm_total_ms": 0.0, "post_free_ms": 0.0}
    if len(fa_ts) >= 2:
        recon["covered_ms"] = round((fa_ts[-1] - fa_ts[0]) / 1e3, 2)
        recon["pre_ms"] = round((fa_ts[0] - vae_en_end) / 1e3, 2)
        recon["post_ms"] = round((vae_de_start - fa_ts[-1]) / 1e3, 2)
        for ts, dur, nm in overlap:
            if vae_en_end <= ts < fa_ts[0]:
                if nm == "Computing": recon["pre_computing_ms"] += dur / 1e3
                elif nm == "Communication(Not Overlapped)": recon["pre_comm_not_overlap_ms"] += dur / 1e3
                elif nm == "Communication": recon["pre_comm_total_ms"] += dur / 1e3
                elif nm == "Free": recon["pre_free_ms"] += dur / 1e3
            elif fa_ts[-1] <= ts < vae_de_start:
                if nm == "Computing": recon["post_computing_ms"] += dur / 1e3
                elif nm == "Communication(Not Overlapped)": recon["post_comm_not_overlap_ms"] += dur / 1e3
                elif nm == "Communication": recon["post_comm_total_ms"] += dur / 1e3
                elif nm == "Free": recon["post_free_ms"] += dur / 1e3
        for k in ("covered_ms", "pre_ms", "post_ms", "pre_computing_ms",
                  "pre_comm_not_overlap_ms", "pre_comm_total_ms", "pre_free_ms",
                  "post_computing_ms", "post_comm_not_overlap_ms", "post_comm_total_ms", "post_free_ms"):
            recon[k] = round(recon[k], 2)
        # stage间空泡（VAE↔DiT 过渡窗口及其 Free/Comm/Computing 分解）
        segments["stage_gap1_ms"] = recon["pre_ms"]
        segments["stage_gap2_ms"] = recon["post_ms"]
        segments["stage_gap1_free_ms"] = recon["pre_free_ms"]
        segments["stage_gap1_comm_ms"] = recon["pre_comm_total_ms"]
        segments["stage_gap1_comm_notov_ms"] = recon["pre_comm_not_overlap_ms"]
        segments["stage_gap1_computing_ms"] = recon["pre_computing_ms"]
        segments["stage_gap2_free_ms"] = recon["post_free_ms"]
        segments["stage_gap2_comm_ms"] = recon["post_comm_total_ms"]
        segments["stage_gap2_comm_notov_ms"] = recon["post_comm_not_overlap_ms"]
        segments["stage_gap2_computing_ms"] = recon["post_computing_ms"]
        # DiT 块主体 = 覆盖区间
        segments["dit_block_ms"] = recon["covered_ms"]

    span_avg = statistics.mean(span_v) / 1e3 if span_v else 1.0
    num_blocks = max(len(fa_ts) - 1, 1)
    for t, vals in op_by_type.items():
        if len(vals) < 2:
            continue
        mean_us = statistics.mean(vals)
        rep_full = _top(collections.Counter(r[0] for r in op_reps[t]), None)
        rep_row = None
        for r in op_reps[t]:
            if r[0] == rep_full:
                rep_row = r
                break
        fl, byt = (0.0, 0.0)
        if rep_row:
            fl, byt = flops_bytes(rep_row[0], rep_row[1], rep_row[2], rep_row[3], rep_row[4])
        ai = (fl / byt) if byt > 0 and fl > 0 else 0.0
        cls = tail_cls(t)
        op_dit_stats[t] = {
            "count": len(vals), "mean_ms": round(mean_us / 1e3, 3),
            "std_ms": round(statistics.pstdev(vals) / 1e3, 3),
            "min_ms": round(min(vals) / 1e3, 3), "max_ms": round(max(vals) / 1e3, 3),
            "pct_block": round(mean_us / 1e3 / span_avg * 100, 1),
            "ai_flop_byte": round(ai, 1), "affinity": affinity_of(ai, cls), "cls": cls,
        }
        block_avg_perop[t] = round(len(vals) / num_blocks, 1)

    if span_v:
        dit_block = {
            "block_count": len(fa_ts),
            "interval_count": len(span_v),
            "span": {"mean_ms": round(statistics.mean(span_v) / 1e3, 3), "std_ms": round(statistics.pstdev(span_v) / 1e3, 3)},
            "computing": {"mean_ms": round(statistics.mean(comp_v) / 1e3, 3), "std_ms": round(statistics.pstdev(comp_v) / 1e3, 3)},
            "comm_not_overlap": {"mean_ms": round(statistics.mean(commn_v) / 1e3, 3), "std_ms": round(statistics.pstdev(commn_v) / 1e3, 3)},
            "comm_total": {"mean_ms": round(statistics.mean(commt_v) / 1e3, 3), "std_ms": round(statistics.pstdev(commt_v) / 1e3, 3)},
            "free": {"mean_ms": round(statistics.mean(free_v) / 1e3, 3), "std_ms": round(statistics.pstdev(free_v) / 1e3, 3)},
            "recon": recon,
            "order_block": order_block,
        }

# ================= 7.5 VAE 算子分析（SQLite 全名 + AI） =================
vae_ops = []
if segments and len(bigfa) >= 2:
    vae_regions = [(t0, vae_en_end), (vae_de_start, t_end)]
    vae_t = collections.defaultdict(list)
    vae_rep = collections.defaultdict(list)
    for st, en, stid, nm, ish, idt, osh, odt in _task_rows:
        ts = st / 1000.0
        if any(a <= ts < b for a, b in vae_regions):
            full = S_(nm)
            t = tail_of(full)
            if t in ("DAVID", "CCU"):
                continue
            vae_t[t].append((en - st) / 1e3)
            vae_rep[t].append((full, S_(ish), S_(idt), S_(osh), S_(odt)))
    vae_total = sum(sum(v) for v in vae_t.values()) or 1.0
    for t, vals in sorted(vae_t.items(), key=lambda kv: -sum(kv[1]))[:14]:
        rep_full = _top(collections.Counter(r[0] for r in vae_rep[t]), None)
        rep_row = None
        for r in vae_rep[t]:
            if r[0] == rep_full:
                rep_row = r
                break
        fl, byt = (0.0, 0.0)
        if rep_row:
            fl, byt = flops_bytes(rep_row[0], rep_row[1], rep_row[2], rep_row[3], rep_row[4])
        ai = (fl / byt) if byt > 0 and fl > 0 else 0.0
        cls = tail_cls(t)
        vae_ops.append({
            "op": t, "count": len(vals), "total_ms": round(sum(vals) / 1e3, 2),
            "mean_ms": round(statistics.mean(vals) / 1e3, 3),
            "std_ms": round(statistics.pstdev(vals) / 1e3, 3),
            "pct_vae": round(sum(vals) / vae_total * 100, 1),
            "ai_flop_byte": round(ai, 1), "affinity": affinity_of(ai, cls), "cls": cls,
        })

# ================= 8. per-shape + MFU/MBU =================
shape_stats = []
for target, cls in [("aclnnFlashAttentionScoreV4", "FA"), ("aclnnAddmm", "MM"), ("aclnnMatmul", "MM")]:
    arr = [r for r in rows if r["Name"].startswith(target)]
    if not arr:
        continue
    grp = collections.defaultdict(list)
    for r in arr:
        ish = parse_shape(r["Input Shapes"])
        key = " | ".join("x".join(map(str, s)) for s in (ish or [("?")]))
        grp[key].append(r)
    for key, items in grp.items():
        ish0 = parse_shape(items[0]["Input Shapes"])
        if cls == "FA" and ish0 and len(ish0[0]) >= 2 and ish0[0][-2] >= 16000:
            continue
        tot = sum(f(r["Duration(us)"]) for r in items)
        if tot < 0.03 * sum(sum(f(r["Duration(us)"]) for r in it) for it in grp.values()):
            continue
        r0 = items[0]
        ish = parse_shape(r0["Input Shapes"]); osh = parse_shape(r0["Output Shapes"])
        fl = shape_flops(r0["Name"], ish, osh)
        dt = r0["Input Data Types"].split(";") if r0["Input Data Types"] else []
        byt = 0.0
        for i, s in enumerate(ish or []):
            d = dt[i].strip() if i < len(dt) else "DT_BF16"
            byt += tensor_bytes(s, d)
        for s in (osh or []):
            byt += tensor_bytes(s, "DT_BF16")
        tot_t = sum(f(r["Duration(us)"]) for r in items)
        peak = args.peak_cube if cls in ("MM", "FA", "Conv") else args.peak_vec
        fl_total = fl * len(items) if fl else 0
        byt_total = byt * len(items)
        mfu = fl_total / (peak * 1e12 * tot_t / 1e6) * 100 if (fl_total and tot_t > 0) else 0
        mbu = byt_total / (args.hbm_bw * 1e9 * tot_t / 1e6) * 100 if tot_t > 0 else 0
        ai = fl / byt if (fl and byt > 0) else 0
        mac_avg = statistics.mean([f(r["aic_mac_ratio"]) for r in items])
        mte_avg = statistics.mean([max(f(r["aic_mte1_ratio"]), f(r["aic_mte2_ratio"]), f(r["aic_mte3_ratio"])) for r in items])
        vec_avg = statistics.mean([f(r["aiv_vec_ratio"]) for r in items])
        cube_avg = statistics.mean([f(r["cube_utilization(%)"]) for r in items])
        peak_unit = "Cube %.0f%%" % cube_avg if cube_avg >= max(mac_avg * 100, mte_avg * 100, vec_avg * 100) and cube_avg >= 40 else (
            "MAC %.0f%%" % (mac_avg * 100) if mac_avg >= mte_avg and mac_avg >= vec_avg else (
            "MTE %.0f%%" % (mte_avg * 100) if mte_avg >= vec_avg else "Vec %.0f%%" % (vec_avg * 100)))
        shape_stats.append({
            "cls": cls, "shape": key[:70], "count": len(items),
            "total_ms": round(tot_t / 1e3, 2), "avg_ms": round(tot_t / len(items) / 1e3, 3),
            "flops_tflop": round(fl_total / 1e12, 3) if fl_total else 0,
            "mfu": round(min(mfu, 99.9), 1), "mbu": round(mbu, 1),
            "ai_flop_byte": round(ai, 1), "affinity": affinity_of(ai, cls), "peak_unit": peak_unit,
        })
shape_stats.sort(key=lambda x: -x["total_ms"])

# ================= 8.5 VAE Conv shape =================
vae_shape_stats = []
arr = [r for r in rows if r["Name"].startswith("aclnnConvolution")]
grp = collections.defaultdict(list)
for r in arr:
    ish = parse_shape(r["Input Shapes"])
    grp[" | ".join("x".join(map(str, s)) for s in (ish or [("?")]))].append(r)
for key, items in grp.items():
    tot_t = sum(f(r["Duration(us)"]) for r in items)
    if tot_t < 0.03 * sum(sum(f(r["Duration(us)"]) for r in it) for it in grp.values()):
        continue
    r0 = items[0]
    ish = parse_shape(r0["Input Shapes"])
    fl = shape_flops(r0["Name"], ish, parse_shape(r0["Output Shapes"]))
    fl_total = fl * len(items) if fl else 0
    mfu = fl_total / (args.peak_cube * 1e12 * tot_t / 1e6) * 100 if (fl_total and tot_t > 0) else 0
    dt = r0["Input Data Types"].split(";") if r0["Input Data Types"] else []
    byt = 0.0
    for i, s in enumerate(ish or []):
        d = dt[i].strip() if i < len(dt) else "DT_BF16"
        byt += tensor_bytes(s, d)
    byt_total = byt * len(items)
    mbu = byt_total / (args.hbm_bw * 1e9 * tot_t / 1e6) * 100 if tot_t > 0 else 0
    mac_avg = statistics.mean([f(r["aic_mac_ratio"]) for r in items])
    mte_avg = statistics.mean([max(f(r["aic_mte1_ratio"]), f(r["aic_mte2_ratio"]), f(r["aic_mte3_ratio"])) for r in items])
    vae_shape_stats.append({
        "shape": key[:66], "count": len(items), "total_ms": round(tot_t / 1e3, 2),
        "mfu": round(min(mfu, 99.9), 1), "mbu": round(mbu, 1),
        "mac_avg": round(mac_avg, 2), "mte_avg": round(mte_avg, 2),
    })
vae_shape_stats.sort(key=lambda x: -x["total_ms"])

# ================= 9. 类别 MFU/MBU =================
CLASS_PEAK = {"MM": args.peak_cube, "FA": args.peak_cube, "Conv": args.peak_cube, "VEC": args.peak_vec}
cls_metric = []
for cls in ["MM", "FA", "Conv", "VEC"]:
    ks = [r for r in rows if classify_kernel(r) == cls]
    fl_sum = 0.0; byt_sum = 0.0; t_sum = 0.0
    for r in ks:
        ish = parse_shape(r["Input Shapes"]); osh = parse_shape(r["Output Shapes"])
        fl = shape_flops(r["Name"], ish, osh)
        if fl is None and cls == "VEC" and osh and len(osh[0]) >= 1:
            numel = 1
            for x in osh[0]:
                numel *= x
            fl = 2.0 * numel
        if fl:
            fl_sum += fl
        t_sum += f(r["Duration(us)"])
        dt = r["Input Data Types"].split(";") if r["Input Data Types"] else []
        for i, s in enumerate(ish or []):
            d = dt[i].strip() if i < len(dt) else "DT_BF16"
            byt_sum += tensor_bytes(s, d)
        for s in (osh or []):
            byt_sum += tensor_bytes(s, "DT_BF16")
    peak = CLASS_PEAK[cls]
    mfu = fl_sum / (peak * 1e12 * t_sum / 1e6) * 100 if t_sum > 0 else 0
    mbu = byt_sum / (args.hbm_bw * 1e9 * t_sum / 1e6) * 100 if t_sum > 0 else 0
    cls_metric.append({
        "cls": cls, "cn": CLASS_CN[cls], "cnt": len(ks), "time_ms": round(t_sum / 1e3, 2),
        "flops_tflop": round(fl_sum / 1e12, 3), "mfu": round(min(mfu, 99.9), 1), "mbu": round(mbu, 1),
        "ai_flop_byte": round(fl_sum / byt_sum, 1) if byt_sum > 0 else 0,
        "peak_tflops": peak,
    })

# ================= 9.5 DiT 单 block 类别占比（按 tail cls） =================
block_cls = []
span_avg = dit_block["span"]["mean_ms"] if dit_block else 1.0
if op_dit_stats:
    cls_block = collections.defaultdict(float)
    for op, st in op_dit_stats.items():
        cls_block[st.get("cls", "VEC")] += st["mean_ms"] * block_avg_perop.get(op, 0)
    for cls in ["MM", "FA", "VEC"]:
        t = cls_block.get(cls, 0)
        block_cls.append({"cls": cls, "cn": CLASS_CN[cls], "time_ms": round(t, 3),
                          "pct_block": round(t / span_avg * 100, 1)})
    block_cls.sort(key=lambda x: -x["time_ms"])

# ================= 10. 融合分析 =================
fusion = {"order_block": dit_block["order_block"] if dit_block and dit_block.get("order_block") else []}

def build_aligned_groups(order):
    order_seq = [g["op"] for g in order]
    # 严格全匹配判定：只有单个已实现算子能覆盖整组算子序列才算「已实现」，
    # 其余一律「未实现」。引用以 op-plugin(26.1.0) / ops-transformer(950) / MindIE-SD 官方清单为准；
    # MindIE-SD torch.compile 的 fusion_patterns 仅支持 rms_norm/rope/adalayernorm/fast_gelu/mul_add 5 类，
    # 不当作通用兜底。
    group_defs = [
        {"name": "mask链: Addcmul+Equal+SelectV2", "ops": ["Addcmul", "Equal", "SelectV2"],
         "impl": "无现成算子（两库均无；MindIE-SD compile 仅 rms_norm/rope/adalayernorm/fast_gelu/mul_add 5 类 pattern，不含 mask 链）",
         "state": "未实现"},
        {"name": "调制: AdaLayerNormV2+MatMulV3", "ops": ["AdaLayerNormV2", "MatMulV3"],
         "impl": "无（MindIE-SD layernorm_scale_shift 仅覆盖 AdaLayerNorm，不覆盖后续 MatMulV3；op-plugin npu_add_rms_norm=Add+RmsNorm，不对应）",
         "state": "未实现"},
        {"name": "注意力前置: MatMulV3+Gelu", "ops": ["MatMulV3", "Gelu"],
         "impl": "无（op-plugin npu_gelu_mul 为元素级 gelu(x)·y 非 MatMul 融合；npu_quant_matmul_gelu 为量化版，本场景不适用）",
         "state": "未实现"},
        {"name": "FFN(GELU): MatMulV3+Gelu+MatMulV3", "ops": ["MatMulV3", "Gelu", "MatMulV3"],
         "impl": "op-plugin npu_ffn（fc1+gelu+fc2，可整组覆盖）",
         "state": "已实现"},
        {"name": "FFN(SiLU): MatMulV3+Swish+MatMulV3", "ops": ["MatMulV3", "Swish", "MatMulV3"],
         "impl": "op-plugin npu_ffn（fc1+silu+fc2，可整组覆盖；前置 Addcmul 残差调制不在组内）",
         "state": "已实现"},
        {"name": "归一化+RoPE: RmsNorm+Cast+RotaryPositionEmbedding", "ops": ["RmsNorm", "Cast", "RotaryPositionEmbedding"],
         "impl": "无（执行序为 RmsNorm→(Cast,RoPE)×4→ConcatD，穿插 Cast 且 RoPE 重复 4 次；ops-transformer norm_rope_concat 单次无法覆盖）",
         "state": "未实现"},
        {"name": "注意力输入重排+FA: ConcatD+Transpose+FlashAttentionScore", "ops": ["ConcatD", "Transpose", "FlashAttentionScore"],
         "impl": "无（FA 可换 op-plugin npu_fusion_attention_v3，但 ConcatD+Transpose 输入重排不在其覆盖范围；ops-transformer allto_all_matmul 对应 AT+MM 非本组）",
         "state": "未实现"},
    ]
    groups = []
    span_avg = dit_block["span"]["mean_ms"] if dit_block else 1.0
    VEC_OPS = {"Gelu", "Swish", "RotaryPositionEmbedding", "AdaLayerNormV2", "RmsNorm",
               "Addcmul", "SelectV2", "Equal", "Cast", "Transpose", "ConcatD"}
    for gd in group_defs:
        ops = gd["ops"]
        seq_ops = [g["op"] for g in order]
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
            "save_ms": round(save, 2),
            "save_pct": round(save / span_avg * 100, 1),
            "counted_short": 1 if gd["state"] == "已实现" else 0,
        })
    return groups

fusion["groups"] = build_aligned_groups(fusion["order_block"])
# 中间张量估算：DiT 主序列 S×hidden bf16（S/hidden 从 order_block 的 FA/Addmm shape 推测）
_mid_S, _mid_H = 0, 0
for g in fusion["order_block"]:
    if g["cls"] == "FA" and g.get("shape"):
        try:
            dims = [int(x) for x in g["shape"].split(";")[0].split(",") if x.strip().isdigit()]
            if len(dims) == 4:
                _mid_S = max(_mid_S, dims[-3]); _mid_H = max(_mid_H, dims[-1] * dims[-2])
        except Exception:
            pass
if _mid_H == 0:
    _mid_S, _mid_H = 8192, 3072
MID = _mid_S * _mid_H * 2
fusion["est"] = {"mid_mb": round(MID / 1e6, 1),
                 "t_save_one_us": round(MID * 2 / (args.hbm_bw * 1e9) * 1e6, 1)}
# 双口径收益：短期=仅已实现组；长期=全部组（含未实现潜在收益）
fusion["total_save_short_ms"] = round(sum(g["save_ms"] for g in fusion["groups"] if g.get("counted_short")), 2)
fusion["total_save_long_ms"] = round(sum(g["save_ms"] for g in fusion["groups"]), 2)
fusion["total_save_ms"] = fusion["total_save_short_ms"]  # 兼容字段：短期口径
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

# ================= 11. Host 侧 CPU 栈 / 拷贝同步 =================
host_sync = {"with_stack": False, "copy_": {"count": 0, "host_ms": 0.0},
             "local_scalar": {"count": 0, "host_ms": 0.0}, "event_sync": {"count": 0, "host_ms": 0.0},
             "memcpy": {"count": 0, "host_ms": 0.0}, "item": {"count": 0, "host_ms": 0.0}}
try:
    info = json.load(open(info_path, encoding="utf-8")) if os.path.exists(info_path) else {}
    host_sync["with_stack"] = bool(info.get("config", {}).get("common_config", {}).get("with_stack", False))
except Exception:
    pass
for a in api_rows:
    if a["name"] == "aclrtMemcpy":
        host_sync["memcpy"] = {"count": a["count"], "host_ms": round(a["time_us"] / 1e3, 2)}
# 框架层（FRAMEWORK/*.op_range 抓串）统计 copy_/item 等
fr = os.path.join(ROOT, "FRAMEWORK", "torch.op_range")
if os.path.exists(fr):
    import re
    try:
        txt = open(fr, "rb").read()
        host_sync["copy_"] = {"count": len(re.findall(rb"aten::copy_", txt)), "host_ms": 0.0}
        host_sync["item"] = {"count": len(re.findall(rb"aten::item", txt)), "host_ms": 0.0}
        host_sync["local_scalar"] = {"count": len(re.findall(rb"aten::_local_scalar_dense", txt)), "host_ms": 0.0}
    except Exception:
        pass

result = {
    "meta": meta, "step": step, "op_stats": op_stats,
    "segments": segments, "dit_block": dit_block,
    "op_dit_stats": op_dit_stats, "block_avg_perop": block_avg_perop,
    "cls_metric": cls_metric, "block_cls": block_cls, "shape_stats": shape_stats,
    "fusion": fusion, "comm": comm, "api": api_rows,
    "mem": mem, "host_sync": host_sync, "vae_ops": vae_ops, "vae_shape_stats": vae_shape_stats,
}

out_path = args.output
with open(out_path, "w", encoding="utf-8") as fh:
    json.dump(result, fh, ensure_ascii=False, indent=1)
print("OK ->", out_path)
print("segments:", segments)
print("block span:", dit_block["span"] if dit_block else None)
print("block recon:", dit_block.get("recon") if dit_block else None)
print("fusion before/after/speedup:", fusion.get("block_before_ms"), fusion.get("block_after_ms"), fusion.get("block_speedup"))
print("fusion short(long): save", fusion.get("total_save_short_ms"), "/", fusion.get("total_save_long_ms"),
      "| after", fusion.get("block_after_short_ms"), "/", fusion.get("block_after_long_ms"),
      "| speedup", fusion.get("block_speedup_short"), "/", fusion.get("block_speedup_long"))
print("fusion groups:", [(g["name"], g["state"], g["save_ms"]) for g in fusion.get("groups", [])])
print("shape_stats top3:", [(s["cls"], s["mfu"], s["mbu"]) for s in shape_stats[:3]])
