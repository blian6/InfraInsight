# -*- coding: utf-8 -*-
"""Qwen-Image 双平台（Ascend 950PR vs NVIDIA H20）Block 内算子性能对比报告生成器
（diffusion-profiling-analysis skill 的对比版）。

用法:
  python generate_compare_report.py <ascend.json> <h20.json> \
      [-o Qwen-Image_BlockPerf_Comparison.html] [--name Qwen-Image]

输入: aggregate_profiling.py（Ascend）与 aggregate_h20_trace.py（H20）输出的聚合 JSON。
输出: 自包含单文件中文 HTML，聚焦单 block 内算子/类别/执行序对比。

口径说明:
- 两报告峰值/并行/序列长度不同，绝对值不可直接比，对比以"占 block 周期 %"与
  "单算子归一化耗时"为主。
- H20 报告 AI/亲和性为类别代表值或缺失（NVIDIA trace 无 per-kernel shape），
  Ascend 为 per-op 实测；对比中注明口径差异。
"""
import json, html, os, sys, argparse

ap = argparse.ArgumentParser(description="Qwen-Image 双平台 Block 算子对比报告")
ap.add_argument("ascend", help="Ascend 聚合 JSON（profiling_data.json）")
ap.add_argument("h20", help="H20 聚合 JSON（profiling_data_h20.json）")
ap.add_argument("-o", "--output", default="", help="输出 HTML 路径")
ap.add_argument("--name", default="Qwen-Image", help="模型名")
args = ap.parse_args()

A = json.load(open(args.ascend, encoding="utf-8"))
H = json.load(open(args.h20, encoding="utf-8"))
MODEL = args.name
OUT_PATH = args.output or ("%s_BlockPerf_Comparison.html" % MODEL)

def esc(s):
    return html.escape(str(s), quote=True)

A_DB, H_DB = A["dit_block"], H["dit_block"]
A_OD, H_OD = A.get("op_dit_stats", {}), H.get("op_dit_stats", {})
A_BA, H_BA = A.get("block_avg_perop", {}), H.get("block_avg_perop", {})
A_BC, H_BC = A.get("block_cls", []), H.get("block_cls", [])
A_CM, H_CM = A.get("cls_metric", []), H.get("cls_metric", [])
A_FUS, H_FUS = A.get("fusion", {}), H.get("fusion", {})
A_OB, H_OB = A_DB.get("order_block", []), H_DB.get("order_block", [])
A_SEG, H_SEG = A.get("segments", {}), H.get("segments", {})

CLS_COLOR = {"MM": "#3b82f6", "FA": "#8b5cf6", "Conv": "#10b981", "VEC": "#f59e0b", "Comm": "#ef4444", "Other": "#9ca3af"}
CLS_CN = {"MM": "矩阵乘MM", "FA": "注意力FA", "VEC": "向量VEC", "Conv": "卷积Conv", "Comm": "通信"}

# ================= 0. 概览 =================
overview_rows = [
    ("平台 / 设备", "Ascend 950PR 级（28 AI_CORE@1650MHz, 56 AIV）", "NVIDIA H20（sm90, 78 SM, 96GB HBM3）"),
    ("峰值算力", "FP16 425T / Cube 378T / Vec 47T", "BF16 dense 148T（Cube=Vec=148T）"),
    ("HBM 带宽", "1400 GB/s", "4000 GB/s"),
    ("芯片 AI 阈值", "Cube 270 / Vec 33.6 flop/byte", "Cube/Vec 37 flop/byte"),
    ("并行策略", "CFG x2 + Ulysses SP x2", "FSDP + Ulysses SP x4"),
    ("DiT 主序列", "S=8414（FA 1x8414x12x128）, hidden=3072", "S=4096/rank（SP x4 → 全局 latent 128x128=16384）, hidden=3072"),
    ("profiled step", "1 step", "1 step"),
    ("单 Block 周期", f"{A_DB['span']['mean_ms']} ± {A_DB['span']['std_ms']} ms", f"{H_DB['span']['mean_ms']} ± {H_DB['span']['std_ms']} ms"),
    ("Block 数（FA 边界）", f"{A_DB.get('block_count')} 个", f"{H_DB.get('block_count')} 个"),
    ("Block 内 Computing", f"{A_DB['computing']['mean_ms']} ± {A_DB['computing']['std_ms']} ms", f"{H_DB['computing']['mean_ms']} ± {H_DB['computing']['std_ms']} ms"),
    ("Block 内 Comm(未重叠)", f"{A_DB['comm_not_overlap']['mean_ms']} ± {A_DB['comm_not_overlap']['std_ms']} ms", f"{H_DB['comm_not_overlap']['mean_ms']} ± {H_DB['comm_not_overlap']['std_ms']} ms"),
    ("Block 内 Comm(总)", f"{A_DB['comm_total']['mean_ms']} ± {A_DB['comm_total']['std_ms']} ms", f"{H_DB['comm_total']['mean_ms']} ± {H_DB['comm_total']['std_ms']} ms"),
    ("Step 总时长", f"{A_SEG.get('total_ms')} ms", f"{H_SEG.get('total_ms')} ms"),
    ("DiT 区间", f"{A_SEG.get('dit_ms')} ms（block 主体 {A_SEG.get('dit_block_ms')}）", f"{H_SEG.get('dit_ms')} ms（block 主体 {H_SEG.get('dit_block_ms')}）"),
    ("stage间空泡 Free", f"VAE→DiT {A_DB['recon']['pre_free_ms']} ms", f"VAE→DiT {H_DB['recon']['pre_free_ms']} ms"),
]
overview_table = "".join(f"<tr><th>{esc(k)}</th><td>{esc(v1)}</td><td>{esc(v2)}</td></tr>"
                         for k, v1, v2 in overview_rows)

def blk_pct(db, key, base=None):
    b = db[key]["mean_ms"]
    base = base or db["span"]["mean_ms"]
    return round(100 * b / base, 1)

overview_phase = f"""
<div class="kpi-grid">
  <div class="kpi"><div class="kpi-v">{A_DB['span']['mean_ms']}<span>ms</span></div><div class="kpi-l">Ascend 单 block</div></div>
  <div class="kpi"><div class="kpi-v">{H_DB['span']['mean_ms']}<span>ms</span></div><div class="kpi-l">H20 单 block</div></div>
  <div class="kpi"><div class="kpi-v">×{round(H_DB['span']['mean_ms']/A_DB['span']['mean_ms'],2)}</div><div class="kpi-l">H20/Ascend 周期比</div></div>
  <div class="kpi"><div class="kpi-v">{blk_pct(A_DB,'computing')}% / {blk_pct(H_DB,'computing')}%</div><div class="kpi-l">Block 内 Computing 占比(A/H)</div></div>
  <div class="kpi"><div class="kpi-v">{blk_pct(A_DB,'comm_not_overlap')}% / {blk_pct(H_DB,'comm_not_overlap')}%</div><div class="kpi-l">Comm 未重叠占比(A/H)</div></div>
</div>
"""

# ================= 1. 类别占比 =================
def cls_map(l):
    return {m["cls"]: m for m in l}
A_BCM, H_BCM = cls_map(A_BC), cls_map(H_BC)
cls_rows = ""
for cls in ["MM", "FA", "VEC", "Conv", "Comm"]:
    a, h = A_BCM.get(cls), H_BCM.get(cls)
    a_t = a["time_ms"] if a else 0
    h_t = h["time_ms"] if h else 0
    a_p = a["pct_block"] if a else 0
    h_p = h["pct_block"] if h else 0
    bar_a = min(a_p, 100); bar_h = min(h_p, 100)
    cls_rows += f"""<tr><td><span class="badge" style="background:{CLS_COLOR.get(cls,'#9ca3af')}">{cls}</span>{esc(CLS_CN.get(cls,cls))}</td>
    <td>{a_t} ms</td><td>{a_p}%</td><td><div class="bar"><div style="width:{bar_a}%;background:#3b82f6">{a_p}%</div></div></td>
    <td>{h_t} ms</td><td>{h_p}%</td><td><div class="bar"><div style="width:{bar_h}%;background:#8b5cf6">{h_p}%</div></div></td></tr>"""

# ================= 2. Top 算子对比（语义对齐） =================
# 语义算子映射：Ascend 细粒度名 ↔ H20 归一化名
SEMANTIC = [
    ("FlashAttention / FA", "FlashAttentionScore", "FlashAttention",
     "FA", "主注意力。Ascend 为独立 FA kernel；H20 由 flash-attn 库直调（另含 56 个小 FA 归入 DiT 前置）"),
    ("MatMul / 线性层", "MatMulV3", "MatMul", "MM",
     "线性投影。Ascend 含 Addmm(线性层)+BatchMatMul；H20 归一化为 nvjet/cublas MatMul"),
    ("GELU", "Gelu", "Gelu", "VEC", "FFN 激活"),
    ("Cast / bf16 拷贝", "Cast", "Cast", "VEC",
     "H20 每 block 23.1 次（含 RoPE/归一化中间拷贝），Ascend 8 次"),
    ("归一化 (RMSNorm)", "RmsNorm", "Elementwise+Reduce+Rsqrt", "VEC",
     "Ascend 独立 RmsNorm；H20 由 torch 分解为 Elementwise/Reduce/Rsqrt 序列"),
    ("调制 / AdaNorm", "AdaLayerNormV2", "Elementwise", "VEC",
     "Ascend 细粒度 AdaLayerNormV2；H20 归入元素级"),
    ("RoPE", "RotaryPositionEmbedding", "—（未见独立）", "VEC",
     "Ascend 每 block 4 次独立 RoPE；H20 flash-attn 内联/未单列"),
    ("mask 链", "Addcmul+Equal+SelectV2", "Elementwise", "VEC",
     "Ascend 细粒度 mask 链（Addcmul/Equal/SelectV2）；H20 归入元素级"),
    ("重排 / 拼接", "ConcatD+Transpose", "—（不可见/融合）", "VEC",
     "Ascend 注意力输入重排；H20 未单列"),
]
op_cmp_rows = ""
for name, a_op, h_op, cls, note in SEMANTIC:
    av, hv = A_OD.get(a_op.split("+")[0]), None
    # Ascend 侧取主算子；H20 侧取第一个匹配名
    for cand in h_op.replace("—", "").split("+"):
        cand = cand.strip()
        if cand and cand in H_OD:
            hv = H_OD[cand]
            break
    a_ba = A_BA.get(a_op.split("+")[0], 0) if av else 0
    h_ba = H_BA.get(h_op.split("+")[0].strip(), 0) if hv else 0
    a_cell = (f"{av['mean_ms']}ms（{a_ba}次/block, {av['pct_block']}%）" if av
              else "—（未出现）")
    h_cell = (f"{hv['mean_ms']}ms（{h_ba}次/block, {hv['pct_block']}%）" if hv
              else "—（未出现）")
    op_cmp_rows += f"""<tr><td>{esc(name)}<span class="mono"> A:{esc(a_op)} / H:{esc(h_op)}</span></td>
    <td>{esc(a_cell)}</td><td>{esc(h_cell)}</td><td>{esc(note)}</td></tr>"""

# 各自 Top 算子表（不跨平台对齐，看原始粒度）
def top_op_table(od, ba, label):
    rows = ""
    for k in sorted(od, key=lambda k: -od[k]["mean_ms"])[:10]:
        v = od[k]
        rows += f"""<tr><td>{esc(k)}</td><td>{v['count']}</td><td>{v['mean_ms']}±{v['std_ms']}</td>
        <td>{ba.get(k,'-')} 次/block</td><td>{v['pct_block']}%</td>
        <td>{v['ai_flop_byte']}</td><td>{esc(v.get('affinity','-'))}</td><td>{esc(v.get('cls','-'))}</td></tr>"""
    return f"""<h4>{esc(label)}</h4><div class="scroll"><table class="tbl">
    <thead><tr><th>算子</th><th>总次数</th><th>均值±std(ms)</th><th>单 block 次数</th><th>占 block %</th><th>AI(flop/byte)</th><th>亲和性</th><th>类别</th></tr></thead>
    <tbody>{rows}</tbody></table></div>"""

# ================= 3. 执行序对比 =================
def order_svg(ob, title, color_cls):
    total = sum(g["dur_us"] for g in ob) or 1
    total_ms = total / 1e3
    rects = []
    x = 0.0
    for g in ob:
        w = 100 * g["dur_us"] / total
        c = CLS_COLOR.get(g.get("cls", "Other"), "#9ca3af")
        op = g["op"]
        show = op in ("FlashAttention", "FlashAttentionScore", "MatMul", "MatMulV3",
                      "FlashAttentionMemEff", "AlltoAll", "AllGather", "Gelu", "ConcatD",
                      "Transpose", "AdaLayerNormV2", "RotaryPositionEmbedding", "RmsNorm")
        rects.append((x, w, c, op if show else ""))
        x += w
    svg_w = 980; svg_h = 56
    parts = []
    for (rx, rw, c, lbl) in rects:
        parts.append(
            f'<rect x="{rx/100*svg_w:.1f}" y="10" width="{max(rw/100*svg_w-1,1):.1f}" height="28" fill="{c}" opacity="0.85">'
            f'<title>{esc(lbl)} {rw:.2f}%</title></rect>')
        if lbl:
            parts.append(f'<text x="{rx/100*svg_w+3:.1f}" y="27" font-size="9" fill="#fff">{esc(lbl)}</text>')
    return (f'<div class="order-svg"><div class="osvg-t">{esc(title)}（总计 {round(total_ms,2)} ms / {len(ob)} 项，按耗时比例）</div>'
            f'<svg width="{svg_w}" height="{svg_h}" viewBox="0 0 {svg_w} {svg_h}">{"".join(parts)}</svg></div>')

# FA 位置统计
def fa_pos(ob):
    pos = 0.0; total = sum(g["dur_us"] for g in ob) or 1
    found = False
    for g in ob:
        if g["op"] in ("FlashAttention", "FlashAttentionScore"):
            found = True
            break
        pos += g["dur_us"]
    return (round(pos / total * 100, 1), found)
A_FA_POS, A_FA_FOUND = fa_pos(A_OB)
H_FA_POS, H_FA_FOUND = fa_pos(H_OB)

order_html = order_svg(A_OB, "Ascend 单 block 执行序", CLS_COLOR) + order_svg(H_OB, "H20 单 block 执行序", CLS_COLOR)
fa_pos_row = f"""
<p class="note"><b>FA 在 block 内的位置</b>：Ascend 主 FA 位于 block 约 <b>{A_FA_POS}%</b> 处（尾部，
前置 ConcatD+Transpose 输入重排 + RoPE/AdaNorm/调制链）；H20 主 FA 位于 block 约 <b>{H_FA_POS}%</b> 处（<b>开头</b>，
后接 AlltoAll 序列通信 + FFN）。该差异反映两平台对同一 DiT block 的算子调度顺序不同（H20 将
FA 置于 block 起始并让通信/FFN 计算紧随其后，利于通信与计算重叠）。</p>
"""

# ================= 4. 融合组对比 =================
def fus_table(fus, label):
    rows = ""
    for i, g in enumerate(fus.get("groups", []), 1):
        tag = '<span class="good">短期</span>' if g.get("counted_short") else '<span class="warn">长期</span>'
        rows += f"""<tr><td>{i}</td><td>{esc(g['name'])}</td><td class="mono">{esc(g['ops'])}</td>
        <td>{g['cur_ms']} ms</td><td>{g['save_ms']} ms（{g['save_pct']}%）</td><td>{esc(g['state'])}</td><td>{tag}</td></tr>"""
    return f"""<h4>{esc(label)}</h4><div class="scroll"><table class="tbl">
    <thead><tr><th>#</th><th>融合组</th><th>覆盖序列</th><th>组内耗时</th><th>预估节省</th><th>判定</th><th>口径</th></tr></thead>
    <tbody>{rows}</tbody></table></div>
    <p>短期节省 <b>{fus.get('total_save_short_ms')} ms/block</b>（{fus.get('count_short')} 组已实现）·
    长期节省 <b>{fus.get('total_save_long_ms')} ms/block</b>（{fus.get('count_long')} 组含潜在）·
    融合前 block {fus.get('block_before_ms')} ms → 短期后 {fus.get('block_after_short_ms')} ms（×{fus.get('block_speedup_short')}）→ 长期后 {fus.get('block_after_long_ms')} ms（×{fus.get('block_speedup_long')}）</p>"""

# ================= 5. MFU/MBU =================
def cm_map(l):
    return {m["cls"]: m for m in l}
A_CMM, H_CMM = cm_map(A_CM), cm_map(H_CM)
mfu_rows = ""
for cls in ["MM", "FA", "Conv", "VEC"]:
    a, h = A_CMM.get(cls), H_CMM.get(cls)
    if not a and not h:
        continue
    a_cell = f"{a['mfu']}% / {a['mbu']}%" if a else "—"
    h_cell = f"{h['mfu']}% / {h['mbu']}%" if h else "—"
    mfu_rows += f"""<tr><td><span class="badge" style="background:{CLS_COLOR.get(cls,'#9ca3af')}">{cls}</span>{esc(CLS_CN.get(cls,cls))}</td>
    <td>{esc(a_cell)}</td><td>{esc(h_cell)}</td>
    <td>{esc(a['ai_flop_byte'])}</td><td>{esc(h['ai_flop_byte'])}</td></tr>"""

# ================= HTML 组装 =================
html_doc = f"""<!DOCTYPE html>
<html lang="zh">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>{esc(MODEL)}-双平台 Block 算子性能对比</title>
<style>
:root {{ --blue:#3b82f6; --purple:#8b5cf6; --green:#10b981; --amber:#f59e0b; --red:#ef4444; --gray:#9ca3af; }}
* {{ box-sizing:border-box; margin:0; padding:0; }}
body {{ font-family:"Microsoft YaHei","PingFang SC","Segoe UI",sans-serif; background:#0f172a; color:#e2e8f0; line-height:1.6; }}
.wrap {{ max-width:1300px; margin:0 auto; padding:24px; }}
h1 {{ font-size:26px; margin-bottom:4px; color:#fff; }}
h2 {{ font-size:20px; margin:32px 0 14px; padding-left:12px; border-left:4px solid var(--blue); color:#fff; }}
h3 {{ font-size:16px; margin:20px 0 10px; color:#93c5fd; }}
h4 {{ font-size:14px; margin:14px 0 8px; color:#cbd5e1; }}
.sub {{ color:#94a3b8; font-size:13px; margin-bottom:18px; }}
.card {{ background:#1e293b; border:1px solid #334155; border-radius:10px; padding:18px; margin-bottom:20px; }}
.kpi-grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(160px,1fr)); gap:12px; margin-bottom:18px; }}
.kpi {{ background:#1e293b; border:1px solid #334155; border-radius:10px; padding:14px; text-align:center; }}
.kpi-v {{ font-size:20px; font-weight:700; color:#60a5fa; }}
.kpi-v span {{ font-size:12px; color:#94a3b8; font-weight:400; }}
.kpi-l {{ font-size:12px; color:#94a3b8; margin-top:4px; }}
table.tbl {{ width:100%; border-collapse:collapse; font-size:13px; margin:10px 0; }}
.tbl th,.tbl td {{ border:1px solid #334155; padding:6px 9px; text-align:left; }}
.tbl th {{ background:#243450; color:#93c5fd; font-weight:600; white-space:nowrap; }}
.tbl tr:nth-child(even) td {{ background:#1e293b; }}
.badge {{ display:inline-block; padding:1px 7px; border-radius:4px; color:#fff; font-size:11px; margin-right:6px; }}
.bar {{ background:#0f172a; border-radius:4px; overflow:hidden; height:16px; min-width:60px; }}
.bar div {{ height:100%; color:#fff; font-size:11px; line-height:16px; padding-left:4px; }}
.note {{ background:#0c1a30; border:1px solid #1e3a5f; border-radius:8px; padding:14px; margin:12px 0; font-size:13px; }}
.mono {{ font-family:Consolas,Menlo,monospace; font-size:12px; }}
.warn {{ color:#fbbf24; font-weight:600; }}
.good {{ color:#34d399; font-weight:600; }}
a {{ color:#60a5fa; }}
.toc {{ columns:2; background:#1e293b; border:1px solid #334155; border-radius:10px; padding:14px 20px; margin-bottom:20px; }}
.toc a {{ color:#93c5fd; text-decoration:none; }}
.toc li {{ margin:4px 0; list-style:none; }}
.footer {{ color:#64748b; font-size:12px; margin-top:30px; text-align:center; }}
.scroll {{ overflow-x:auto; }}
.order-svg {{ margin:10px 0; }}
.osvg-t {{ font-size:13px; color:#cbd5e1; margin-bottom:4px; }}
</style>
</head>
<body>
<div class="wrap">
<h1>{esc(MODEL)}-双平台 Block 内算子性能对比</h1>
<div class="sub">Ascend 950PR（CFG×2 + Ulysses SP×2） vs NVIDIA H20（FSDP + Ulysses SP×4） · 基于单 block 统计（均值±方差） · 自包含单文件</div>

<div class="toc">
<ol>
<li><a href="#s0">0. 概览与配置对比</a></li>
<li><a href="#s1">1. Block 内类别耗时占比对比</a></li>
<li><a href="#s2">2. Top 算子耗时对比（语义对齐）</a></li>
<li><a href="#s3">3. 单 block 执行序结构对比</a></li>
<li><a href="#s4">4. 融合算子组对比</a></li>
<li><a href="#s5">5. MFU / MBU / 计算强度对比</a></li>
<li><a href="#s6">6. 结论与说明</a></li>
</ol>
</div>

<h2 id="s0">0. 概览与配置对比</h2>
<div class="card">
{overview_phase}
<table class="tbl"><thead><tr><th>维度</th><th>Ascend Qwen-Image</th><th>H20 Qwen-Image-Edit</th></tr></thead>
<tbody>{overview_table}</tbody></table>
<p class="note"><b>可比性说明</b>：两平台峰值算力（378T vs 148T）、HBM 带宽（1.4T vs 4T）、并行策略
（CFG×2+SP×2 vs FSDP+SP×4）与主序列长度（S=8414 vs 4096/rank）均不同，<b>算子绝对耗时不可直接比</b>；
对比以"占 block 周期 %"、单 block 内次数/频次与归一化结构为主。单 block 周期 H20/Ascend ≈
<b>{round(H_DB['span']['mean_ms']/A_DB['span']['mean_ms'],2)}×</b>，其中 H20 block 内还含
FSDP AllGather×2 + Ulysses AlltoAll×4 的通信。</p>
</div>

<h2 id="s1">1. Block 内类别耗时占比对比</h2>
<div class="card">
<p>类别单 block 耗时 = Σ(该类别算子均值 × 次数)，占比以各平台自身 block 周期为基准。</p>
<div class="scroll"><table class="tbl"><thead><tr><th>类别</th>
<th colspan="3">Ascend（block {A_DB['span']['mean_ms']} ms）</th><th colspan="3">H20（block {H_DB['span']['mean_ms']} ms）</th></tr>
<tr><th></th><th>耗时(ms)</th><th>占比</th><th>可视化</th><th>耗时(ms)</th><th>占比</th><th>可视化</th></tr></thead>
<tbody>{cls_rows}</tbody></table></div>
<p class="note"><b>结构共性</b>：两平台 DiT block 均以 <b>MM（线性投影）占比最高</b>（Ascend 37.3% / H20 47.9%），
FA 次之（15.6% / 31.3%），VEC（归一化/激活/重排）带宽受限。H20 侧 MM 与 FA 占比更高，因 FSDP 每 block
AllGather 权重后连续执行多个 4096×3072 大 GEMM（MatMul 占 block 12-20% 的 3 个大 kernel）；Ascend 侧
细粒度算子（AdaNorm/RoPE/RmsNorm/mask 链）合计占比不低，是融合优化目标。</p>
</div>

<h2 id="s2">2. Top 算子耗时对比（语义对齐）</h2>
<div class="card">
<h3>2.1 语义对齐对比表</h3>
<div class="scroll"><table class="tbl"><thead><tr><th>语义算子</th><th>Ascend（均值 / 次数/block / 占block%）</th><th>H20（均值 / 次数/block / 占block%）</th><th>说明</th></tr></thead>
<tbody>{op_cmp_rows}</tbody></table></div>
<h3>2.2 各平台 Top 算子（原始粒度，未跨平台对齐）</h3>
{top_op_table(A_OD, A_BA, "Ascend Top 10 算子（细粒度 kernel 名）")}
{top_op_table(H_OD, H_BA, "H20 Top 10 算子（归一化 kernel 名）")}
<p class="note"><b>数据质量差异</b>：Ascend 报告 per-op AI/亲和性来自 SQLite COMPUTE_TASK_INFO
shape（MatMul AI≈1117-1536、FA≈4079 flop/byte，均算力亲和；VEC AI≈0.2-0.5，带宽亲和）。
H20 报告因 NVIDIA trace 无 per-kernel shape，op_dit_stats 的 AI 为 0、执行序 AI 为类别代表值，
<b>非严格可比</b>。两平台结论方向一致：FA/大 MatMul 算力受限、VEC 带宽受限。</p>
</div>

<h2 id="s3">3. 单 block 执行序结构对比</h2>
<div class="card">
{order_html}
{fa_pos_row}
<p class="note"><b>执行序差异要点</b>：
(1) <b>FA 位置</b>：Ascend 在 block 尾部（前置 ConcatD+Transpose 重排、RoPE、AdaNorm、mask 链，FA 前有
约 5-8ms 的细粒度 VEC 链）；H20 在 block 开头（FA 后紧接 AlltoAll 序列通信与 FFN 大 GEMM），
更利于计算与通信重叠。
(2) <b>算子粒度</b>：Ascend 将归一化/调制/重排/掩码拆成 AdaLayerNormV2/RmsNorm/RoPE/Addcmul/Equal/SelectV2/
ConcatD/Transpose 等独立 kernel；H20 由 torch 自动分解为 Elementwise/Cast/Reduce/Rsqrt（H20 block 内
Elementwise 61.4 次/block、Cast 23.1 次/block，显著多于 Ascend 的 8 次 Cast）。
(3) <b>通信穿插</b>：H20 block 内 AlltoAll 4 次穿插于 FA 与 FFN 之间（Ulysses SP），AllGather 在独立 stream
（tid51/63）与计算重叠；Ascend 的 AT/AG 归入 comm 统计但未在 order_block 中逐项列示。</p>
</div>

<h2 id="s4">4. 融合算子组对比</h2>
<div class="card">
{fus_table(A_FUS, "Ascend 融合组（7 组：FFN(GELU)/FFN(SiLU) 已实现 + mask链/调制/注意力前置/归一化RoPE/注意力重排 5 组未实现）")}
{fus_table(H_FUS, "H20 融合组（3 组：torch.compile/CUDA Graph 口径，均标已实现）")}
<p class="note"><b>口径差异</b>：Ascend 判定基于 op-plugin(26.1.0)/ops-transformer(950)/MindIE-SD 官方融合算子
（严格全匹配）；H20 判定基于 torch.compile(inductor)/CUDA Graph/flash-attn 生态（同类序列可整组融合）。
<b>短期收益</b>：Ascend 0.16 ms/block（FFN 融合）vs H20 0.33 ms/block（torch.compile）；<b>长期</b>：
Ascend 0.72 ms/block（含 5 组未实现潜在收益）vs H20 0.33 ms/block。H20 融合组少是因 NVIDIA 侧
元素级算子已由 torch 编译为通用 Elementwise kernel（天然合并），缺少 Ascend 那种"整组大算子"的
显式融合项，但其 VEC 占比 13.9% 低于 Ascend 15.5%，启动开销仍是 CUDA Graph 的主收益点。</p>
</div>

<h2 id="s5">5. MFU / MBU / 计算强度对比</h2>
<div class="card">
<div class="scroll"><table class="tbl"><thead><tr><th>类别</th><th>Ascend MFU/MBU</th><th>H20 MFU/MBU</th><th>Ascend AI(flop/byte)</th><th>H20 AI(flop/byte)</th></tr></thead>
<tbody>{mfu_rows}</tbody></table></div>
<p class="note"><b>差异解读</b>：
(1) <b>FA MFU 巨大差异（77.7% vs 9.0%）</b>：H20 FA MFU 低的主因是 <b>Ulysses SP×4 每 rank 只计算 1/4 heads</b>
（per-rank FLOPs 仅为全局的 1/4），且 FA 前后有 AlltoAll 通信等待；Ascend 为 SP×2（1/2 heads）+ CFG×2。
非 H20 FA 内核本身慢，而是并行分片后单 rank 有效算力利用率低 + 通信未重叠。
(2) <b>MM MFU 相近（76.1% vs 80.0%）</b>：两平台大 MatMul 均算力受限，MFU 高。
(3) <b>VEC 均带宽受限</b>：Ascend MBU 70.9%、H20 MBU 100%（饱和），MFU 均 ~1%，是融合/布局优化目标。
(4) <b>AI 阈值不同</b>（270/33.6 vs 37），绝对 AI 值不可比，仅看"算力亲和/带宽亲和"方向。</p>
</div>

<h2 id="s6">6. 结论与说明</h2>
<div class="card">
<h3>核心结论</h3>
<ol>
<li><b>结构共性</b>：两平台 DiT block 均为 MM 主导（37-48%）+ FA（16-31%）+ VEC（14-16%）；
FA 与大 MatMul 算力受限，VEC 带宽受限。</li>
<li><b>FA 位置与调度差异</b>：H20 将 FA 置于 block 开头并穿插 AlltoAll/FFN，利于通信与计算重叠；
Ascend FA 在尾部、前置细粒度 VEC 链较长（融合/重排空间更大）。</li>
<li><b>算子粒度差异</b>：Ascend kernel 细粒度（AdaNorm/RoPE/RmsNorm/mask 链独立），H20 由 torch
归一化为 Elementwise/Cast（Cast 23.1 vs 8 次/block）。H20 可用 CUDA Graph 消除启动开销
（cudaLaunchKernel 17547 次）。</li>
<li><b>融合收益</b>：短期 Ascend 0.16 / H20 0.33 ms/block；长期 Ascend 0.72（含未实现）/ H20 0.33 ms/block。</li>
<li><b>FA MFU 差</b>：H20 9% 为 SP×4 分片 + 通信等待所致，非内核瓶颈；增大通信粒度/融合
alltoall_matmul 可回收。</li>
</ol>
<h3>数据口径与局限</h3>
<ol>
<li>两报告峰值/HBM/并行/序列不同，绝对值不可直接比；本报告以占 block % 与归一化结构为主。</li>
<li>H20 报告 AI/亲和性为类别代表值或缺失（NVIDIA trace 无 per-kernel shape），与 Ascend 非严格可比。</li>
<li>H20 为 rank0 单 rank 数据，通信波动结论建议多 rank 交叉验证。</li>
<li>收益为理论估算，需实测验证。</li>
</ol>
</div>

<div class="footer">
{esc(MODEL)}-双平台 Block 算子性能对比 · 数据来源: Ascend msprof/ASCEND_PROFILER_OUTPUT（profiling_data.json）
vs torch-profiler/nsys chrome-trace（profiling_data_h20.json） · 峰值: 950PR FP16 425T/Cube 378T/Vec 47T/HBM 1.4T
vs H20 BF16 148T/HBM 4T · 收益为理论估算
</div>
</div>
</body>
</html>
"""

with open(OUT_PATH, "w", encoding="utf-8") as fh:
    fh.write(html_doc)
print("HTML ->", OUT_PATH, os.path.getsize(OUT_PATH), "bytes")
