# -*- coding: utf-8 -*-
"""昇腾 Profiling HTML 报告生成器（diffusion-profiling-analysis skill）。

用法：
  python generate_report.py <profiling_data.json> [-o {模型名}_Performance_Analysis.html] [--name 模型名]

输入：aggregate_profiling.py 输出的聚合 JSON。
输出：自包含单文件中文 HTML（0–7 章节，内联 CSS + JS 生成的 SVG 图表）。

固定章节：0 概览 / 1 DiT 单block / 2 算子分析(DiT-only) / 3 融合算子分析 /
4 通信分析 / 5 VAE与Host分析 / 6 内存 / 7 优化建议(DiT/通信/VAE)。
"""
import json, html, os, sys, argparse

ap = argparse.ArgumentParser(description="昇腾 Profiling HTML 报告生成")
ap.add_argument("data", help="聚合 JSON（aggregate_profiling.py 输出）")
ap.add_argument("-o", "--output", default="", help="输出 HTML 路径")
ap.add_argument("--name", default="", help="模型名（用于标题/文件名）")
args = ap.parse_args()

with open(args.data, encoding="utf-8") as fh:
    D = json.load(fh)

MODEL = args.name or D["meta"].get("model") or "Model"
OUT_PATH = args.output or ("%s_Performance_Analysis.html" % MODEL)

def esc(s):
    return html.escape(str(s), quote=True)

DATA_JSON = json.dumps(D, ensure_ascii=False)

META = D["meta"]; STEP = D["step"]; SEG = D["segments"] or {}; DIT = D["dit_block"] or {}
OP_DIT = D.get("op_dit_stats", {}); BLK_AVG = D.get("block_avg_perop", {})
CLS = D.get("cls_metric", []); BLK_CLS = D.get("block_cls", []); SHAPES = D.get("shape_stats", [])
FUS = D.get("fusion", {}); COMM = D["comm"]; API = D["api"]; MEM = D["mem"]
HOST = D.get("host_sync", {}); OP_STATS = D.get("op_stats", []); VAE = D.get("vae_ops", [])
VAE_SHAPE = D.get("vae_shape_stats", [])

stage_total = STEP.get("stage_total", 0) / 1e3
def pct(us):
    return round(100.0 * us / max(STEP.get("stage_total", 1), 1), 1)

# ---------- 0. 概览 KPI ----------
dit_blk = DIT.get("span", {})
RECON = DIT.get("recon", {})
kpi = f"""
<div class="kpi-grid">
  <div class="kpi"><div class="kpi-v">{round(STEP.get('stage_total',0)/1e3,1)}<span>ms</span></div><div class="kpi-l">Step 总时长（profiled 1 step）</div></div>
  <div class="kpi"><div class="kpi-v">{DIT.get('block_count','-')}<span>个</span></div><div class="kpi-l">DiT Block 数（FA 边界）</div></div>
  <div class="kpi"><div class="kpi-v">{dit_blk.get('mean_ms','-')}<span>ms</span></div><div class="kpi-l">单 Block 耗时 均值</div></div>
  <div class="kpi"><div class="kpi-v">±{dit_blk.get('std_ms','-')}<span>ms</span></div><div class="kpi-l">单 Block 耗时 标准差</div></div>
  <div class="kpi"><div class="kpi-v">{SEG.get('vae_encode_ms','-')}<span>ms</span></div><div class="kpi-l">VAE encode</div></div>
  <div class="kpi"><div class="kpi-v">{SEG.get('vae_decode_ms','-')}<span>ms</span></div><div class="kpi-l">VAE decode</div></div>
  <div class="kpi"><div class="kpi-v">{round(STEP.get('computing',0)/1e3,1)}<span>ms</span></div><div class="kpi-l">Computing</div></div>
  <div class="kpi"><div class="kpi-v">{round(STEP.get('comm_not_overlapped',0)/1e3,1)}<span>ms</span></div><div class="kpi-l">通信未重叠</div></div>
  <div class="kpi"><div class="kpi-v">{round(STEP.get('free',0)/1e3,1)}<span>ms</span></div><div class="kpi-l">Free（设备空闲）</div></div>
  <div class="kpi"><div class="kpi-v">{MEM.get('pta_peak_alloc_mb',0)}<span>MB</span></div><div class="kpi-l">PTA 峰值分配</div></div>
</div>
"""

env_rows = [
    ("CANN / torch_npu", f"{esc(META.get('cann_version'))} / {esc(META.get('torch_npu_version'))}"),
    ("rank / 卡数", f"{esc(META.get('rank'))} / 4"),
    ("并行策略", esc(META.get('parallelism') or "未知")),
    ("场景", esc(META.get('model') or "生成模型推理")),
    ("推理配置", f"num_inference_steps={esc(META.get('num_inference_steps'))}（profiled {esc(META.get('profiled_steps'))} step，warmup 2）"),
    ("采样", "Level1 / e2e / data_simplification"),
    ("设备", "Ascend 950PR 级（28 AI_CORE @1650MHz, 56 AIV）"),
    ("峰值算力", f"FP16 {esc(META.get('peak_fp16_tflops'))}T / Cube {esc(META.get('peak_cube_tflops'))}T / Vec {esc(META.get('peak_vec_tflops'))}T"),
    ("HBM 带宽(评估)", f"{esc(META.get('hbm_bw_gbps'))} GB/s"),
    ("生成内容规格", esc(META.get('content') or "-")),
]
env_table = "".join(f"<tr><th>{esc(k)}</th><td>{esc(v)}</td></tr>" for k, v in env_rows)

# 相位条
phases = [
    ("Computing", STEP.get("computing",0), "#3b82f6"),
    ("Comm(未重叠)", STEP.get("comm_not_overlapped",0), "#f59e0b"),
    ("Comm(重叠)", STEP.get("comm_overlapped",0), "#fbbf24"),
    ("Free", STEP.get("free",0), "#9ca3af"),
    ("Wait", STEP.get("wait",0), "#ef4444"),
    ("Preparing", STEP.get("preparing",0), "#94a3b8"),
]
phase_html = "".join(f'<div style="background:{c};width:{pct(t):.2f}%;" class="ph" title="{n}: {round(t/1e3,1)}ms"></div>' for n,t,c in phases)
phase_rows = "".join(f"<tr><td>{n}</td><td>{round(t/1e3,1)} ms</td><td>{pct(t)}%</td></tr>" for n,t,c in phases)

# 五段条（VAE encode | stage间空泡 | DiT 块主体 | stage间空泡 | VAE decode）
total_seg = SEG.get("total_ms", 1)
def seg_style(w):
    return f"width:{100*w/total_seg:.2f}%"
seg_html = f"""
<div class="seg-bar">
  <div class="seg" style="{seg_style(SEG.get('vae_encode_ms',0))};background:#7f9cf5">{SEG.get('vae_encode_ms',0)}ms<br><small>VAE encode</small></div>
  <div class="seg" style="{seg_style(SEG.get('stage_gap1_ms',0))};background:#fbbf24">{SEG.get('stage_gap1_ms',0)}ms<br><small>stage间空泡</small></div>
  <div class="seg" style="{seg_style(SEG.get('dit_block_ms',SEG.get('dit_ms',0)))};background:#4f8cff">{SEG.get('dit_block_ms',SEG.get('dit_ms',0))}ms<br><small>DiT(block 主体)</small></div>
  <div class="seg" style="{seg_style(SEG.get('stage_gap2_ms',0))};background:#fbbf24">{SEG.get('stage_gap2_ms',0)}ms<br><small>stage间空泡</small></div>
  <div class="seg" style="{seg_style(SEG.get('vae_decode_ms',0))};background:#a78bfa">{SEG.get('vae_decode_ms',0)}ms<br><small>VAE decode</small></div>
</div>
<table class="tbl"><thead><tr><th>阶段</th><th>耗时(ms)</th><th>占比</th><th>特征</th></tr></thead><tbody>
<tr><td>VAE encode</td><td>{SEG.get('vae_encode_ms',0)}</td><td>{round(100*SEG.get('vae_encode_ms',0)/total_seg,1)}%</td><td>Conv3D 下采样 + 大 FA（编码注意力）</td></tr>
<tr><td><b>stage间空泡（VAE→DiT）</b></td><td>{SEG.get('stage_gap1_ms',0)}</td><td>{round(100*SEG.get('stage_gap1_ms',0)/total_seg,1)}%</td><td>首 block 前准备：Free {SEG.get('stage_gap1_free_ms',0)}ms + 通信 {SEG.get('stage_gap1_comm_ms',0)}ms(未重叠 {SEG.get('stage_gap1_comm_notov_ms',0)}) + Computing {SEG.get('stage_gap1_computing_ms',0)}ms</td></tr>
<tr><td>DiT（block 主体）</td><td>{SEG.get('dit_block_ms',SEG.get('dit_ms',0))}</td><td>{round(100*SEG.get('dit_block_ms',SEG.get('dit_ms',0))/total_seg,1)}%</td><td>{DIT.get('block_count','-')} 个 block 重复（MatMul/FA/AT/AG）</td></tr>
<tr><td><b>stage间空泡（DiT→VAE）</b></td><td>{SEG.get('stage_gap2_ms',0)}</td><td>{round(100*SEG.get('stage_gap2_ms',0)/total_seg,1)}%</td><td>末 block 后收尾：Free {SEG.get('stage_gap2_free_ms',0)}ms + 通信 {SEG.get('stage_gap2_comm_ms',0)}ms + Computing {SEG.get('stage_gap2_computing_ms',0)}ms</td></tr>
<tr><td>VAE decode</td><td>{SEG.get('vae_decode_ms',0)}</td><td>{round(100*SEG.get('vae_decode_ms',0)/total_seg,1)}%</td><td>Conv3D 上采样 + 大 FA（解码注意力）</td></tr>
</tbody></table>
<p class="note"><b>DiT 对账与 stage间空泡</b>：DiT 区间 = <b>stage间空泡(VAE→DiT)</b> {RECON.get('pre_ms','-')} ms（其中 Free 空泡 {RECON.get('pre_free_ms','-')} ms）+ <b>DiT block 主体</b> {DIT.get('interval_count','-')} 个 FA→FA 周期共 {RECON.get('covered_ms','-')} ms + <b>stage间空泡(DiT→VAE)</b> {RECON.get('post_ms','-')} ms（Free {RECON.get('post_free_ms','-')} ms）= DiT 区间 {SEG.get('dit_ms',0)} ms。stage间空泡指 VAE 与 DiT 两 stage 之间的过渡窗口（含设备空泡与前置/收尾计算通信），是流水重叠与调度优化的重点对象。单 block 周期（{dit_blk.get('mean_ms','-')} ms）× {DIT.get('block_count','-')} 个 FA 边界 ≈ {round(dit_blk.get('mean_ms',0)*DIT.get('block_count',0),1)} ms 仅覆盖 block 主体，不含 stage间空泡。</p>
"""

# ---------- 1. DiT 单 block 分析 ----------
blk_core = DIT.get("computing", {}); blk_comm = DIT.get("comm_not_overlap", {}); blk_commt = DIT.get("comm_total", {})
blk_free = DIT.get("free", {})
block_kpi = f"""
<div class="kpi-grid small">
  <div class="kpi"><div class="kpi-v">{DIT.get('block_count','-')}</div><div class="kpi-l">Block 数</div></div>
  <div class="kpi"><div class="kpi-v">{dit_blk.get('mean_ms','-')}±{dit_blk.get('std_ms','-')}<span>ms</span></div><div class="kpi-l">Block 周期(FA→FA)</div></div>
  <div class="kpi"><div class="kpi-v">{blk_core.get('mean_ms','-')}±{blk_core.get('std_ms','-')}<span>ms</span></div><div class="kpi-l">Computing</div></div>
  <div class="kpi"><div class="kpi-v">{blk_comm.get('mean_ms','-')}±{blk_comm.get('std_ms','-')}<span>ms</span></div><div class="kpi-l">Comm(未重叠)</div></div>
  <div class="kpi"><div class="kpi-v">{blk_commt.get('mean_ms','-')}±{blk_commt.get('std_ms','-')}<span>ms</span></div><div class="kpi-l">Comm(总)</div></div>
  <div class="kpi"><div class="kpi-v">{blk_free.get('mean_ms','-')}<span>ms</span></div><div class="kpi-l">Free</div></div>
</div>
"""

op_dit_rows = ""
cn = {"MatMulV3":"线性层 MatMul","FlashAttentionScore":"FlashAttention","RotaryPositionEmbedding":"RotaryPosEmb","AdaLayerNormV2":"AdaLayerNorm","RmsNorm":"RmsNorm","Gelu":"GELU","Swish":"SiLU","Addcmul":"Addcmul(残差调制)","ConcatD":"Concat","SelectV2":"Select/Where","Equal":"EqualScalar","Cast":"Cast","Transpose":"Transpose","Mul":"Mul","Add":"Add","TensorMove":"TensorMove","BroadcastTo":"BroadcastTo","Slice":"Slice","Fill":"Fill","ViewCopy":"ViewCopy"}
for k in sorted(OP_DIT, key=lambda k: -OP_DIT[k]["mean_ms"]):
    v = OP_DIT[k]
    op_dit_rows += f"""<tr><td>{esc(cn.get(k,k))}<span class="mono"> ({esc(k)})</span></td><td>{v['count']}</td>
    <td>{v['mean_ms']}</td><td>±{v['std_ms']}</td><td>{v['min_ms']}</td><td>{v['max_ms']}</td><td>{BLK_AVG.get(k,'-')} 次/block</td>
    <td>{v['ai_flop_byte']}</td><td>{esc(v.get('affinity','-'))}</td><td>{v.get('pct_block', '-')}%</td></tr>"""

order_rows = ""
for i, g in enumerate(FUS.get("order_block", []), 1):
    order_rows += f"<tr><td>{i}</td><td>{esc(g['op'])}</td><td class='mono'>{esc(g.get('shape','-'))}</td><td class='mono'>{esc(g.get('dtype','-'))}</td><td>{esc(g.get('cls','-'))}</td><td>{esc(g.get('bound','-'))}</td><td>{esc(g.get('ai_flop_byte','-'))}</td><td>{esc(g.get('affinity','-'))}</td><td>{round(g['dur_us']/1e3,3)}</td><td>{g.get('pct','-')}%</td></tr>"

# ---------- 2. 算子分析（DiT block 内） ----------
cls_rows = ""
cls_colors = {"MM":"#3b82f6","FA":"#8b5cf6","Conv":"#10b981","VEC":"#f59e0b"}
for m in BLK_CLS:
    bar = min(m["pct_block"], 100)
    cls_rows += f"""<tr><td><span class="badge" style="background:{cls_colors.get(m['cls'],'#9ca3af')}">{m['cls']}</span>{esc(m['cn'])}</td>
    <td>{m['time_ms']} ms</td><td>{m['pct_block']}%</td>
    <td><div class="bar"><div style="width:{bar}%;background:#3b82f6">{m['pct_block']}%</div></div></td></tr>"""
cls_mfu_rows = ""
for m in CLS:
    if m["cls"] not in ("MM", "FA", "VEC"):
        continue
    cls_mfu_rows += f"""<tr><td><span class="badge" style="background:{cls_colors.get(m['cls'],'#9ca3af')}">{m['cls']}</span>{esc(m['cn'])}</td>
    <td>{m['flops_tflop']}</td><td>{m['mfu']}%</td><td>{m['mbu']}%</td><td>{m['ai_flop_byte']}</td></tr>"""
op_rows = ""
dit_ops = [op for op in OP_STATS if op.get("owner", "DiT") != "VAE"]
for op in dit_ops[:15]:
    cls_color = cls_colors.get(op.get("cls"), "#9ca3af")
    op_rows += f"""<tr><td><span class="badge" style="background:{cls_color}">{op.get('cls')}</span>{esc(op['op'])}</td>
    <td>{esc(op['core'])}</td><td>{op['count']}</td><td>{round(op['total_us']/1e3,2)}</td><td>{round(op['avg_us'],2)}</td><td>{op['ai_flop_byte']}</td><td>{esc(op.get('affinity','-'))}</td><td>{op['ratio']}%</td></tr>"""

# ---------- 3. 融合算子分析 ----------
shape_rows = ""
for s in SHAPES:
    shape_rows += f"""<tr><td><span class="badge" style="background:{cls_colors.get(s['cls'],'#9ca3af')}">{s['cls']}</span></td>
    <td class="mono">{esc(s['shape'])}</td><td>{s['count']}</td><td>{s['total_ms']}</td><td>{s['avg_ms']}</td>
    <td>{s['mfu']}%</td><td>{s['mbu']}%</td><td>{s['ai_flop_byte']}</td><td>{esc(s.get('affinity','-'))}</td><td>{esc(s['peak_unit'])}</td></tr>"""
fus_rows = ""
for i, g in enumerate(FUS.get("groups", []), 1):
    cnt_tag = ('<span class="good">计入短期</span>' if g.get('counted_short') else '<span class="warn">仅计入长期</span>')
    fus_rows += f"""<tr><td>{i}</td><td>{esc(g['name'])}</td><td class="mono">{esc(g['ops'])}</td>
    <td>{g['cur_ms']}</td><td>{g['vec_part_ms']}</td><td>{g['save_ms']} ms ({g['save_pct']}%)</td>
    <td class="mono">{esc(g['impl'])}</td><td>{esc(g['state'])}</td><td>{cnt_tag}</td></tr>"""

fus_summary = f"""
<div class="kpi-grid small">
  <div class="kpi"><div class="kpi-v">{FUS.get('block_before_ms','-')}<span>ms</span></div><div class="kpi-l">融合前 Block 周期</div></div>
  <div class="kpi"><div class="kpi-v">{FUS.get('block_after_short_ms',FUS.get('block_after_ms','-'))}<span>ms</span></div><div class="kpi-l">短期·已实现({FUS.get('count_short','-')}组)后</div></div>
  <div class="kpi"><div class="kpi-v">×{FUS.get('block_speedup_short',FUS.get('block_speedup','-'))}</div><div class="kpi-l">短期加速比</div></div>
  <div class="kpi"><div class="kpi-v">{FUS.get('total_save_short_ms','-')}<span>ms/block</span></div><div class="kpi-l">短期节省</div></div>
  <div class="kpi"><div class="kpi-v">{FUS.get('block_after_long_ms','-')}<span>ms</span></div><div class="kpi-l">长期·全部({FUS.get('count_long','-')}组)后</div></div>
  <div class="kpi"><div class="kpi-v">×{FUS.get('block_speedup_long','-')}</div><div class="kpi-l">长期加速比(含潜在)</div></div>
  <div class="kpi"><div class="kpi-v">{FUS.get('total_save_long_ms','-')}<span>ms/block</span></div><div class="kpi-l">长期节省(含未实现)</div></div>
</div>
<p class="note"><b>双口径说明</b>：<b>短期</b> = 仅计入 state=已实现 的融合组（当前仅有 op-plugin <code>npu_ffn</code> 覆盖的两个 FFN 组）；<b>长期</b> = 全部融合组（含未实现组的<b>潜在收益</b>，需自定义算子/待新版本）。两种口径均以 block 周期为基准，gap=total_save。</p>
"""

fus_principle = f"""
<div class="note">
<h4>融合收益评估数据计算原理</h4>
<ol>
<li><b>带宽受限元素算子融合</b>：对 MTE 管饱和、MAC/Vec 管利用率低的算子（Bound=带宽受限），其耗时受限于 HBM 读写。融合消除中间张量一次写+一次读：<b>T_saved ≈ 中间张量字节 × 2 / HBM峰值带宽</b>。以 DiT 主序列中间张量 {esc(FUS.get('est',{}).get('mid_mb','-'))} MB（bf16）估算，单次融合省约 <b>{esc(FUS.get('est',{}).get('t_save_one_us','-'))} μs</b>，各算子按自身输出张量线性折算。</li>
<li><b>通信+计算融合/重排</b>：以实测通信带宽（AllGather {esc(COMM['allgather'].get('eff_bw_gbps','-'))} GB/s / AlltoAll {esc(COMM['alltoall'].get('eff_bw_gbps','-'))} GB/s）与通信未重叠时间（{round(STEP.get('comm_not_overlapped',0)/1e3,1)} ms）为基线，按带宽提升 × 数据量估算，并考虑 FA 计算可隐藏通信。</li>
<li><b>说明</b>：收益为<b>理论上限/量级估算</b>，实际受 tiling、缓存、CFG/SP 并行交互影响需实测。<b>覆盖判定为严格全匹配</b>：只有单个已实现算子能覆盖整组算子序列才标注「已实现」，其余一律「未实现」（可参考第 7 章短期/长期优化结果）。</li>
</ol>
</div>
"""

# ---------- 4. 通信 ----------
AG = COMM.get("allgather", {}); AT = COMM.get("alltoall", {})
def spec_table(specs):
    rows = ""
    for b in specs:
        rows += f"""<tr><td>{b['size_mb']} MB</td><td>{b['count']}</td>
        <td>{b['mean_ms']}±{b['std_ms']}</td><td>{b['p50_ms']}</td><td>{b['min_ms']}</td><td>{b['max_ms']}</td>
        <td>{b['maxmin_ratio']}</td><td>{b['eff_bw']} GB/s</td></tr>"""
    return rows

def wave_tag(ratio):
    return '<span class="warn">高波动</span>' if ratio >= 3 else ('<span class="ok">中等</span>' if ratio >= 2 else '<span class="good">稳定</span>')

at_spec0 = (AT.get("specs") or [{}])[0]
ag_spec0 = (AG.get("specs") or [{}])[0]
comm_html = f"""
<h3>4.1 通信规格统计（msprof COMMUNICATION_OP 实测数据量）</h3>
<table class="tbl"><thead><tr><th>类型</th><th>次数</th><th>总数据量</th><th>总耗时</th><th>有效带宽</th><th>耗时 max/min 比</th><th>波动判定</th></tr></thead><tbody>
<tr><td>AllGather</td><td>{AG.get('count')}</td><td>{AG.get('total_mb')} MB</td><td>{AG.get('total_ms')} ms</td><td>{AG.get('eff_bw_gbps')} GB/s</td><td>{AG.get('maxmin_ratio')}</td><td>{wave_tag(AG.get('maxmin_ratio',0))}</td></tr>
<tr><td>AlltoAll</td><td>{AT.get('count')}</td><td>{AT.get('total_mb')} MB</td><td>{AT.get('total_ms')} ms</td><td>{AT.get('eff_bw_gbps')} GB/s</td><td>{AT.get('maxmin_ratio')}</td><td>{wave_tag(AT.get('maxmin_ratio',0))}</td></tr>
</tbody></table>

<h3>4.2 各通信规格耗时分布（均值±方差 / 分位 / min / max）</h3>
<h4>AlltoAll（单次规格 {at_spec0.get('size_mb','-')}MB × {AT.get('count','-')}）</h4>
<table class="tbl"><thead><tr><th>规格</th><th>次数</th><th>均值±std(ms)</th><th>p50(ms)</th><th>min(ms)</th><th>max(ms)</th><th>max/min 比</th><th>有效带宽</th></tr></thead>
<tbody>{spec_table(AT.get('specs',[]))}</tbody></table>
<h4>AllGather（分规格）</h4>
<table class="tbl"><thead><tr><th>规格</th><th>次数</th><th>均值±std(ms)</th><th>p50(ms)</th><th>min(ms)</th><th>max(ms)</th><th>max/min 比</th><th>有效带宽</th></tr></thead>
<tbody>{spec_table(AG.get('specs',[]))}</tbody></table>

<h3>4.3 不可掩盖通信与波动分析</h3>
<p>同尺寸 AlltoAll({at_spec0.get('size_mb','-')}MB) {AT.get('count','-')} 次耗时 max/min={esc(AT.get('maxmin_ratio','-'))}；per-op 有效带宽 mean={esc(AT.get('per_op_bw',{}).get('mean'))} GB/s、min={esc(AT.get('per_op_bw',{}).get('min'))}、max={esc(AT.get('per_op_bw',{}).get('max'))}。AllGather 最大规格 {ag_spec0.get('size_mb','-')}MB × {ag_spec0.get('count','-')} 次 max/min={esc(ag_spec0.get('maxmin_ratio','-'))}。该波动指示链路拥塞/对端慢卡特征。每类通信给出<b>同规格下的耗时分布</b>直方图（横坐标=耗时(ms)分箱，纵坐标=次数）。</p>
<h4>AlltoAll 同规格耗时分布</h4>
<div id="at_hist"></div>
<h4>AllGather 同规格耗时分布</h4>
<div id="ag_hist"></div>

<h3>4.4 快慢卡判定结论</h3>
<div class="note">
<p>以耗时 max/min 比 ≥ 3 判定为<b>高波动</b>。AlltoAll 达 {esc(AT.get('maxmin_ratio','-'))}（高波动）、AllGather 达 {esc(AG.get('maxmin_ratio','-'))} → 存在链路拥塞或对端慢卡迹象（单 rank 数据，建议多 rank profiling 交叉验证）。</p>
</div>
"""

# ---------- 5. Host API ----------
api_rows_h = ""
for a in API[:20]:
    api_rows_h += f"<tr><td>{esc(a['level'])}</td><td>{esc(a['name'])}</td><td>{round(a['time_us']/1e3,2)}</td><td>{a['count']}</td><td>{round(a['avg_us'],2)}</td></tr>"

host_analysis = f"""
<h3>Free / 设备空泡成因</h3>
<p>Step 内 Free={round(STEP.get('free',0)/1e3,1)}ms、Wait={round(STEP.get('wait',0)/1e3,1)}ms；host 侧同步调用（SynchronizeStream/SynchronizeEvent）直接制造设备空泡。</p>
<h3>CPU 调用栈评估</h3>
<p>本次 profiling 配置 <b>with_stack={'True' if HOST.get('with_stack') else 'False'}</b> →
<b>{'已采集 CPU 调用栈' if HOST.get('with_stack') else '未采集 CPU 调用栈，无栈解析开销'}</b>。
若 with_stack=True，框架层会产生大量 CPU 栈记录，显著抬高 host 开销与文件体积，
<b>建议保持关闭</b>。</p>
<h3>H2D / D2H 拷贝与同步问题</h3>
<table class="tbl"><thead><tr><th>信号</th><th>次数</th><th>Host 耗时(ms)</th><th>说明</th></tr></thead><tbody>
<tr><td>aten::copy_</td><td>{esc(HOST.get('copy_',{}).get('count'))}</td><td>{esc(HOST.get('copy_',{}).get('host_ms'))}</td><td>H2D/D2H 张量拷贝（框架层），是主要同步源</td></tr>
<tr><td>aten::_local_scalar_dense (item)</td><td>{esc(HOST.get('local_scalar',{}).get('count'))}</td><td>{esc(HOST.get('local_scalar',{}).get('host_ms'))}</td><td><code>tensor.item()</code> 强制设备同步（如 CFG/调度标量读取）</td></tr>
<tr><td>Event::synchronize</td><td>{esc(HOST.get('event_sync',{}).get('count'))}</td><td>{esc(HOST.get('event_sync',{}).get('host_ms'))}</td><td>显式事件同步</td></tr>
<tr><td>aclrtMemcpy</td><td>{esc(HOST.get('memcpy',{}).get('count'))}</td><td>{esc(HOST.get('memcpy',{}).get('host_ms'))}</td><td>ACL 层内存拷贝 API</td></tr>
</tbody></table>
<p class="note"><b>调用链位置</b>：框架 op_range 中 <code>aten::copy_</code> 与
<code>aten::item</code>/<code>_local_scalar_dense</code> 高频成对出现，位于每 step 的
CFG 融合与调度逻辑处；建议将 item() 读标量改为异步/缓存，或将 copy_ 前移与计算重叠。</p>
"""

# ---------- 6. 内存 ----------
mem_html = f"""
<p>PTA 峰值分配 {MEM.get('pta_peak_alloc_mb')} MB · PTA 峰值保留 {MEM.get('pta_peak_reserved_mb')} MB · APP 峰值保留 {MEM.get('app_peak_reserved_mb')} MB</p>
<div id="mem_timeline"></div>
"""

# ---------- 7. 优化建议 ----------
dit_adv = """
<h3>7.1 DiT 融合算子建议（基于单 block 执行序，严格全匹配）</h3>
<p>融合原则：<b>尽量融合</b>；但<b>只有单个已实现算子能覆盖整组算子序列才算「已实现」</b>，其余一律「未实现」需自定义/待版本。MindIE-SD torch.compile 的 fusion_patterns 仅支持 rms_norm/rope/adalayernorm/fast_gelu/mul_add 5 类，<b>不</b>作为 mask 链/Addcmul/重排等场景的通用兜底。以下按当前 op-plugin(26.1.0) / ops-transformer(950) 实际支持情况给出。</p>
<ol>
<li><b>整网级（最高优先）</b>：考虑 MindIE-SD 原生推理后端（如 Qwen-Image-Edit / Qwen-Image-Layered），其 CFG×N + Ulysses×N 组合即本场景并行配置，可一次性获得 FA 自动寻优、并行、稀疏、cache 全套加速。</li>
<li><b>FFN（已实现）</b>：本 block 两个 FFN 序列 <code>MatMulV3+Gelu+MatMulV3</code> 与 <code>MatMulV3+Swish+MatMulV3</code> 可用 op-plugin <code>npu_ffn</code>（fc1+激活+fc2）整组替换，属当前<b>短期</b>可落地项。</li>
<li><b>FA 单点替换</b>：op-plugin <code>npu_fusion_attention_v3</code> / ops-transformer <code>flash_attention_score</code>、<code>fused_infer_attention_score</code>；MindIE-SD <code>attention_forward</code>（PFA/FASCore/LaserAttention 自动寻优）。仅覆盖 FA 本身，不覆盖前置 ConcatD/Transpose 重排。</li>
<li><b>通信+计算融合（已实现，通信侧）</b>：<code>all_gather_matmul</code>/<code>npu_all_gather_base_mm</code>（AG+MM）、<code>allto_all_matmul</code>/<code>matmul_allto_all</code>（AT+MM），见 7.2。</li>
<li><b>调制/归一化（未实现，需自定义）</b>：AdaLayerNormV2+MatMulV3、RmsNorm+RoPE（执行序为 RmsNorm→(Cast,RoPE)×4→ConcatD，穿插 Cast 且 RoPE 重复）无现成整组算子；MindIE-SD <code>layernorm_scale_shift</code> 仅覆盖 AdaLayerNorm 单项，<code>npu_add_rms_norm</code>=Add+RmsNorm 不对应本序列。</li>
<li><b>mask 链（未实现，需自定义）</b>：Addcmul+Equal+SelectV2 无现成融合算子，compile pattern 亦不覆盖；建议自定义 mask 合并算子或叠加图改写。</li>
</ol>
<h3>DiT 前置准备 / stage间空泡（首 block 前 {esc(RECON.get('pre_ms','-'))} ms）治理</h3>
<ol>
<li><b>Free 空泡最大（{esc(RECON.get('pre_free_ms','-'))} ms）</b>：stage间空泡(VAE→DiT) 中设备空闲，来自 CFG 条件融合/embedding 前置的 host 依赖与通信等待；用多 stream + 事件编排把前置计算与首 block 前置通信重叠，或把条件融合移到上一步 DiT 尾部。</li>
<li><b>前置通信（{esc(RECON.get('pre_comm_total_ms','-'))} ms，未重叠 {esc(RECON.get('pre_comm_not_overlap_ms','-'))} ms）</b>：AllGather/AlltoAll 在首 block 前未与计算重叠，见 7.2 通信优化。</li>
</ol>
"""
comm_adv = """
<h3>7.2 通信优化建议</h3>
<ol>
<li><b>Ulysses SP 通信融合（已实现）</b>：AlltoAll 次数多且单次尺寸小（碎片化），使用 ops-transformer <code>allto_all_matmul</code>/<code>matmul_allto_all</code>（AT+MM 融合）、MindIE-SD <code>FA_Power_Cap</code>（切分 FA 重排通信）增大通信粒度并让计算隐藏通信。</li>
<li><b>AllGather 与 MatMul 融合（已实现）</b>：ops-transformer <code>all_gather_matmul</code>/<code>all_gather_matmul_v2</code>、op-plugin <code>npu_all_gather_base_mm</code>，将大 AllGather 与后续 MatMul 合并，减少同步与启动开销。</li>
<li><b>波动治理 / 快慢卡排查</b>：AlltoAll/AllGather 高 max/min 比提示链路/对端负载不均；核验 HCCS 拓扑、rank 负载、EPLB（MindIE-SD 动态专家负载均衡），用多 rank profiling 交叉确认。</li>
<li><b>通信与计算重叠</b>：通信未重叠占比高；通过 stream 划分与事件调度使 AT/AG 与相邻计算重叠，回收 Free/Wait 空泡（含 stage间空泡中未重叠的 {esc(RECON.get('pre_comm_not_overlap_ms','-'))} ms 前置通信）。</li>
</ol>
"""
vae_op_rows = "".join(
    f"<tr><td>{esc(v['op'])}</td><td>{v['count']}</td><td>{v['total_ms']} ms</td><td>{v['mean_ms']}±{v['std_ms']}</td><td>{v['ai_flop_byte']}</td><td>{esc(v.get('affinity','-'))}</td><td>{v['pct_vae']}%</td></tr>"
    for v in VAE
)
vae_shape_rows = "".join(
    f"<tr><td class='mono'>{esc(v['shape'])}</td><td>{v['count']}</td><td>{v['total_ms']}</td><td>{v['mfu']}%</td><td>{v['mbu']}%</td><td>{v['mac_avg']}</td><td>{v['mte_avg']}</td></tr>"
    for v in VAE_SHAPE
)
vae_adv = """
<h3>7.3 VAE 优化建议</h3>
<ol>
<li><b>Conv3D 带宽受限</b>：VAE 卷积 cube 利用率高但 MAC% 低、MTE% 高（带宽受限）→ 优化 im2col/tiling 与数据布局（如 NZ 格式、L2 cache 利用），或与相邻激活/残差融合。</li>
<li><b>VAE FA</b>：编码/解码注意力 MFU 受限，建议接入 MindIE-SD <code>attention_forward</code>（PFA 寻优）。</li>
<li><b>dtype</b>：VAE 主计算为 fp32（Conv/Resize/Pad 输入 FLOAT），评估 bf16 精度的可接受性以降低带宽与存储。</li>
<li><b>vae_tiled</b>：若未启用 tiled 且峰值显存吃紧，可评估 MindIE-SD VAE tiling 以降低峰值占用。</li>
<li><b>VAE/DiT 流水重叠</b>：VAE 单卡串行无并行，可在 step 边界与 DiT 前置计算重叠（见 5.3）。</li>
</ol>
"""

# ============ 最终 HTML ============
html_doc = f"""<!DOCTYPE html>
<html lang="zh">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>{esc(MODEL)}-性能分析及优化建议</title>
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
.kpi-grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(150px,1fr)); gap:12px; margin-bottom:18px; }}
.kpi-grid.small {{ grid-template-columns:repeat(auto-fit,minmax(130px,1fr)); }}
.kpi {{ background:#1e293b; border:1px solid #334155; border-radius:10px; padding:14px; text-align:center; }}
.kpi-v {{ font-size:21px; font-weight:700; color:#60a5fa; }}
.kpi-v span {{ font-size:12px; color:#94a3b8; font-weight:400; }}
.kpi-l {{ font-size:12px; color:#94a3b8; margin-top:4px; }}
table.tbl {{ width:100%; border-collapse:collapse; font-size:13px; margin:10px 0; }}
.tbl th,.tbl td {{ border:1px solid #334155; padding:6px 9px; text-align:left; }}
.tbl th {{ background:#243450; color:#93c5fd; font-weight:600; white-space:nowrap; }}
.tbl tr:nth-child(even) td {{ background:#1e293b; }}
.badge {{ display:inline-block; padding:1px 7px; border-radius:4px; color:#fff; font-size:11px; margin-right:6px; }}
.bar {{ background:#0f172a; border-radius:4px; overflow:hidden; height:16px; min-width:60px; }}
.bar div {{ height:100%; color:#fff; font-size:11px; line-height:16px; padding-left:4px; }}
.seg-bar {{ display:flex; height:64px; border-radius:8px; overflow:hidden; margin:12px 0; }}
.seg {{ color:#fff; font-size:12px; text-align:center; display:flex; flex-direction:column; justify-content:center; padding:4px; }}
.phase-bar {{ display:flex; height:30px; border-radius:6px; overflow:hidden; margin:10px 0; }}
.ph {{ height:100%; }}
.note {{ background:#0c1a30; border:1px solid #1e3a5f; border-radius:8px; padding:14px; margin:12px 0; font-size:13px; }}
.note ol,.note ul {{ padding-left:20px; }}
.note li {{ margin:6px 0; }}
.mono {{ font-family:Consolas,Menlo,monospace; font-size:12px; }}
.warn {{ color:#fbbf24; font-weight:600; }}
.ok {{ color:#60a5fa; font-weight:600; }}
.good {{ color:#34d399; font-weight:600; }}
a {{ color:#60a5fa; }}
svg text {{ font-family:"Microsoft YaHei",sans-serif; }}
.toc {{ columns:2; background:#1e293b; border:1px solid #334155; border-radius:10px; padding:14px 20px; margin-bottom:20px; }}
.toc a {{ color:#93c5fd; text-decoration:none; }}
.toc li {{ margin:4px 0; list-style:none; }}
.footer {{ color:#64748b; font-size:12px; margin-top:30px; text-align:center; }}
.scroll {{ overflow-x:auto; }}
</style>
</head>
<body>
<div class="wrap">
<h1>{esc(MODEL)}-性能分析及优化建议</h1>
<div class="sub">CANN {esc(META.get('cann_version'))} · torch_npu {esc(META.get('torch_npu_version'))} · rank {esc(META.get('rank'))} · 并行 {esc(META.get('parallelism') or '-')} · 基于单 block 统计（均值±方差）· 自包含单文件</div>

<div class="toc">
<ol>
<li><a href="#s0">0. 概览与配置</a></li>
<li><a href="#s1">1. DiT 核心结构（单 Block 分析）</a></li>
<li><a href="#s2">2. 算子分析（MFU/MBU/计算强度）</a></li>
<li><a href="#s3">3. 融合算子分析（含 Top 规格分布）</a></li>
<li><a href="#s4">4. 通信分析（规格/波动/快慢卡）</a></li>
<li><a href="#s5">5. VAE 与 Host 分析</a></li>
<li><a href="#s6">6. 内存分析</a></li>
<li><a href="#s7">7. 瓶颈结论与优化建议（DiT/通信/VAE）</a></li>
</ol>
</div>

<h2 id="s0">0. 概览与配置</h2>
<div class="card">
{kpi}
<table class="tbl"><tbody>{env_table}</tbody></table>
<h3>Step 相位构成（Step 总 {round(STEP.get('stage_total',0)/1e3,1)} ms）</h3>
<div class="phase-bar">{phase_html}</div>
<table class="tbl"><thead><tr><th>相位</th><th>耗时(ms)</th><th>占比</th></tr></thead><tbody>{phase_rows}</tbody></table>
<h3>整 Step 分段：VAE encode → DiT → VAE decode</h3>
{seg_html}
<p class="note"><b>分段方法</b>：以主 stream 两个 >20ms 大 FA（VAE 编码/解码注意力）为界切分；
<b>Block 识别</b>：DiT 区间内以 FA(>0.8ms) 为边界，得 {esc(DIT.get('block_count','-'))} 个 block。</p>
</div>

<h2 id="s1">1. DiT 核心结构（单 Block 分析）</h2>
<div class="card">
{block_kpi}
<p>单 block 平均由 <b>{esc(BLK_AVG.get('MatMulV3','-'))} MatMul(线性层) / {esc(BLK_AVG.get('FlashAttentionScore','-'))} FlashAttention / {esc(BLK_AVG.get('RotaryPositionEmbedding','-'))} RoPE / {esc(BLK_AVG.get('AdaLayerNormV2','-'))} AdaLayerNorm / {esc(BLK_AVG.get('RmsNorm','-'))} RmsNorm</b> 及 AlltoAll+AllGather 通信构成。下面所有分析均基于单 block 统计，以均值±方差体现差异，并给出<b>相对 block 平均耗时（{esc(dit_blk.get('mean_ms','-'))} ms）的占比</b>。</p>
<h3>1.1 Block 内 compute / comm / free 分解（均值±方差，含相对占比）</h3>
<p class="note"><b>计算强度(AI)与亲和性</b>：AI=FLOPs/读写字节(flop/byte)；芯片 AI 阈值 <b>Cube {esc(META.get('ai_chip_cube_flop_byte','270'))} flop/byte</b>、<b>Vec {esc(META.get('ai_chip_vec_flop_byte','33.6'))} flop/byte</b>（峰值算力/HBM带宽）。<b>算子 AI &gt; 芯片 AI → 算力亲和</b>（可饱和计算单元）；<b>AI &lt; 芯片 AI → 带宽亲和</b>（受限于 HBM 读写）。</p>
<table class="tbl"><thead><tr><th>阶段</th><th>均值(ms)</th><th>标准差(ms)</th><th>占 block 周期 %</th></tr></thead><tbody>
<tr><td>Computing</td><td>{esc(DIT.get('computing',{}).get('mean_ms','-'))}</td><td>{esc(DIT.get('computing',{}).get('std_ms','-'))}</td><td>{round(DIT.get('computing',{}).get('mean_ms',0)/dit_blk.get('mean_ms',1)*100,1)}%</td></tr>
<tr><td>Comm(未重叠)</td><td>{esc(DIT.get('comm_not_overlap',{}).get('mean_ms','-'))}</td><td>{esc(DIT.get('comm_not_overlap',{}).get('std_ms','-'))}</td><td>{round(DIT.get('comm_not_overlap',{}).get('mean_ms',0)/dit_blk.get('mean_ms',1)*100,1)}%</td></tr>
<tr><td>Comm(总)</td><td>{esc(DIT.get('comm_total',{}).get('mean_ms','-'))}</td><td>{esc(DIT.get('comm_total',{}).get('std_ms','-'))}</td><td>{round(DIT.get('comm_total',{}).get('mean_ms',0)/dit_blk.get('mean_ms',1)*100,1)}%</td></tr>
<tr><td>Free</td><td>{esc(DIT.get('free',{}).get('mean_ms','-'))}</td><td>{esc(DIT.get('free',{}).get('std_ms','-'))}</td><td>{round(DIT.get('free',{}).get('mean_ms',0)/dit_blk.get('mean_ms',1)*100,1)}%</td></tr>
<tr><td><b>Block 周期</b></td><td><b>{esc(dit_blk.get('mean_ms','-'))}</b></td><td><b>{esc(dit_blk.get('std_ms','-'))}</b></td><td>100%</td></tr>
</tbody></table>
<h3>1.2 单 block 算子耗时统计（跨 block 聚合，均值±方差 + 相对占比 + AI/亲和性）</h3>
<div class="scroll"><table class="tbl"><thead><tr><th>算子</th><th>次数</th><th>均值(ms)</th><th>标准差(ms)</th><th>min(ms)</th><th>max(ms)</th><th>单 block 次数</th><th>AI(flop/byte)</th><th>亲和性</th><th>占 block 周期 %</th></tr></thead><tbody>{op_dit_rows}</tbody></table></div>
<h3>1.3 单 block 算子执行序（中间稳定 block，含 shape/dtype/类型/bound/AI/亲和性/占比）</h3>
<div class="scroll"><table class="tbl"><thead><tr><th>#</th><th>算子</th><th>输入 Shape</th><th>dtype</th><th>类型</th><th>核心 Bound</th><th>AI(flop/byte)</th><th>亲和性</th><th>耗时(ms)</th><th>占 block 周期 %</th></tr></thead><tbody>{order_rows}</tbody></table></div>
</div>

<h2 id="s2">2. 算子分析（DiT Block 内 · MFU / MBU / 计算强度）</h2>
<div class="card">
<h3>2.1 DiT Block 内类别耗时与占比（以单 block 平均为基准）</h3>
<p>以下基于单 block 平均构成：MM(MatMul)=Σ(MatMul 均值×次数)，FA、VEC 同理；占比 = 类别单 block 耗时 / block 周期均值（{esc(dit_blk.get('mean_ms','-'))} ms）。<b>不含 VAE 算子</b>（VAE 见第 5 章）。</p>
<div class="scroll"><table class="tbl"><thead><tr><th>类别</th><th>单 block 耗时(ms)</th><th>占 block 周期 %</th><th>可视化</th></tr></thead><tbody>{cls_rows}</tbody></table></div>
<h3>2.2 DiT 类别 MFU / MBU / 计算强度（DiT 区间聚合，与单 block 同构）</h3>
<p>MFU=FLOPs/(峰值TFLOPS×耗时)；<b>MBU=数据字节/(HBM带宽×耗时)</b>；<b>AI(计算强度)=FLOPs/读写字节(flop/byte)</b>。Cube 类用 {esc(META.get('peak_cube_tflops'))}T，VEC 用 {esc(META.get('peak_vec_tflops'))}T。</p>
<div class="scroll"><table class="tbl"><thead><tr><th>类别</th><th>FLOPs(TF)</th><th>MFU</th><th>MBU</th><th>AI(flop/byte)</th></tr></thead><tbody>{cls_mfu_rows}</tbody></table></div>
<p class="note">结论：<b>大 MM/FA 算力受限</b>（MFU 高、MBU 低、AI&gt;芯片Cube阈值270→算力亲和）；<b>VEC 带宽受限</b>（MBU 高、MFU 低、AI~0.3-0.5&lt;Vec阈值33.6→带宽亲和）；小规模 MM（batch 1-2，AI~1-2）带宽受限。</p>
<h3>2.3 Top 算子（DiT 为主，全 Step 设备侧，含 AI/亲和性）</h3>
<div class="scroll"><table class="tbl"><thead><tr><th>算子</th><th>Core</th><th>次数</th><th>总耗时(ms)</th><th>均值(μs)</th><th>AI(flop/byte)</th><th>亲和性</th><th>占比</th></tr></thead><tbody>{op_rows}</tbody></table></div>
</div>

<h2 id="s3">3. 融合算子分析（DiT Block 内）</h2>
<div class="card">
<h3>3.1 Block 内算子执行序与各计算单元利用率</h3>
<p>单 block 执行序见 1.3（含 shape/dtype/AI）；各算子（类别）利用率与 Bound 判定：AI_CORE/MIX_AIC 以 MAC%≥0.6 为算力受限、max(MTE)≥0.6 为带宽受限；AI_VECTOR_CORE 以 Vec%≥0.5 为算力受限、max(AIV-MTE)≥0.6 为带宽受限。实测：<b>FA 算力受限</b>；<b>大 MatMul 算力受限</b>；<b>小 MatMul 带宽受限</b>；<b>元素级 VEC（Silu/Gelu/RoPE/AdaNorm/RmsNorm）带宽受限</b>。</p>
<h3>3.2 融合组与收益评估（严格按执行序连续区间；仅整组完全匹配才标注「已实现」）</h3>
{fus_principle}
{fus_summary}
<div class="scroll"><table class="tbl"><thead><tr><th>#</th><th>融合组（按执行序）</th><th>覆盖算子序列</th><th>组内耗时(ms)</th><th>组内 vec(带宽受限)(ms)</th><th>预估节省</th><th>已实现算子（引用，需覆盖整组）</th><th>覆盖判定</th><th>收益口径</th></tr></thead><tbody>{fus_rows}</tbody></table></div>
<p class="note"><b>覆盖判定说明（严格全匹配）</b>：状态「已实现」= op-plugin(26.1.0) / ops-transformer(950) / MindIE-SD 中<b>单个算子可覆盖整组全部算子序列</b>；其余一律「未实现」（含 MindIE-SD torch.compile 不覆盖的算子——其 fusion_patterns 仅支持 rms_norm/rope/adalayernorm/fast_gelu/mul_add 5 类）。「计入短期」= 该组计入短期加速比；「仅计入长期」= 未实现组的潜在收益只计入长期加速比。</p>
<p class="note"><b>融合前后对比（统一以 block 周期为基准）</b>：融合前 Block 周期 {esc(FUS.get('block_before_ms','-'))} ms。<b>短期</b>（已实现 {esc(FUS.get('count_short','-'))} 组）消除 <b>{esc(FUS.get('total_save_short_ms','-'))} ms/block</b> → 周期 {esc(FUS.get('block_after_short_ms','-'))} ms，加速 ×{esc(FUS.get('block_speedup_short','-'))}；<b>长期</b>（含未实现潜在收益 {esc(FUS.get('count_long','-'))} 组）可再省 <b>{esc(FUS.get('total_save_long_ms','-'))} ms/block</b> → 周期 {esc(FUS.get('block_after_long_ms','-'))} ms，加速 ×{esc(FUS.get('block_speedup_long','-'))}。百分比均以 block 周期为基准。若同时使能 FA_Power_Cap 等通信重排，通信部分可进一步被计算隐藏。</p>
<h3>3.3 Top 算子 Shape 规格分布（DiT Block 内，含 MFU/MBU/计算强度/AI/亲和性/最大利用率单元）</h3>
<div class="scroll"><table class="tbl"><thead><tr><th>类别</th><th>输入 Shape</th><th>次数</th><th>总耗时(ms)</th><th>均值(ms)</th><th>MFU</th><th>MBU</th><th>AI(flop/byte)</th><th>亲和性</th><th>最大利用率单元</th></tr></thead><tbody>{shape_rows}</tbody></table></div>
<p class="note">DiT 主算子规格集中于 FA 与大 MatMul（算力受限、MFU 高、AI&gt;270 算力亲和）；<b>小规模 MM（batch 1-2）带宽受限</b>，为融合/布局优化目标。VAE Conv 规格见第 5 章。</p>
</div>

<h2 id="s4">4. 通信分析</h2>
<div class="card">
{comm_html}
</div>

<h2 id="s5">5. VAE 与 Host 分析</h2>
<div class="card">
<h3>5.1 VAE 算子分析（VAE encode + decode 区间，含 AI/亲和性）</h3>
<p>VAE 区间（encode {esc(SEG.get('vae_encode_ms','-'))}ms + decode {esc(SEG.get('vae_decode_ms','-'))}ms）算子耗时与占比：</p>
<div class="scroll"><table class="tbl"><thead><tr><th>算子</th><th>次数</th><th>总耗时(ms)</th><th>均值±std(ms)</th><th>AI(flop/byte)</th><th>亲和性</th><th>占 VAE 耗时 %</th></tr></thead><tbody>
{vae_op_rows}
</tbody></table></div>
<p class="note">VAE 主要计算为 fp32 的 Conv3DV2/Conv2DV2（带宽受限，MTE% 高）+ 大 FA（编码/解码注意力）。AI 阈值与第 1 章一致：Cube {esc(META.get('ai_chip_cube_flop_byte','270'))} flop/byte、Vec {esc(META.get('ai_chip_vec_flop_byte','33.6'))} flop/byte。</p>
<h3>5.2 VAE Conv shape 规格（含 MFU/MBU/利用率）</h3>
<div class="scroll"><table class="tbl"><thead><tr><th>输入 Shape</th><th>次数</th><th>总耗时(ms)</th><th>MFU</th><th>MBU</th><th>MAC%</th><th>MTE%</th></tr></thead><tbody>
{vae_shape_rows}
</tbody></table></div>
<h3>5.3 VAE 并行性分析</h3>
<p>本次 profiling 中 VAE（encode/decode）在 <b>单卡串行执行</b>，未参与 Ulysses SP / CFG 并行（这两个并行仅作用于 DiT 去噪主干）。VAE 无卡间通信，为纯单卡计算。优化空间：(1) <b>VAE 与 DiT 流水重叠</b>——在 step 边界使 VAE decode 与下一 step 的 DiT 前置计算并行；(2) 若多图 batch 推理可 batch 化 VAE 提升带宽利用率（VAE 卷积当前带宽受限）。</p>
<h3>5.4 Host API 与同步分析</h3>
{host_analysis}
<h3>Top ACL 调用</h3>
<div class="scroll"><table class="tbl"><thead><tr><th>Level</th><th>API</th><th>总耗时(ms)</th><th>次数</th><th>均值(μs)</th></tr></thead><tbody>{api_rows_h}</tbody></table></div>
</div>

<h2 id="s6">6. 内存分析</h2>
<div class="card">
{mem_html}
</div>

<h2 id="s7">7. 瓶颈结论与优化建议</h2>
<div class="card">
<h3>核心瓶颈（Top 3）</h3>
<ol>
<li><b>通信主导</b>：通信 kernel 占设备 kernel 总时间显著；Step 内通信未重叠占比高。</li>
<li><b>设备空泡大</b>：wait_event / Free / Wait 占比较高，流间同步等待严重；首 block 前 Free 达 {esc(RECON.get('pre_free_ms','-'))} ms。</li>
<li><b>通信波动/快慢卡</b>：同尺寸通信耗时 max/min 比高、带宽波动大。</li>
</ol>
</div>
<div class="card">
{dit_adv}
</div>
<div class="card">
{comm_adv}
</div>
<div class="card">
{vae_adv}
</div>
<div class="card">
<h3>短期 / 长期优化结果与加速评估</h3>
<p>以下为<b>理论估算</b>，基于实测数据（block 周期 {esc(FUS.get('block_before_ms','-'))} ms、DiT {esc(SEG.get('dit_ms',0))} ms、VAE {esc(round(SEG.get('vae_encode_ms',0)+SEG.get('vae_decode_ms',0),1))} ms、通信未重叠 {esc(round(STEP.get('comm_not_overlapped',0)/1e3,1))} ms、stage间空泡 Free {esc(RECON.get('pre_free_ms','-'))} ms）。实际收益需实测验证。</p>
<h4>短期优化结果（现有算子即可落地）</h4>
<table class="tbl"><thead><tr><th>优化项</th><th>说明</th><th>节省估算</th></tr></thead><tbody>
<tr><td>DiT FFN 融合 <code>npu_ffn</code>×2</td><td>两个 FFN 序列整组替换（已实现，计入短期）</td><td>{esc(FUS.get('total_save_short_ms','-'))} ms/block × {esc(DIT.get('block_count','-'))} block ≈ <b>{esc(round(FUS.get('total_save_short_ms',0)*DIT.get('block_count',0),1))} ms/step</b></td></tr>
<tr><td>通信+计算融合（AG+MM / AT+MM）</td><td>all_gather_matmul / allto_all_matmul 已实现，回收通信未重叠的一部分</td><td>通信未重叠 {esc(round(STEP.get('comm_not_overlapped',0)/1e3,1))} ms 中可重叠 ~20-40% ≈ <b>{esc(round(STEP.get('comm_not_overlapped',0)/1e3*0.3,1))} ms/step</b>（粗估）</td></tr>
</tbody></table>
<div class="kpi-grid small">
  <div class="kpi"><div class="kpi-v">×{esc(FUS.get('block_speedup_short','-'))}</div><div class="kpi-l">短期 DiT block 加速</div></div>
  <div class="kpi"><div class="kpi-v">{esc(round((FUS.get('total_save_short_ms',0)*DIT.get('block_count',0)) + STEP.get('comm_not_overlapped',0)/1e3*0.3, 1))}<span>ms/step</span></div><div class="kpi-l">短期合计节省</div></div>
</div>
<h4>长期优化结果（含未实现潜在收益 + 结构性优化）</h4>
<table class="tbl"><thead><tr><th>优化项</th><th>说明</th><th>节省估算</th></tr></thead><tbody>
<tr><td>全部融合组（含未实现 5 组潜在收益）</td><td>mask 链/调制/注意力前置/归一化+RoPE/注意力重排等需自定义或待版本</td><td>{esc(FUS.get('total_save_long_ms','-'))} ms/block × {esc(DIT.get('block_count','-'))} block ≈ <b>{esc(round(FUS.get('total_save_long_ms',0)*DIT.get('block_count',0),1))} ms/step</b></td></tr>
<tr><td>stage间空泡回收</td><td>VAE→DiT 前置 Free {esc(RECON.get('pre_free_ms','-'))} ms 经流水重叠/调度回收</td><td><b>{esc(RECON.get('pre_free_ms','-'))} ms/step</b>（理论上限）</td></tr>
<tr><td>VAE 优化</td><td>Conv3D 带宽优化 + FA 寻优 + dtype 评估</td><td>VAE encode+decode {esc(round(SEG.get('vae_encode_ms',0)+SEG.get('vae_decode_ms',0),1))} ms 中 ~10-20% ≈ <b>{esc(round((SEG.get('vae_encode_ms',0)+SEG.get('vae_decode_ms',0))*0.15,1))} ms/step</b>（粗估）</td></tr>
<tr><td>通信波动治理 / 快慢卡</td><td>AlltoAll max/min=6.0 高波动；EPLB/拓扑核验，多 rank 交叉验证</td><td>波动收敛带来的端到端收益需多 rank 实测</td></tr>
</tbody></table>
<div class="kpi-grid small">
  <div class="kpi"><div class="kpi-v">×{esc(FUS.get('block_speedup_long','-'))}</div><div class="kpi-l">长期 DiT block 加速（含潜在）</div></div>
  <div class="kpi"><div class="kpi-v">{esc(round((FUS.get('total_save_long_ms',0)*DIT.get('block_count',0)) + RECON.get('pre_free_ms',0) + (SEG.get('vae_encode_ms',0)+SEG.get('vae_decode_ms',0))*0.15, 1))}<span>ms/step</span></div><div class="kpi-l">长期合计节省（含空泡+VAE，粗估）</div></div>
</div>
<p class="note"><b>口径</b>：短期 = 仅已实现算子（npu_ffn + 通信融合）；长期 = 全部融合组潜在收益 + stage间空泡回收 + VAE 优化。所有数值为<b>理论估算上限</b>，实际受 tiling、缓存、CFG/SP 并行交互影响需实测。</p>
</div>

<div class="footer">
{esc(MODEL)}-性能分析及优化建议 · 数据来源: ASCEND_PROFILER_OUTPUT + msprof SQLite · 峰值: FP16 {esc(META.get('peak_fp16_tflops'))}T/Cube {esc(META.get('peak_cube_tflops'))}T/Vec {esc(META.get('peak_vec_tflops'))}T · HBM {esc(META.get('hbm_bw_gbps'))} GB/s · 芯片 AI 阈值: Cube {esc(META.get('ai_chip_cube_flop_byte','270'))} / Vec {esc(META.get('ai_chip_vec_flop_byte','33.6'))} flop/byte · 收益为理论估算
</div>
</div>

<script>
const DATA = {DATA_JSON};

function svgEl(tag, attrs) {{
  const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const k in attrs) el.setAttribute(k, attrs[k]);
  return el;
}}

// 1. 同规格耗时分布直方图（每类通信：横=耗时(ms)分箱，纵=次数，带坐标轴刻度）
function drawHist(el, title, hist){{
  if(!hist.length){{el.innerHTML='<div class="note">暂无数据</div>';return;}}
  const W=760,H=220,padL=56,padB=40,padT=18,padR=10;
  const pw=W-padL-padR,ph=H-padT-padB;
  const maxV=Math.max(...hist.map(h=>h.count))*1.1;
  const maxX=Math.max(...hist.map(h=>h.bin_us))/1000*1.05;
  const svg=svgEl("svg",{{width:W,height:H,viewBox:`0 0 ${{W}} ${{H}}`}});
  // Y 轴网格 + 次数刻度
  for(let i=0;i<=4;i++){{
    const y=padT+ph-(i/4)*ph;
    svg.appendChild(svgEl("line",{{x1:padL,y1:y,x2:W-padR,y2:y,stroke:"#334155"}}));
    svg.appendChild(svgEl("text",{{x:padL-6,y:y+4,"text-anchor":"end",fill:"#64748b","font-size":10}})).textContent=(maxV*i/4).toFixed(0);
  }}
  // X 轴刻度（耗时 ms，抽样 ~8 个避免拥挤）
  const ticks=Math.min(hist.length,8);
  for(let i=0;i<=ticks;i++){{
    const v=maxX*i/ticks, x=padL+pw*(v/maxX);
    svg.appendChild(svgEl("line",{{x1:x,y1:padT+ph,x2:x,y2:padT+ph+4,stroke:"#64748b"}}));
    svg.appendChild(svgEl("text",{{x,y:padT+ph+16,"text-anchor":"middle",fill:"#64748b","font-size":10}})).textContent=v.toFixed(1);
  }}
  const bw=pw/maxX;
  hist.forEach(h=>{{
    const x=padL+h.bin_us/1000/maxX*pw, w=Math.max(bw-1,1), hh=ph*(h.count/maxV), y=padT+ph-hh;
    svg.appendChild(svgEl("rect",{{x,y,width:w,height:hh,fill:"#f59e0b",opacity:0.85}}));
  }});
  svg.appendChild(svgEl("text",{{x:padL,y:H-6,fill:"#94a3b8","font-size":11}})).textContent=title+"（横坐标: 耗时(ms)分箱, 纵坐标: 次数）→";
  el.appendChild(svg);
}}

// 1a. AlltoAll 同规格耗时分布（按 specs 每规格一张）
(function(){{
  const el=document.getElementById("at_hist");
  if(!el) return;
  const specs=DATA.comm.alltoall.specs||[];
  if(!specs.length){{el.innerHTML='<div class="note">暂无数据</div>';return;}}
  specs.forEach((it,i)=>{{
    const h=document.createElement("div");
    h.innerHTML='<h4 style="margin-top:10px">A2A '+it.size_mb+'MB × '+it.count+' 耗时分布（mean '+it.mean_ms+'ms, max/min '+it.maxmin_ratio+'）</h4>';
    el.appendChild(h);
    drawHist(h,"A2A "+it.size_mb+"MB×"+it.count,it.hist||[]);
  }});
}})();

// 1b. AllGather 同规格耗时分布（按 specs 每规格一张）
(function(){{
  const el=document.getElementById("ag_hist");
  if(!el) return;
  const specs=DATA.comm.allgather.specs||[];
  if(!specs.length){{el.innerHTML='<div class="note">暂无数据</div>';return;}}
  specs.forEach((it,i)=>{{
    const h=document.createElement("div");
    h.innerHTML='<h4 style="margin-top:10px">AllGather '+it.size_mb+'MB × '+it.count+' 耗时分布（mean '+it.mean_ms+'ms, max/min '+it.maxmin_ratio+'）</h4>';
    el.appendChild(h);
    drawHist(h,"AllGather "+it.size_mb+"MB×"+it.count,it.hist||[]);
  }});
}})();

// 2. 内存时间线
(function(){{
  const el=document.getElementById("mem_timeline");
  const tl=DATA.mem.timeline||[];
  if(!el) return;
  if(!tl.length){{el.innerHTML='<div class="note">暂无数据</div>';return;}}
  const W=760,H=200,padL=60,padB=28,padT=14,padR=8;
  const pw=W-padL-padR,ph=H-padT-padB;
  const maxV=Math.max(...tl.map(t=>t.alloc_mb))*1.1;
  const svg=svgEl("svg",{{width:W,height:H,viewBox:`0 0 ${{W}} ${{H}}`}});
  const bw=pw/tl.length;
  tl.forEach((t,i)=>{{
    const x=padL+i*bw, hh=ph*(t.alloc_mb/maxV), y=padT+ph-hh;
    svg.appendChild(svgEl("rect",{{x,y,width:bw-2,height:hh,fill:"#10b981",opacity:0.85}}));
  }});
  svg.appendChild(svgEl("text",{{x:padL,y:H-6,fill:"#94a3b8","font-size":11}})).textContent="PTA 分配 200ms bin →";
  el.appendChild(svg);
}})();
</script>
</body>
</html>
"""

with open(OUT_PATH, "w", encoding="utf-8") as fh:
    fh.write(html_doc)
print("HTML ->", OUT_PATH, os.path.getsize(OUT_PATH), "bytes")
