#!/usr/bin/env node
// 昇腾 Profiling 报告校验器（diffusion-profiling-analysis skill）
// 用法: node validate_report.mjs <report.html>
// 校验: 内嵌 <script> JS 语法 + mock-DOM 执行、HTML 标签平衡、章节锚点、内嵌 DATA JSON、
//        关键 div 存在。
const fs = require("fs");
const path = require("path");

const file = process.argv[2];
if (!file) {
  console.error("用法: node validate_report.mjs <report.html>");
  process.exit(2);
}
const p = path.resolve(file);
if (!fs.existsSync(p)) {
  console.error("文件不存在:", p);
  process.exit(2);
}
const s = fs.readFileSync(p, "utf8");
let failed = false;
const fail = (msg) => { failed = true; console.error("FAIL:", msg); };
const ok = (msg) => console.log("OK:", msg);

// ---- 1. HTML 基本结构 ----
if (!/<meta charset="UTF-8">/.test(s)) fail("缺少 <meta charset=\"UTF-8\">");
for (const tag of ["html", "head", "body", "script", "table", "div"]) {
  const open = (s.match(new RegExp("<" + tag + "[ >]", "g")) || []).length;
  const close = (s.match(new RegExp("</" + tag + ">", "g")) || []).length;
  if (open !== close) fail(`标签 <${tag}> 不平衡 open=${open} close=${close}`);
}
ok("HTML 标签平衡");

// ---- 2. 章节锚点连续 ----
for (let i = 0; i <= 7; i++) {
  if (!s.includes('id="s' + i + '"')) fail(`缺少章节锚点 #s${i}`);
}
if (!/id="s0"[\s\S]*id="s1"[\s\S]*id="s2"[\s\S]*id="s3"[\s\S]*id="s4"[\s\S]*id="s5"[\s\S]*id="s6"[\s\S]*id="s7"/.test(s)) {
  fail("章节锚点 #s0..#s7 顺序不连续");
}
ok("章节锚点 #s0..#s7 完整连续");

// ---- 3. 内嵌 DATA JSON 可解析 ----
const m = s.match(/const DATA = (\{.*?\});/s);
if (!m) {
  fail("未找到内嵌 const DATA = {...};");
} else {
  try {
    const data = JSON.parse(m[1]);
    for (const k of ["segments", "dit_block", "op_stats", "comm", "fusion", "mem"]) {
      if (!(k in data)) fail(`DATA 缺少字段 ${k}`);
    }
    ok("内嵌 DATA JSON 可解析且含关键字段");
  } catch (e) {
    fail("内嵌 DATA JSON 解析失败: " + e.message);
  }
}

// ---- 4. 关键 div 存在 ----
for (const id of ["at_hist", "ag_hist", "mem_timeline"]) {
  if (!s.includes('id="' + id + '"')) fail(`缺少图表容器 #${id}`);
}
ok("图表容器齐全");

// ---- 5. JS 语法 + mock-DOM 执行 ----
const jm = s.match(/<script>([\s\S]*)<\/script>/);
if (!jm) {
  fail("未找到 <script>");
} else {
  const js = jm[1];
  try {
    new Function(js);
    ok("JS 语法正确");
  } catch (e) {
    fail("JS 语法错误: " + e.message);
  }
  // mock DOM 执行
  const containers = {};
  function mockEl() {
    return {
      innerHTML: "", children: [], _text: "", style: {},
      set innerHTML(v) { this._html = v; },
      get innerHTML() { return this._html || ""; },
      set textContent(v) { this._text = v; },
      get textContent() { return this._text; },
      set cssText(v) { this._css = v; },
      setAttribute() {},
      appendChild(el) { this.children.push(el); return el; },
    };
  }
  const doc = {
    getElementById: (id) => containers[id] ? containers[id] : (containers[id] = mockEl()),
    createElementNS: () => mockEl(),
    createElement: () => mockEl(),
  };
  const vm = require("vm");
  const sandbox = { document: doc, console };
  vm.createContext(sandbox);
  try {
    vm.runInContext(js, sandbox);
    ok("JS mock-DOM 执行成功");
  } catch (e) {
    fail("JS mock-DOM 执行失败: " + e.message);
  }
}

// ---- 6. 数据口径检查（fusion gap = total_save；owner 过滤） ----
if (m) {
  try {
    const data = JSON.parse(m[1]);
    if (data.fusion && data.fusion.block_before_ms && data.fusion.block_after_ms && data.fusion.total_save_ms) {
      const gap = Math.abs((data.fusion.block_before_ms - data.fusion.block_after_ms) - data.fusion.total_save_ms);
      if (gap > 0.02) fail(`融合前后 gap 与 total_save 不符: gap=${gap}`);
    }
    if (data.op_stats && data.op_stats.length) {
      const vaeInTop = data.op_stats.filter(o => o.owner === "VAE").slice(0, 3).map(o => o.op);
      // Top 表在 HTML 里应不含 VAE 算子；此处只提示
      console.log("NOTE: op_stats VAE 样例（应移入第 5 章）:", vaeInTop.join(", "));
    }
    ok("数据口径检查通过");
  } catch (e) { /* 已在第 3 步报过 */ }
}

console.log(failed ? "\n校验失败，存在以上问题" : "\n全部校验通过");
process.exit(failed ? 1 : 0);
