#!/usr/bin/env node
// Convention checker for architecture diagrams in an HTML report.
// Complements scripts/validate_mermaid.mjs (which checks syntax/rendering).
// Usage: node check_diagrams.mjs <report.html>
//
// Asserts:
//   1. mermaid blocks contain no Chinese, no literal `\n`, no dtype words.
//   2. every node label first line is a single English identifier (×N allowed).
//   3. named data edges (`name: ...`) carry [dims] notation; no dtype.
//   4. three-color classDef (core/key/aux) defined and core assigned.
//   5. a spec <table> follows every figure (mermaid + caption).

import fs from 'node:fs';

const file = process.argv[2];
if (!file) {
  console.error('Usage: node check_diagrams.mjs <report.html>');
  process.exit(2);
}
const raw = fs.readFileSync(file, 'utf-8');

const cjk = /[\u4e00-\u9fff]/;
const dtypeWord = /\b(bf16|bf32|fp16|fp32|int32|int64)\b/;
let fail = 0;
const fail_ = (msg) => { fail++; console.log('[FAIL] ' + msg); };

const blocks = [...raw.matchAll(/<div class="mermaid">\s*([\s\S]*?)\s*<\/div>/g)];
if (blocks.length === 0) {
  console.log('no mermaid blocks found.');
  process.exit(0);
}

const nodeLabelRe = /\b[A-Za-z_][A-Za-z0-9_]*\["([^"]*)"\]/g;
const edgeRe = /-->\|"?([^|"]*)"?\|/g;

blocks.forEach((b, i) => {
  const code = b[1];
  const tag = `block ${i + 1}`;

  if (cjk.test(code)) fail_(`${tag}: contains Chinese`);
  if (/\\n/.test(code)) fail_(`${tag}: literal backslash-n (use <br/>)`);
  if (dtypeWord.test(code)) fail_(`${tag}: dtype word in diagram (dtype goes to spec table)`);

  // node first-line = single identifier
  let m, badNodes = 0;
  while ((m = nodeLabelRe.exec(code)) !== null) {
    const label = m[1];
    const firstLine = label.split(/<br\/>|\n/)[0].trim();
    const ok = /^[A-Za-z_][A-Za-z0-9_.']*(\s*×\s*\d+)?$/.test(firstLine);
    if (!ok) { badNodes++; console.log(`[WARN] ${tag}: node first line not a single identifier: "${firstLine}"`); }
  }
  if (badNodes > 0) fail_(`${tag}: ${badNodes} node labels with multi-word/Chinese first line`);

  // named data edges must carry [dims]
  let em, badEdges = 0, edgeCount = 0;
  while ((em = edgeRe.exec(code)) !== null) {
    edgeCount++;
    const label = em[1];
    if (label.includes(':') && !/\[/.test(label)) badEdges++;
  }
  if (badEdges > 0) fail_(`${tag}: ${badEdges}/${edgeCount} named data edges lack [dims] notation`);

  // three-color classDef + at least one tier assignment
  if (!(/classDef core/.test(code) && /classDef key/.test(code) && /classDef aux/.test(code))) {
    fail_(`${tag}: missing core/key/aux classDef`);
  }
  if (!/class\s+[\w,\s]+(?:core|key|aux)\s*;/.test(code)) {
    fail_(`${tag}: no class tier assignment (core/key/aux)`);
  }
});

// per-figure spec table
const figRe = /<div class="mermaid">[\s\S]*?<\/div>\s*<div class="diag-cap">[\s\S]*?<\/div>/g;
let fig, figs = 0, missing = 0;
while ((fig = figRe.exec(raw)) !== null) {
  figs++;
  const window = raw.slice(fig.index, fig.index + fig[0].length + 5000);
  if (!/<table>/.test(window)) { missing++; fail_(`figure ${figs}: no spec <table> after it`); }
}

console.log(`\ncheck_diagrams: ${blocks.length} mermaid blocks, ${figs} figures, failures=${fail}`);
process.exit(fail > 0 ? 1 : 0);
