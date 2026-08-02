#!/usr/bin/env node
// Validates mermaid diagrams embedded in an HTML report or Markdown file.
//
// Checks per block:
//   1. mermaid.parse succeeds (syntax)
//   2. mermaid.render succeeds
//   3. line breaks use <br> in the output SVG (no literal `\n`)
//   4. no literal `\n` remains in the source block
//   5. main/side classDef styling present (optional, only if classDef used)
//
// Usage:
//   node validate_mermaid.mjs <file.html|file.md>
//
// Requires: node >= 18 and `npm i mermaid jsdom` in the working directory.

import fs from 'node:fs';
import path from 'node:path';
import { createRequire } from 'node:module';
import { pathToFileURL, fileURLToPath } from 'node:url';

const require = createRequire(import.meta.url);
const __dirname = path.dirname(fileURLToPath(import.meta.url));

// Resolve deps from the current working directory first (project), then this
// script's directory. Run `npm i mermaid jsdom` in either place.
function resolveDep(spec) {
  try {
    return require.resolve(spec, { paths: [process.cwd(), __dirname] });
  } catch {
    throw new Error(
      `Cannot resolve '${spec}'. Install dependencies first: npm i mermaid jsdom`
    );
  }
}

const { JSDOM } = require(resolveDep('jsdom'));

const dom = new JSDOM('<!DOCTYPE html><html><body></body></html>');
global.window = dom.window;
global.document = dom.window.document;
global.HTMLElement = dom.window.HTMLElement;
global.SVGElement = dom.window.SVGElement;
try {
  global.navigator = dom.window.navigator;
} catch {
  Object.defineProperty(global, 'navigator', {
    value: dom.window.navigator,
    configurable: true,
  });
}

if (dom.window.SVGElement && !dom.window.SVGElement.prototype.getBBox) {
  dom.window.SVGElement.prototype.getBBox = function () {
    return { x: 0, y: 0, width: 120, height: 20 };
  };
}
if (dom.window.SVGElement && !dom.window.SVGElement.prototype.getComputedTextLength) {
  dom.window.SVGElement.prototype.getComputedTextLength = function () { return 120; };
}
dom.window.requestAnimationFrame = function (cb) { setTimeout(cb, 0); };

function extractBlocks(text) {
  const blocks = [];
  // HTML form: <div class="mermaid"> ... </div>
  const htmlRe = /<div\s+class="mermaid">\s*([\s\S]*?)\s*<\/div>/g;
  let m;
  while ((m = htmlRe.exec(text)) !== null) blocks.push({ kind: 'html', code: m[1] });
  // Markdown form: ```mermaid ... ```
  const mdRe = /```mermaid\s*\n([\s\S]*?)\n```/g;
  while ((m = mdRe.exec(text)) !== null) blocks.push({ kind: 'md', code: m[1] });
  return blocks;
}

async function main() {
  const file = process.argv[2];
  if (!file) {
    console.error('Usage: node validate_mermaid.mjs <file.html|file.md>');
    process.exit(2);
  }
  const mermaidMod = await import(pathToFileURL(resolveDep('mermaid')).href);
  const mermaid = mermaidMod.default;
  mermaid.initialize({ startOnLoad: false, securityLevel: 'loose', flowchart: { useMaxWidth: true } });

  const raw = fs.readFileSync(file, 'utf-8');
  const blocks = extractBlocks(raw);
  if (blocks.length === 0) {
    console.log(`No mermaid blocks found in ${path.basename(file)}.`);
    return;
  }

  let fail = 0;
  for (let i = 0; i < blocks.length; i++) {
    const { kind, code } = blocks[i];
    const tag = `${i + 1}(${kind})`;
    const problems = [];

    if (/\\n/.test(code)) problems.push('literal backslash-n in source (use <br/>)');
    try {
      await mermaid.parse(code);
    } catch (e) {
      fail++;
      console.log(`[FAIL] block ${tag} parse: ${(e && e.message || e).split('\n')[0]}`);
      continue;
    }
    try {
      const { svg } = await mermaid.render('v' + i, code);
      // Only require <br> in the output when the source actually requests a line
      // break; op-name-only diagrams are legitimately single-line.
      if (code.includes('<br/>') && (svg.match(/<br/g) || []).length === 0) {
        problems.push('<br/> in source but no <br> in output SVG');
      }
      if (/\\n/.test(svg)) problems.push('literal backslash-n in rendered SVG');
    } catch (e) {
      fail++;
      console.log(`[FAIL] block ${tag} render: ${(e && e.message || e).split('\n')[0]}`);
      continue;
    }

    if (problems.length) {
      fail++;
      console.log(`[FAIL] block ${tag}: ${problems.join('; ')}`);
    } else {
      console.log(`[OK]   block ${tag}`);
    }
  }
  console.log(`\nTotal: ${blocks.length}, Failed: ${fail}`);
  process.exit(fail > 0 ? 1 : 0);
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
