#!/usr/bin/env python3
"""Self-Contained Multi-Model Halo Genetic Optimizer Dashboard.

Inspired by Auto-research-agent's desktop-style sidebar + main-column layout,
built with Python stdlib `http.server` and embedded dark-mode HTML/CSS/SVG/JS
(zero external CDN or JS dependencies).

Features:
  - Per-model track selector (`opt-gemma`, `opt-hf`, `opt-mistral`, `opt-inkling`,
    `opt-gpt-oss`, `opt-nemotron`, `opt-meta`) plus an All-Tracks overview.
  - Live Fitness & Speedup curve (SVG).
  - VRAM vs. Throughput Pareto scatter with frontier polyline (SVG).
  - Mutation Lineage DAG with highlighted winning ancestor path (SVG).
  - Winning Genome Diff Viewer (gene diffs, YAML overrides, env vars, compare.py CLI).
  - Interactive Candidate Leaderboard table (click any candidate to inspect its diff).
  - Live HTTP server (`--port 8765`) AND static single-file export (`--export-html`).
"""

from __future__ import annotations

import argparse
import functools
import http.server
import json
import sys
import tempfile
import threading
import urllib.request
from pathlib import Path
from typing import Any, Sequence

_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.opt_evo.evo_engine import run_multi_track_campaign  # noqa: E402
from scripts.opt_evo.genome import ALL_TRACKS  # noqa: E402


def _safe_json_for_script(obj: Any) -> str:
    """Serialize JSON safely for inline <script> embedding (escapes </script>)."""
    return json.dumps(obj, separators=(",", ":")).replace("</", "<\\/")


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Halo Opt-Evo — Portable Genetic Optimizer Dashboard</title>
<style>
  :root {
    --bg: #0b0e14;
    --sidebar: #10141d;
    --panel: #141925;
    --panel-2: #192030;
    --border: rgba(148, 163, 184, 0.14);
    --border-strong: rgba(148, 163, 184, 0.28);
    --ink: #e6edf7;
    --muted: #8b98b0;
    --accent: #6366f1;
    --cyan: #22d3ee;
    --green: #34d399;
    --amber: #fbbf24;
    --red: #f87171;
    --violet: #a78bfa;
    --mono: ui-monospace, SFMono-Regular, Menlo, Consolas, "Liberation Mono", monospace;
    --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  }
  * { box-sizing: border-box; }
  html, body { margin: 0; padding: 0; height: 100%; background: var(--bg); color: var(--ink); font-family: var(--sans); font-size: 13px; line-height: 1.45; -webkit-font-smoothing: antialiased; }
  .app { display: flex; height: 100vh; overflow: hidden; }
  /* Sidebar */
  .sidebar { width: 286px; flex: none; background: var(--sidebar); border-right: 1px solid var(--border); display: flex; flex-direction: column; overflow: hidden; }
  .brand { padding: 20px 18px 14px; border-bottom: 1px solid var(--border); }
  .brand-row { display: flex; align-items: center; gap: 10px; }
  .brand-mark { width: 26px; height: 26px; border-radius: 7px; background: linear-gradient(135deg, var(--accent), var(--cyan)); display: flex; align-items: center; justify-content: center; font-weight: 800; color: #0b0e14; font-size: 13px; }
  .brand-title { font-size: 15px; font-weight: 700; letter-spacing: -0.2px; }
  .brand-sub { font-size: 11px; color: var(--muted); margin-top: 3px; }
  .status-bar { display: flex; align-items: center; justify-content: space-between; padding: 10px 18px; border-bottom: 1px solid var(--border); font-size: 11px; color: var(--muted); }
  .pill { display: inline-flex; align-items: center; gap: 6px; padding: 3px 8px; border-radius: 999px; background: rgba(52, 211, 153, 0.12); color: var(--green); font-weight: 600; font-size: 11px; }
  .pill.static { background: rgba(99, 102, 241, 0.16); color: #a5b4fc; }
  .dot { width: 7px; height: 7px; border-radius: 50%; background: currentColor; }
  .side-section { padding: 12px 14px 6px; font-size: 10px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.08em; color: var(--muted); }
  .track-list { flex: 1; overflow-y: auto; padding: 4px 10px 14px; display: flex; flex-direction: column; gap: 4px; }
  .track-btn { width: 100%; text-align: left; border: 1px solid transparent; background: transparent; color: var(--ink); padding: 9px 11px; border-radius: 9px; cursor: pointer; display: flex; align-items: center; justify-content: space-between; gap: 8px; transition: background 0.14s ease, border-color 0.14s ease; }
  .track-btn:hover { background: rgba(255,255,255,0.04); }
  .track-btn.active { background: rgba(99, 102, 241, 0.16); border-color: rgba(99, 102, 241, 0.45); }
  .track-name { font-weight: 600; font-size: 12.5px; }
  .track-sub { font-size: 11px; color: var(--muted); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; max-width: 175px; }
  .speed-badge { font-family: var(--mono); font-size: 11.5px; font-weight: 700; padding: 2px 7px; border-radius: 6px; background: rgba(34, 211, 238, 0.12); color: var(--cyan); flex: none; }
  .side-footer { padding: 12px 16px; border-top: 1px solid var(--border); font-size: 11px; color: var(--muted); }
  /* Main Column */
  .main { flex: 1; min-width: 0; display: flex; flex-direction: column; overflow: hidden; }
  .topbar { padding: 14px 22px; border-bottom: 1px solid var(--border); display: flex; align-items: center; justify-content: space-between; gap: 14px; background: rgba(16, 20, 29, 0.72); }
  .topbar-left h1 { margin: 0; font-size: 16px; font-weight: 700; letter-spacing: -0.2px; }
  .topbar-meta { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 4px; font-size: 11.5px; color: var(--muted); }
  .chip { padding: 2px 8px; border-radius: 6px; background: var(--panel-2); border: 1px solid var(--border); font-family: var(--mono); font-size: 11px; color: var(--ink); }
  .topbar-actions { display: flex; align-items: center; gap: 8px; flex: none; }
  .btn { background: var(--panel-2); color: var(--ink); border: 1px solid var(--border-strong); padding: 6px 11px; border-radius: 7px; font-size: 12px; font-weight: 600; cursor: pointer; }
  .btn:hover { background: #232c42; }
  .content { flex: 1; overflow-y: auto; padding: 18px 22px 32px; display: flex; flex-direction: column; gap: 16px; }
  /* KPI Grid */
  .kpi-grid { display: grid; grid-template-columns: repeat(6, minmax(0, 1fr)); gap: 11px; }
  @media (max-width: 1280px) { .kpi-grid { grid-template-columns: repeat(3, minmax(0, 1fr)); } }
  .kpi { background: var(--panel); border: 1px solid var(--border); border-radius: 11px; padding: 12px 14px; }
  .kpi-label { font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.05em; }
  .kpi-val { font-family: var(--mono); font-size: 20px; font-weight: 700; margin-top: 4px; letter-spacing: -0.4px; }
  .kpi-sub { font-size: 11px; color: var(--muted); margin-top: 3px; }
  .kpi-val.cyan { color: var(--cyan); }
  .kpi-val.green { color: var(--green); }
  .kpi-val.amber { color: var(--amber); }
  /* Panels & Charts */
  .grid-2 { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 14px; }
  @media (max-width: 1120px) { .grid-2 { grid-template-columns: 1fr; } }
  .panel { background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 14px 16px; display: flex; flex-direction: column; min-width: 0; }
  .panel-head { display: flex; align-items: center; justify-content: space-between; gap: 8px; margin-bottom: 10px; }
  .panel-title { font-size: 13.5px; font-weight: 700; }
  .panel-sub { font-size: 11px; color: var(--muted); }
  .legend { display: flex; gap: 12px; font-size: 11px; color: var(--muted); }
  .legend-item { display: inline-flex; align-items: center; gap: 5px; }
  .swatch { width: 10px; height: 3px; border-radius: 2px; display: inline-block; }
  svg.chart { width: 100%; height: 245px; display: block; }
  svg.dag { width: 100%; height: 270px; display: block; }
  /* Diff & Code */
  .diff-table, .lb-table { width: 100%; border-collapse: collapse; font-size: 12px; }
  .diff-table th, .diff-table td, .lb-table th, .lb-table td { text-align: left; padding: 7px 8px; border-bottom: 1px solid var(--border); }
  .diff-table th, .lb-table th { font-size: 10.5px; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted); font-weight: 700; }
  .lb-table tbody tr { cursor: pointer; transition: background 0.12s ease; }
  .lb-table tbody tr:hover { background: rgba(255,255,255,0.035); }
  .lb-table tbody tr.selected { background: rgba(99, 102, 241, 0.16); }
  .mono { font-family: var(--mono); }
  .old-val { color: var(--red); background: rgba(248, 113, 113, 0.12); padding: 1px 5px; border-radius: 4px; font-family: var(--mono); font-size: 11px; }
  .new-val { color: var(--green); background: rgba(52, 211, 153, 0.14); padding: 1px 5px; border-radius: 4px; font-family: var(--mono); font-size: 11px; }
  .tag { display: inline-block; padding: 1px 6px; border-radius: 5px; font-size: 10.5px; font-weight: 700; font-family: var(--mono); }
  .tag.leader { background: rgba(251, 191, 36, 0.18); color: var(--amber); }
  .tag.pareto { background: rgba(52, 211, 153, 0.15); color: var(--green); }
  .tag.oom { background: rgba(248, 113, 113, 0.16); color: var(--red); }
  .tag.grp { background: rgba(167, 139, 250, 0.15); color: var(--violet); }
  .codebox { background: #0a0d12; border: 1px solid var(--border); border-radius: 8px; padding: 9px 11px; font-family: var(--mono); font-size: 11px; color: #cbd5e1; overflow-x: auto; white-space: pre-wrap; word-break: break-all; margin-top: 8px; }
  .tabs { display: flex; gap: 6px; margin-bottom: 8px; }
  .tab { padding: 4px 9px; border-radius: 6px; background: var(--panel-2); color: var(--muted); border: 1px solid var(--border); font-size: 11px; font-weight: 600; cursor: pointer; }
  .tab.active { color: var(--ink); border-color: var(--accent); background: rgba(99, 102, 241, 0.18); }
</style>
</head>
<body>
<div class="app">
  <aside class="sidebar">
    <div class="brand">
      <div class="brand-row">
        <div class="brand-mark">HO</div>
        <div>
          <div class="brand-title">Halo Opt-Evo</div>
          <div class="brand-sub">Portable Genetic Optimizer</div>
        </div>
      </div>
    </div>
    <div class="status-bar">
      <span id="mode-pill" class="pill"><span class="dot"></span><span id="mode-label">Live</span></span>
      <span id="ref-count" class="mono">55 rows</span>
    </div>
    <div class="side-section">Model Optimization Tracks</div>
    <div id="track-list" class="track-list"></div>
    <div class="side-footer">
      <div>Harness: <span class="mono">compare.py</span></div>
      <div id="eval-footer">Evaluator: —</div>
    </div>
  </aside>

  <main class="main">
    <header class="topbar">
      <div class="topbar-left">
        <h1 id="view-title">Loading…</h1>
        <div id="view-meta" class="topbar-meta"></div>
      </div>
      <div class="topbar-actions">
        <button id="refresh-btn" class="btn" title="Reload /api/state">Refresh</button>
        <button id="download-btn" class="btn" title="Download DASHBOARD.json">Export JSON</button>
      </div>
    </header>
    <div id="content" class="content"></div>
  </main>
</div>

<script>
const EMBEDDED_STATE = __EMBEDDED_STATE__;
const IS_STATIC = __IS_STATIC__;

let STATE = EMBEDDED_STATE;
let SELECTED_TRACK = (STATE && STATE.track_order && STATE.track_order[0]) || "overview";
let SELECTED_CANDIDATE_ID = null;
let DIFF_TAB = "genes";

function esc(s) {
  return String(s == null ? "" : s)
    .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
}

function fmt(n, d = 2) {
  return (typeof n === "number" && isFinite(n)) ? n.toFixed(d) : "—";
}

function renderSidebar() {
  const pill = document.getElementById("mode-pill");
  const modeLabel = document.getElementById("mode-label");
  if (IS_STATIC) {
    pill.classList.add("static");
    modeLabel.textContent = "Static HTML";
    document.getElementById("refresh-btn").style.display = "none";
  } else {
    pill.classList.remove("static");
    modeLabel.textContent = "Live Server";
  }
  const totalRows = (STATE.reference_matrix && STATE.reference_matrix.total_rows) || 55;
  document.getElementById("ref-count").textContent = `${totalRows} ref rows`;
  document.getElementById("eval-footer").textContent = `Evaluator: ${STATE.evaluator || "offline_sim"}`;

  const list = document.getElementById("track-list");
  list.innerHTML = "";

  // All-tracks overview button
  const ov = document.createElement("button");
  ov.className = "track-btn" + (SELECTED_TRACK === "overview" ? " active" : "");
  ov.innerHTML = `
    <div>
      <div class="track-name">All Tracks Overview</div>
      <div class="track-sub">${(STATE.track_order || []).length} Halo model tracks</div>
    </div>
    <span class="speed-badge">ALL</span>
  `;
  ov.onclick = () => { SELECTED_TRACK = "overview"; SELECTED_CANDIDATE_ID = null; render(); };
  list.appendChild(ov);

  for (const tid of (STATE.track_order || [])) {
    const tp = STATE.tracks[tid];
    if (!tp) continue;
    const spd = tp.leader && tp.leader.metrics ? tp.leader.metrics.speedup_x : 1.0;
    const btn = document.createElement("button");
    btn.className = "track-btn" + (SELECTED_TRACK === tid ? " active" : "");
    btn.innerHTML = `
      <div>
        <div class="track-name">${esc(tid)}</div>
        <div class="track-sub">${esc(tp.display_name)}</div>
      </div>
      <span class="speed-badge">${fmt(spd, 2)}x</span>
    `;
    btn.onclick = () => { SELECTED_TRACK = tid; SELECTED_CANDIDATE_ID = null; render(); };
    list.appendChild(btn);
  }
}

function renderFitnessSvg(tp) {
  const gens = tp.generations || [];
  if (!gens.length) return `<div class="panel-sub">No generations recorded.</div>`;
  const W = 540, H = 235, padL = 46, padR = 16, padT = 18, padB = 30;
  const xs = gens.map(g => g.generation);
  const vals = gens.flatMap(g => [g.incumbent_speedup_x, g.gen_best_speedup_x, g.mean_speedup_x, 1.0]);
  const minY = Math.max(0.5, Math.min(...vals) - 0.08);
  const maxY = Math.max(...vals) + 0.08;
  const xOf = g => padL + (xs.length === 1 ? 0.5 : (g - xs[0]) / Math.max(1, xs[xs.length - 1] - xs[0])) * (W - padL - padR);
  const yOf = v => padT + (1 - (v - minY) / Math.max(0.01, maxY - minY)) * (H - padT - padB);

  const poly = key => gens.map(g => `${xOf(g.generation).toFixed(1)},${yOf(g[key]).toFixed(1)}`).join(" ");
  let grid = "";
  for (let i = 0; i <= 4; i++) {
    const v = minY + (i / 4) * (maxY - minY);
    const y = yOf(v);
    grid += `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="rgba(148,163,184,0.12)" />`;
    grid += `<text x="${padL - 7}" y="${y + 4}" text-anchor="end" fill="#8b98b0" font-size="10" font-family="monospace">${v.toFixed(2)}x</text>`;
  }
  const baseY = yOf(1.0);
  let xLabels = gens.map(g => `<text x="${xOf(g.generation)}" y="${H - 9}" text-anchor="middle" fill="#8b98b0" font-size="10" font-family="monospace">G${g.generation}</text>`).join("");
  let dots = gens.map(g => `
    <circle cx="${xOf(g.generation)}" cy="${yOf(g.incumbent_speedup_x)}" r="4" fill="#22d3ee" stroke="#0b0e14" stroke-width="1.5">
      <title>Gen ${g.generation}: Incumbent ${g.incumbent_id} (${g.incumbent_speedup_x.toFixed(3)}x, ${g.incumbent_step_time_ms} ms)</title>
    </circle>
  `).join("");

  return `
    <svg class="chart" viewBox="0 0 ${W} ${H}">
      ${grid}
      <line x1="${padL}" y1="${baseY}" x2="${W - padR}" y2="${baseY}" stroke="rgba(248,113,113,0.45)" stroke-dasharray="4 4" />
      <polyline fill="none" stroke="#a78bfa" stroke-width="1.7" opacity="0.8" points="${poly("mean_speedup_x")}" />
      <polyline fill="none" stroke="#6366f1" stroke-width="1.8" stroke-dasharray="5 3" points="${poly("gen_best_speedup_x")}" />
      <polyline fill="none" stroke="#22d3ee" stroke-width="2.6" points="${poly("incumbent_speedup_x")}" />
      ${dots}
      ${xLabels}
    </svg>
  `;
}

function renderParetoSvg(tp) {
  const cands = tp.candidates || [];
  const valid = cands.filter(c => c.metrics && c.metrics.valid);
  if (!valid.length) return `<div class="panel-sub">No valid candidates.</div>`;
  const W = 540, H = 235, padL = 52, padR = 18, padT = 18, padB = 30;
  const vrams = cands.map(c => c.metrics.peak_vram_gb).filter(v => v > 0);
  const tpsList = valid.map(c => c.metrics.tokens_per_sec);
  const minX = Math.max(0, Math.min(...vrams) * 0.9);
  const maxX = Math.max(...vrams, tp.vram_budget_gb * 0.65) * 1.06;
  const minY = Math.min(...tpsList) * 0.92;
  const maxY = Math.max(...tpsList) * 1.06;
  const xOf = v => padL + ((v - minX) / Math.max(1, maxX - minX)) * (W - padL - padR);
  const yOf = t => padT + (1 - (t - minY) / Math.max(1, maxY - minY)) * (H - padT - padB);

  const pareto = valid.filter(c => c.is_pareto).sort((a, b) => a.metrics.peak_vram_gb - b.metrics.peak_vram_gb);
  const frontierPts = pareto.map(c => `${xOf(c.metrics.peak_vram_gb).toFixed(1)},${yOf(c.metrics.tokens_per_sec).toFixed(1)}`).join(" ");

  let grid = "";
  for (let i = 0; i <= 4; i++) {
    const t = minY + (i / 4) * (maxY - minY);
    const y = yOf(t);
    grid += `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="rgba(148,163,184,0.12)" />`;
    grid += `<text x="${padL - 7}" y="${y + 4}" text-anchor="end" fill="#8b98b0" font-size="10" font-family="monospace">${(t/1000).toFixed(1)}k</text>`;
  }
  for (let i = 0; i <= 4; i++) {
    const v = minX + (i / 4) * (maxX - minX);
    const x = xOf(v);
    grid += `<text x="${x}" y="${H - 9}" text-anchor="middle" fill="#8b98b0" font-size="10" font-family="monospace">${v.toFixed(0)}GB</text>`;
  }

  const leaderId = tp.leader.genome.genome_id;
  const dots = cands.map(c => {
    const m = c.metrics;
    const x = xOf(m.peak_vram_gb);
    const y = m.valid ? yOf(m.tokens_per_sec) : H - padB - 6;
    const isLeader = c.genome.genome_id === leaderId;
    const isSel = c.genome.genome_id === SELECTED_CANDIDATE_ID;
    const fill = !m.valid ? "#f87171" : isLeader ? "#fbbf24" : c.is_pareto ? "#34d399" : "#6366f1";
    const r = isLeader ? 6.5 : isSel ? 6 : c.is_pareto ? 4.8 : 3.6;
    return `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="${r}" fill="${fill}" stroke="${isSel ? "#ffffff" : "#0b0e14"}" stroke-width="${isSel ? 2 : 1.2}" style="cursor:pointer" data-cid="${esc(c.genome.genome_id)}">
      <title>${esc(c.genome.genome_id)} | ${m.speedup_x.toFixed(2)}x | ${m.tokens_per_sec.toFixed(0)} tok/s | ${m.peak_vram_gb.toFixed(1)} GB VRAM</title>
    </circle>`;
  }).join("");

  return `
    <svg class="chart" id="pareto-svg" viewBox="0 0 ${W} ${H}">
      ${grid}
      <polyline fill="none" stroke="#34d399" stroke-width="2" stroke-dasharray="4 3" points="${frontierPts}" />
      ${dots}
      <text x="${W - padR}" y="${H - 20}" text-anchor="end" fill="#8b98b0" font-size="10">Peak VRAM (lower is better) →</text>
    </svg>
  `;
}

function renderLineageDag(tp) {
  const dag = tp.lineage || { nodes: [], edges: [], winning_path: [] };
  const nodes = dag.nodes || [];
  if (!nodes.length) return `<div class="panel-sub">No lineage nodes.</div>`;
  const byGen = new Map();
  for (const n of nodes) {
    if (!byGen.has(n.generation)) byGen.set(n.generation, []);
    byGen.get(n.generation).push(n);
  }
  const gens = Array.from(byGen.keys()).sort((a, b) => a - b);
  const W = 540, H = 265, padX = 44, padY = 26;
  const pos = new Map();
  for (let gi = 0; gi < gens.length; gi++) {
    const col = byGen.get(gens[gi]);
    const x = padX + (gens.length === 1 ? 0.5 : gi / Math.max(1, gens.length - 1)) * (W - 2 * padX);
    for (let i = 0; i < col.length; i++) {
      const y = padY + ((i + 0.5) / Math.max(1, col.length)) * (H - 2 * padY);
      pos.set(col[i].id, { x, y, node: col[i] });
    }
  }
  const winSet = new Set(dag.winning_path || []);
  const edgeSvg = (dag.edges || []).map(e => {
    const a = pos.get(e.source), b = pos.get(e.target);
    if (!a || !b) return "";
    const onWin = winSet.has(e.source) && winSet.has(e.target);
    const stroke = onWin ? "#22d3ee" : "rgba(148,163,184,0.22)";
    const sw = onWin ? 2.2 : 1.1;
    const mx = (a.x + b.x) / 2;
    return `<path d="M ${a.x} ${a.y} C ${mx} ${a.y}, ${mx} ${b.y}, ${b.x} ${b.y}" fill="none" stroke="${stroke}" stroke-width="${sw}" />`;
  }).join("");

  const nodeSvg = nodes.map(n => {
    const p = pos.get(n.id);
    const onWin = winSet.has(n.id);
    const isSel = n.id === SELECTED_CANDIDATE_ID;
    const fill = !n.valid ? "#f87171" : n.is_leader ? "#fbbf24" : onWin ? "#22d3ee" : n.is_pareto ? "#34d399" : "#475569";
    const r = n.is_leader ? 7 : onWin ? 5.5 : 4.2;
    return `<g style="cursor:pointer" data-cid="${esc(n.id)}">
      <circle cx="${p.x.toFixed(1)}" cy="${p.y.toFixed(1)}" r="${r}" fill="${fill}" stroke="${isSel ? "#ffffff" : "#0b0e14"}" stroke-width="${isSel ? 2 : 1.2}">
        <title>${esc(n.id)} (G${n.generation}, ${esc(n.mutation_op)}): ${n.speedup_x.toFixed(2)}x | ${esc(n.mutation_summary)}</title>
      </circle>
    </g>`;
  }).join("");

  const genLabels = gens.map((g, gi) => {
    const x = padX + (gens.length === 1 ? 0.5 : gi / Math.max(1, gens.length - 1)) * (W - 2 * padX);
    return `<text x="${x}" y="14" text-anchor="middle" fill="#8b98b0" font-size="10" font-family="monospace">Gen ${g}</text>`;
  }).join("");

  return `<svg class="dag" id="dag-svg" viewBox="0 0 ${W} ${H}">${genLabels}${edgeSvg}${nodeSvg}</svg>`;
}

function renderDiffPanel(tp) {
  const cands = tp.candidates || [];
  const cand = cands.find(c => c.genome.genome_id === SELECTED_CANDIDATE_ID) || tp.leader;
  const diffs = cand.diff_from_baseline || [];
  let body = "";

  if (DIFF_TAB === "genes") {
    if (!diffs.length) {
      body = `<div class="panel-sub">Identical to baseline reference config (0 gene changes).</div>`;
    } else {
      body = `<table class="diff-table">
        <thead><tr><th>Gene</th><th>Group</th><th>Baseline</th><th>Candidate</th></tr></thead>
        <tbody>
          ${diffs.map(d => `
            <tr>
              <td class="mono">${esc(d.gene)}</td>
              <td><span class="tag grp">${esc(d.group)}</span></td>
              <td><span class="old-val">${esc(JSON.stringify(d.baseline))}</span></td>
              <td><span class="new-val">${esc(JSON.stringify(d.candidate))}</span></td>
            </tr>
          `).join("")}
        </tbody>
      </table>`;
    }
  } else if (DIFF_TAB === "compare") {
    const envLines = Object.entries(cand.env_overrides || {}).map(([k, v]) => `${k}=${JSON.stringify(v)}`).join(" \\\n  ");
    const cmdLine = (cand.compare_cmd || []).join(" ");
    body = `<div class="panel-sub">Reproducible Halo reference command:</div>
      <div class="codebox">${esc(envLines ? envLines + " \\\n  " : "")}${esc(cmdLine)}</div>`;
  } else {
    body = `<div class="panel-sub">YAML Config Overrides for <span class="mono">${esc(tp.row_id)}</span>:</div>
      <div class="codebox">${esc(JSON.stringify(cand.config_overrides || {}, null, 2))}</div>`;
  }

  return `
    <div class="panel">
      <div class="panel-head">
        <div>
          <div class="panel-title">Genome Diff Viewer — <span class="mono">${esc(cand.genome.genome_id)}</span></div>
          <div class="panel-sub">${esc(cand.genome.mutation_op)} · ${esc(cand.genome.mutation_summary)}</div>
        </div>
        <span class="speed-badge">${fmt(cand.metrics.speedup_x, 2)}x</span>
      </div>
      <div class="tabs">
        <button class="tab ${DIFF_TAB === "genes" ? "active" : ""}" data-tab="genes">Gene Diff (${diffs.length})</button>
        <button class="tab ${DIFF_TAB === "compare" ? "active" : ""}" data-tab="compare">compare.py CLI</button>
        <button class="tab ${DIFF_TAB === "yaml" ? "active" : ""}" data-tab="yaml">YAML Overrides</button>
      </div>
      ${body}
    </div>
  `;
}

function renderOverview() {
  document.getElementById("view-title").textContent = "All Halo Optimization Tracks — Multi-Model Summary";
  document.getElementById("view-meta").innerHTML = `
    <span class="chip">${(STATE.track_order || []).length} tracks</span>
    <span class="chip">${(STATE.reference_matrix && STATE.reference_matrix.total_rows) || 55} reference rows</span>
    <span class="chip">evaluator: ${esc(STATE.evaluator)}</span>
  `;
  const rows = (STATE.track_order || []).map(tid => STATE.tracks[tid]).filter(Boolean);
  const avgSpd = rows.reduce((s, r) => s + r.leader.metrics.speedup_x, 0) / Math.max(1, rows.length);
  const maxTrack = rows.reduce((best, r) => r.leader.metrics.speedup_x > best.leader.metrics.speedup_x ? r : best, rows[0]);
  const totalEvals = rows.reduce((s, r) => s + r.candidates.length, 0);

  const W = 900, H = 210, padL = 110, padR = 55, padT = 18, padB = 20;
  const maxS = Math.max(1.2, ...rows.map(r => r.leader.metrics.speedup_x)) * 1.08;
  const barH = Math.min(22, (H - padT - padB) / Math.max(1, rows.length) - 6);
  const bars = rows.map((r, i) => {
    const y = padT + i * ((H - padT - padB) / Math.max(1, rows.length));
    const w = (r.leader.metrics.speedup_x / maxS) * (W - padL - padR);
    return `
      <text x="${padL - 10}" y="${y + barH * 0.72}" text-anchor="end" fill="#e6edf7" font-size="11.5" font-family="monospace">${esc(r.track_id)}</text>
      <rect x="${padL}" y="${y}" width="${w.toFixed(1)}" height="${barH}" rx="4" fill="#22d3ee" opacity="0.88" />
      <text x="${(padL + w + 8).toFixed(1)}" y="${y + barH * 0.72}" fill="#34d399" font-size="11.5" font-family="monospace" font-weight="700">${r.leader.metrics.speedup_x.toFixed(2)}x</text>
    `;
  }).join("");

  document.getElementById("content").innerHTML = `
    <div class="kpi-grid">
      <div class="kpi"><div class="kpi-label">Tracks Evolved</div><div class="kpi-val cyan">${rows.length}</div><div class="kpi-sub">All Halo model families</div></div>
      <div class="kpi"><div class="kpi-label">Mean Best Speedup</div><div class="kpi-val green">${fmt(avgSpd, 2)}x</div><div class="kpi-sub">Across primary rows</div></div>
      <div class="kpi"><div class="kpi-label">Top Track</div><div class="kpi-val amber">${esc(maxTrack.track_id)}</div><div class="kpi-sub">${fmt(maxTrack.leader.metrics.speedup_x, 2)}x speedup</div></div>
      <div class="kpi"><div class="kpi-label">Total Evaluations</div><div class="kpi-val">${totalEvals}</div><div class="kpi-sub">Genomes benchmarked</div></div>
      <div class="kpi"><div class="kpi-label">Pareto Frontiers</div><div class="kpi-val green">${rows.reduce((s, r) => s + r.pareto_ids.length, 0)}</div><div class="kpi-sub">Non-dominated configs</div></div>
      <div class="kpi"><div class="kpi-label">Ref Matrix</div><div class="kpi-val">${(STATE.reference_matrix && STATE.reference_matrix.total_rows) || 55}</div><div class="kpi-sub">compare.py rows</div></div>
    </div>
    <div class="panel">
      <div class="panel-head"><div class="panel-title">Best Speedup by Halo Model Track</div><div class="panel-sub">Click any row below to inspect its lineage & genome diff</div></div>
      <svg style="width:100%;height:215px" viewBox="0 0 ${W} ${H}">${bars}</svg>
    </div>
    <div class="panel">
      <div class="panel-head"><div class="panel-title">Track Matrix Leaderboard</div></div>
      <table class="lb-table">
        <thead><tr><th>Track</th><th>Model Family</th><th>Primary Row</th><th>GPUs</th><th>Base Step</th><th>Best Step</th><th>Speedup</th><th>Peak VRAM</th><th>Winning Patch / Op</th></tr></thead>
        <tbody>
          ${rows.map(r => `
            <tr data-track="${esc(r.track_id)}">
              <td class="mono" style="font-weight:700">${esc(r.track_id)}</td>
              <td>${esc(r.display_name)}</td>
              <td class="mono">${esc(r.row_id)}</td>
              <td class="mono">${r.default_gpus}</td>
              <td class="mono">${fmt(r.baseline.metrics.step_time_ms, 1)} ms</td>
              <td class="mono" style="color:var(--green)">${fmt(r.leader.metrics.step_time_ms, 1)} ms</td>
              <td class="mono" style="color:var(--cyan);font-weight:700">${fmt(r.leader.metrics.speedup_x, 2)}x</td>
              <td class="mono">${fmt(r.leader.metrics.peak_vram_gb, 1)} GB</td>
              <td class="mono">${esc((r.leader.genome.code_patches || []).join(",") || r.leader.genome.mutation_op)}</td>
            </tr>
          `).join("")}
        </tbody>
      </table>
    </div>
  `;
  document.querySelectorAll("tr[data-track]").forEach(tr => {
    tr.onclick = () => { SELECTED_TRACK = tr.dataset.track; SELECTED_CANDIDATE_ID = null; render(); };
  });
}

function renderTrack(tid) {
  const tp = STATE.tracks[tid];
  if (!tp) { renderOverview(); return; }
  if (!SELECTED_CANDIDATE_ID) SELECTED_CANDIDATE_ID = tp.leader.genome.genome_id;

  const base = tp.baseline.metrics;
  const best = tp.leader.metrics;

  document.getElementById("view-title").textContent = `${tp.track_id} — ${tp.display_name}`;
  document.getElementById("view-meta").innerHTML = `
    <span class="chip">row: ${esc(tp.row_id)}</span>
    <span class="chip">point: ${esc(tp.point)}</span>
    <span class="chip">GPUs: ${tp.default_gpus}x H200</span>
    <span class="chip">model: ${esc(tp.model_id)}</span>
  `;

  const ranked = [...(tp.candidates || [])].sort((a, b) => b.metrics.fitness - a.metrics.fitness);
  const leaderId = tp.leader.genome.genome_id;

  document.getElementById("content").innerHTML = `
    <div class="kpi-grid">
      <div class="kpi"><div class="kpi-label">Best Speedup</div><div class="kpi-val cyan">${fmt(best.speedup_x, 2)}x</div><div class="kpi-sub">vs 1.00x baseline</div></div>
      <div class="kpi"><div class="kpi-label">Best Step Time</div><div class="kpi-val green">${fmt(best.step_time_ms, 1)} ms</div><div class="kpi-sub">Base: ${fmt(base.step_time_ms, 1)} ms</div></div>
      <div class="kpi"><div class="kpi-label">Throughput</div><div class="kpi-val">${Math.round(best.tokens_per_sec).toLocaleString()}</div><div class="kpi-sub">tok/s (Base: ${Math.round(base.tokens_per_sec).toLocaleString()})</div></div>
      <div class="kpi"><div class="kpi-label">Peak VRAM</div><div class="kpi-val amber">${fmt(best.peak_vram_gb, 1)} GB</div><div class="kpi-sub">Budget: ${fmt(tp.vram_budget_gb, 0)} GB</div></div>
      <div class="kpi"><div class="kpi-label">Pareto Frontier</div><div class="kpi-val green">${(tp.pareto_ids || []).length}</div><div class="kpi-sub">Non-dominated genomes</div></div>
      <div class="kpi"><div class="kpi-label">Evaluations</div><div class="kpi-val">${(tp.candidates || []).length}</div><div class="kpi-sub">${(tp.generations || []).length} generations</div></div>
    </div>

    <div class="grid-2">
      <div class="panel">
        <div class="panel-head">
          <div><div class="panel-title">Fitness &amp; Speedup Curve</div><div class="panel-sub">Evolutionary progress across generations</div></div>
          <div class="legend">
            <span class="legend-item"><span class="swatch" style="background:#22d3ee"></span>Incumbent</span>
            <span class="legend-item"><span class="swatch" style="background:#6366f1"></span>Gen Best</span>
            <span class="legend-item"><span class="swatch" style="background:#a78bfa"></span>Pop Mean</span>
          </div>
        </div>
        ${renderFitnessSvg(tp)}
      </div>
      <div class="panel">
        <div class="panel-head">
          <div><div class="panel-title">VRAM vs. Throughput Pareto Frontier</div><div class="panel-sub">Click any point to inspect its genome diff</div></div>
          <div class="legend">
            <span class="legend-item"><span class="swatch" style="background:#fbbf24"></span>Leader</span>
            <span class="legend-item"><span class="swatch" style="background:#34d399"></span>Pareto</span>
            <span class="legend-item"><span class="swatch" style="background:#f87171"></span>OOM</span>
          </div>
        </div>
        ${renderParetoSvg(tp)}
      </div>
    </div>

    <div class="grid-2">
      <div class="panel">
        <div class="panel-head">
          <div><div class="panel-title">Mutation Lineage Tree (DAG)</div><div class="panel-sub">Winning ancestor lineage highlighted in cyan</div></div>
        </div>
        ${renderLineageDag(tp)}
      </div>
      ${renderDiffPanel(tp)}
    </div>

    <div class="panel">
      <div class="panel-head">
        <div><div class="panel-title">Candidate Population Leaderboard</div><div class="panel-sub">Click any row to load it in the Genome Diff Viewer</div></div>
      </div>
      <table class="lb-table">
        <thead><tr><th>Genome ID</th><th>Gen</th><th>Op</th><th>Speedup</th><th>Step Time</th><th>Throughput</th><th>Peak VRAM</th><th>Fitness</th><th>Tags</th></tr></thead>
        <tbody>
          ${ranked.map(c => {
            const id = c.genome.genome_id;
            const m = c.metrics;
            const tags = [];
            if (id === leaderId) tags.push('<span class="tag leader">LEADER</span>');
            if (c.is_pareto) tags.push('<span class="tag pareto">PARETO</span>');
            if (!m.valid) tags.push('<span class="tag oom">OOM</span>');
            return `<tr class="${id === SELECTED_CANDIDATE_ID ? "selected" : ""}" data-cid="${esc(id)}">
              <td class="mono">${esc(id)}</td>
              <td class="mono">G${c.genome.generation}</td>
              <td class="mono">${esc(c.genome.mutation_op)}</td>
              <td class="mono" style="color:var(--cyan);font-weight:700">${fmt(m.speedup_x, 2)}x</td>
              <td class="mono">${fmt(m.step_time_ms, 1)} ms</td>
              <td class="mono">${Math.round(m.tokens_per_sec).toLocaleString()}</td>
              <td class="mono">${fmt(m.peak_vram_gb, 1)} GB</td>
              <td class="mono">${m.valid ? fmt(m.fitness, 4) : "—"}</td>
              <td>${tags.join(" ")}</td>
            </tr>`;
          }).join("")}
        </tbody>
      </table>
    </div>
  `;

  document.querySelectorAll("[data-cid]").forEach(el => {
    el.onclick = () => { SELECTED_CANDIDATE_ID = el.getAttribute("data-cid"); render(); };
  });
  document.querySelectorAll(".tab[data-tab]").forEach(el => {
    el.onclick = () => { DIFF_TAB = el.getAttribute("data-tab"); render(); };
  });
}

function render() {
  renderSidebar();
  if (SELECTED_TRACK === "overview") renderOverview();
  else renderTrack(SELECTED_TRACK);
}

async function refreshLive() {
  if (IS_STATIC) return;
  try {
    const resp = await fetch("/api/state", { cache: "no-store" });
    if (resp.ok) {
      STATE = await resp.json();
      render();
    }
  } catch (_) {}
}

document.getElementById("refresh-btn").onclick = refreshLive;
document.getElementById("download-btn").onclick = () => {
  const blob = new Blob([JSON.stringify(STATE, null, 2)], { type: "application/json" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "halo_opt_evo_dashboard.json";
  a.click();
};

render();
if (!IS_STATIC) {
  setInterval(refreshLive, 5000);
}
</script>
</body>
</html>
"""


def render_dashboard_html(state: dict[str, Any], is_static: bool = True) -> str:
    """Render the complete self-contained HTML dashboard for ``state``."""
    return (
        HTML_TEMPLATE.replace("__EMBEDDED_STATE__", _safe_json_for_script(state))
        .replace("__IS_STATIC__", "true" if is_static else "false")
    )


def export_static_html(state: dict[str, Any], output_html: Path) -> Path:
    """Write a standalone static HTML dashboard file."""
    output_html = Path(output_html)
    output_html.parent.mkdir(parents=True, exist_ok=True)
    output_html.write_text(render_dashboard_html(state, is_static=True), encoding="utf-8")
    return output_html


def _load_state_from_path(data_path: Path) -> dict[str, Any]:
    if data_path.is_dir():
        data_path = data_path / "DASHBOARD.json"
    if not data_path.is_file():
        raise FileNotFoundError(f"Dashboard state not found at {data_path}")
    return json.loads(data_path.read_text(encoding="utf-8"))


class _DashboardHandler(http.server.BaseHTTPRequestHandler):
    def __init__(self, *args: Any, data_path: Path, **kwargs: Any) -> None:
        self.data_path = data_path
        super().__init__(*args, **kwargs)

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _send(self, code: int, content_type: str, body: bytes) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path == "/api/health":
            self._send(200, "application/json; charset=utf-8", b'{"status":"ok"}')
            return
        if path == "/api/state":
            try:
                state = _load_state_from_path(self.data_path)
                self._send(200, "application/json; charset=utf-8", json.dumps(state).encode("utf-8"))
            except Exception as exc:  # noqa: BLE001
                self._send(500, "application/json; charset=utf-8", json.dumps({"error": str(exc)}).encode("utf-8"))
            return
        if path in ("/", "/index.html"):
            try:
                state = _load_state_from_path(self.data_path)
                html = render_dashboard_html(state, is_static=False)
                self._send(200, "text/html; charset=utf-8", html.encode("utf-8"))
            except Exception as exc:  # noqa: BLE001
                self._send(500, "text/plain; charset=utf-8", f"Error loading dashboard: {exc}".encode("utf-8"))
            return
        self._send(404, "text/plain; charset=utf-8", b"Not Found")


def create_server(data_path: Path, host: str = "127.0.0.1", port: int = 8765) -> http.server.ThreadingHTTPServer:
    handler = functools.partial(_DashboardHandler, data_path=Path(data_path))
    return http.server.ThreadingHTTPServer((host, port), handler)


def _self_test() -> int:
    print("[opt_evo] Running dashboard.py --self-test (static HTML export + live HTTP server)...")
    with tempfile.TemporaryDirectory(prefix="halo_opt_evo_dash_") as tmp:
        out_dir = Path(tmp)
        state = run_multi_track_campaign(
            tracks=ALL_TRACKS,
            output_dir=out_dir,
            generations=3,
            population_size=5,
            seed=7,
            evaluator_kind="offline",
        )
        dash_json = out_dir / "DASHBOARD.json"
        html_path = out_dir / "dashboard.html"
        export_static_html(state, html_path)
        html_text = html_path.read_text(encoding="utf-8")
        assert "Halo Opt-Evo" in html_text, "Missing title in exported HTML"
        for tid in ALL_TRACKS:
            assert tid in html_text, f"Track {tid} missing from exported HTML"
        assert "IS_STATIC = true;" in html_text, "Static flag missing in exported HTML"

        # Start live HTTP server on ephemeral port 0 and test /, /api/state, /api/health
        server = create_server(dash_json, host="127.0.0.1", port=0)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=5) as r:
                assert r.status == 200 and json.loads(r.read())["status"] == "ok"
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/state", timeout=5) as r:
                assert r.status == 200
                live_state = json.loads(r.read())
                assert len(live_state["tracks"]) == len(ALL_TRACKS)
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5) as r:
                assert r.status == 200
                live_html = r.read().decode("utf-8")
                assert "IS_STATIC = false;" in live_html
        finally:
            server.shutdown()
            server.server_close()

        print(f"  [PASS] Static HTML export verified ({len(html_text):,} bytes, all {len(ALL_TRACKS)} tracks embedded).")
        print(f"  [PASS] Live HTTP server verified (/, /api/state, /api/health on 127.0.0.1:{port}).")
        print("[opt_evo] dashboard.py --self-test PASSED.")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Halo Opt-Evo Interactive Multi-Model Dashboard")
    parser.add_argument("--self-test", action="store_true", help="Run end-to-end dashboard self-test")
    parser.add_argument(
        "--data",
        default=str(_REPO_ROOT / "opt_evo_runs" / "latest" / "DASHBOARD.json"),
        help="Path to DASHBOARD.json (or its parent directory)",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host for live server")
    parser.add_argument("--port", type=int, default=8765, help="Bind port for live server")
    parser.add_argument("--export-html", default="", help="Export standalone static HTML to this path and exit")
    parser.add_argument(
        "--generate-demo",
        action="store_true",
        help="If --data does not exist, run a quick offline multi-track campaign to populate it",
    )
    args = parser.parse_args(argv)

    if args.self_test:
        return _self_test()

    data_path = Path(args.data)
    if args.generate_demo and not (data_path.is_file() or (data_path.is_dir() and (data_path / "DASHBOARD.json").is_file())):
        out_dir = data_path.parent if data_path.suffix == ".json" else data_path
        print(f"[opt_evo] Generating demo campaign in {out_dir}...")
        run_multi_track_campaign(tracks=ALL_TRACKS, output_dir=out_dir, generations=5, population_size=8)

    state = _load_state_from_path(data_path)
    if args.export_html:
        out_html = export_static_html(state, Path(args.export_html))
        print(f"[opt_evo] Exported standalone static dashboard to {out_html}")
        return 0

    server = create_server(data_path, host=args.host, port=args.port)
    print(f"[opt_evo] Serving Halo Opt-Evo Dashboard at http://{args.host}:{args.port}/ (data: {data_path})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[opt_evo] Dashboard stopped.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
