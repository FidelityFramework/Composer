// Locked Red-to-Green Server LSP Test Suite for BUG-076 (Windows + Linux cross-platform)
// Tests: trailing debounce, max-wait throttle, $/cancelRequest (-32800), didSave flush,
//        interactive query flush, didChangeWatchedFiles coalescing, & no stale diagnostics.
import { spawn } from "node:child_process";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { pathToFileURL } from "node:url";

const args = process.argv.slice(2);
let lspBin = process.platform === "win32"
  ? join(process.env.LOCALAPPDATA || "", "Clef", "bin", "clef-lsp.exe")
  : "clef-lsp";
let strict = false;
for (let i = 0; i < args.length; i++) {
  if (args[i] === "--lsp" && i + 1 < args.length) lspBin = args[++i];
  else if (args[i] === "--strict") strict = true;
}

const tmp = mkdtempSync(join(tmpdir(), "clef_bug076_"));
let passed = 0;
let failed = 0;

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

function encodeFrame(obj) {
  const body = Buffer.from(JSON.stringify(obj), "utf8");
  const hdr = Buffer.from(`Content-Length: ${body.length}\r\n\r\n`, "ascii");
  return Buffer.concat([hdr, body]);
}

function startSession(envOverrides = {}) {
  const proc = spawn(lspBin, [], {
    stdio: ["pipe", "pipe", "pipe"],
    env: { ...process.env, ...envOverrides },
  });
  let buf = Buffer.alloc(0);
  const queue = [];
  const waiters = [];

  function pushMsg(msg) {
    const item = { at: Date.now(), msg };
    if (waiters.length > 0) {
      const w = waiters[0];
      w.seen.push(item);
      if (w.pred(msg)) {
        waiters.shift();
        clearTimeout(w.timer);
        w.resolve({ matched: item, seen: w.seen });
      }
      return;
    }
    queue.push(item);
  }

  proc.stdout.on("data", (chunk) => {
    buf = Buffer.concat([buf, chunk]);
    while (true) {
      const idx = buf.indexOf("\r\n\r\n");
      if (idx < 0) break;
      const hdr = buf.subarray(0, idx).toString("ascii");
      const m = /Content-Length:\s*(\d+)/i.exec(hdr);
      if (!m) {
        buf = buf.subarray(idx + 4);
        continue;
      }
      const len = parseInt(m[1], 10);
      const end = idx + 4 + len;
      if (buf.length < end) break;
      const text = buf.subarray(idx + 4, end).toString("utf8");
      buf = buf.subarray(end);
      try {
        pushMsg(JSON.parse(text));
      } catch { /* ignore */ }
    }
  });

  const send = (obj) => proc.stdin.write(encodeFrame(obj));
  const sendBurst = (objs) => proc.stdin.write(Buffer.concat(objs.map(encodeFrame)));

  function waitFor(pred, timeoutMs = 4000) {
    const seen = [];
    while (queue.length > 0) {
      const item = queue.shift();
      seen.push(item);
      if (pred(item.msg)) return Promise.resolve({ matched: item, seen });
    }
    return new Promise((resolve) => {
      const w = {
        pred,
        seen,
        resolve,
        timer: setTimeout(() => {
          const idx = waiters.indexOf(w);
          if (idx >= 0) waiters.splice(idx, 1);
          resolve({ matched: null, seen });
        }, timeoutMs),
      };
      waiters.push(w);
    });
  }

  async function drain(ms = 0) {
    if (ms > 0) await sleep(ms);
    return queue.splice(0, queue.length);
  }

  async function init(filePath, docText) {
    const uri = pathToFileURL(filePath).toString();
    writeFileSync(filePath, docText, "utf8");
    send({ jsonrpc: "2.0", id: 1, method: "initialize", params: { rootUri: null, capabilities: {} } });
    const initRes = await waitFor((m) => m.id === 1, 5000);
    if (!initRes.matched) throw new Error("initialize timed out");
    send({ jsonrpc: "2.0", method: "initialized", params: {} });
    send({ jsonrpc: "2.0", method: "textDocument/didOpen", params: { textDocument: { uri, languageId: "clef", version: 1, text: docText } } });
    const openRes = await waitFor((m) => m.method === "clef/workspaceUpdated", 5000);
    if (!openRes.matched) throw new Error("didOpen workspaceUpdated timed out");
    return { uri, rev: openRes.matched.msg.params.revision };
  }

  async function stop() {
    try {
      send({ jsonrpc: "2.0", id: 9999, method: "shutdown", params: {} });
      await waitFor((m) => m.id === 9999, 1500);
      send({ jsonrpc: "2.0", method: "exit", params: {} });
    } catch { /* ignore */ }
    await new Promise((r) => {
      const t = setTimeout(() => { proc.kill(); r(); }, 1000);
      proc.once("exit", () => { clearTimeout(t); r(); });
    });
  }

  return { send, sendBurst, waitFor, drain, init, stop };
}

async function runTest(name, fn) {
  try {
    const err = await fn();
    if (!err) {
      console.log(`  [PASS] ${name}`);
      passed++;
    } else {
      console.log(`  [FAIL] ${name} :: ${err}`);
      failed++;
    }
  } catch (e) {
    console.log(`  [FAIL] ${name} :: EXCEPTION ${e.message}`);
    failed++;
  }
}

console.log(`=== BUG-076 Server LSP R2G Suite using ${lspBin} ===`);

// 1. Trailing debounce coalesces spaced edits into 1 analysis
await runTest("BUG076a_ServerDebounceWindow", async () => {
  const s = startSession({ CLEF_LSP_DEBOUNCE_MS: "140", CLEF_LSP_THROTTLE_MS: "800" });
  try {
    const info = await s.init(join(tmp, "deb.clef"), "module Deb\nlet f (x: int) : int = x + 1\n");
    await s.drain(20);
    for (let v = 2; v <= 6; v++) {
      s.send({
        jsonrpc: "2.0",
        method: "textDocument/didChange",
        params: { textDocument: { uri: info.uri, version: v }, contentChanges: [{ text: `module Deb\nlet f (x: int) : int = x + ${v}\n` }] },
      });
      if (v < 6) await sleep(30);
    }
    const w = await s.waitFor((m) => m.method === "clef/workspaceUpdated", 3000);
    if (!w.matched) return "Timed out waiting for debounced workspaceUpdated";
    const extra = await s.drain(220);
    const upds = [...w.seen, ...extra].filter((x) => x.msg.method === "clef/workspaceUpdated");
    if (upds.length !== 1) return `Expected 5 spaced edits (30ms apart under 140ms debounce) to coalesce into 1 workspaceUpdated, got ${upds.length}`;
    if (upds[0].msg.params.revision !== info.rev + 5) return `Expected final revision ${info.rev + 5}, got ${upds[0].msg.params.revision}`;
    return "";
  } finally { await s.stop(); }
});

// 2. Max-wait throttle cap fires periodically during continuous typing
await runTest("BUG076b_ServerMaxWaitThrottle", async () => {
  const s = startSession({ CLEF_LSP_DEBOUNCE_MS: "140", CLEF_LSP_THROTTLE_MS: "200" });
  try {
    const info = await s.init(join(tmp, "thr.clef"), "module Thr\nlet g (x: int) : int = x + 1\n");
    await s.drain(20);
    let midCount = 0;
    for (let v = 2; v <= 12; v++) {
      s.send({
        jsonrpc: "2.0",
        method: "textDocument/didChange",
        params: { textDocument: { uri: info.uri, version: v }, contentChanges: [{ text: `module Thr\nlet g (x: int) : int = x + ${v}\n` }] },
      });
      await sleep(45);
      const mid = await s.drain(0);
      midCount += mid.filter((x) => x.msg.method === "clef/workspaceUpdated").length;
    }
    const tail = await s.waitFor((m) => m.method === "clef/workspaceUpdated", 3000);
    const more = await s.drain(220);
    const totalUpd = midCount + [...tail.seen, ...more].filter((x) => x.msg.method === "clef/workspaceUpdated").length;
    if (midCount < 1) return `Expected max-wait throttle (200ms) to emit >=1 intermediate workspaceUpdated during 500ms typing, got midCount=${midCount}`;
    if (totalUpd >= 9) return `Throttle/debounce failed to coalesce continuous typing: got ${totalUpd} updates for 11 edits`;
    return "";
  } finally { await s.stop(); }
});

// 3. $/cancelRequest cancels queued requests with LSP -32800 RequestCancelled
await runTest("BUG076c_CancelRequestQueued", async () => {
  const s = startSession({ CLEF_LSP_DEBOUNCE_MS: "60", CLEF_LSP_THROTTLE_MS: "250" });
  try {
    const info = await s.init(join(tmp, "can.clef"), "module Can\nlet targetVal (x: int) : int = x + 1\n");
    await s.drain(20);
    s.sendBurst([
      { jsonrpc: "2.0", id: 42, method: "textDocument/hover", params: { textDocument: { uri: info.uri }, position: { line: 1, character: 5 } } },
      { jsonrpc: "2.0", method: "$/cancelRequest", params: { id: 42 } },
      { jsonrpc: "2.0", id: 43, method: "textDocument/hover", params: { textDocument: { uri: info.uri }, position: { line: 1, character: 5 } } },
    ]);
    const r42 = await s.waitFor((m) => m.id === 42, 3000);
    if (!r42.matched) return "Timed out waiting for cancelled response #42";
    if (!r42.matched.msg.error || r42.matched.msg.error.code !== -32800) {
      return `Expected JSON-RPC error -32800 RequestCancelled for #42, got ${JSON.stringify(r42.matched.msg)}`;
    }
    const r43 = await s.waitFor((m) => m.id === 43, 3000);
    if (!r43.matched || r43.matched.msg.error || !r43.matched.msg.result) {
      return `Follow-up non-cancelled request #43 failed: ${JSON.stringify(r43.matched?.msg)}`;
    }
    return "";
  } finally { await s.stop(); }
});

// 4. didSave flushes pending debounced edit immediately
await runTest("BUG076d_DidSaveFlushesImmediately", async () => {
  const s = startSession({ CLEF_LSP_DEBOUNCE_MS: "500", CLEF_LSP_THROTTLE_MS: "1000" });
  try {
    const info = await s.init(join(tmp, "save.clef"), "module Sav\nlet s = 1\n");
    await s.drain(20);
    const txt2 = "module Sav\nlet s = 2\n";
    s.send({ jsonrpc: "2.0", method: "textDocument/didChange", params: { textDocument: { uri: info.uri, version: 2 }, contentChanges: [{ text: txt2 }] } });
    await sleep(15);
    const t0 = Date.now();
    s.send({ jsonrpc: "2.0", method: "textDocument/didSave", params: { textDocument: { uri: info.uri }, text: txt2 } });
    const w = await s.waitFor((m) => m.method === "clef/workspaceUpdated", 3000);
    if (!w.matched) return "Timed out waiting for workspaceUpdated after didSave";
    const elapsed = w.matched.at - t0;
    if (elapsed >= 350) return `didSave waited for debounce instead of flushing immediately (elapsed=${elapsed}ms)`;
    return "";
  } finally { await s.stop(); }
});

// 5. Interactive query (hover) flushes dirty debounced edit immediately & sees new symbol
await runTest("BUG076e_QueryFlushesDirtyImmediately", async () => {
  const s = startSession({ CLEF_LSP_DEBOUNCE_MS: "500", CLEF_LSP_THROTTLE_MS: "1000" });
  try {
    const info = await s.init(join(tmp, "qflush.clef"), "module Qf\nlet oldVal = 1\n");
    await s.drain(20);
    const txt2 = "module Qf\nlet freshVal (n: int) : int = n + 10\n";
    s.send({ jsonrpc: "2.0", method: "textDocument/didChange", params: { textDocument: { uri: info.uri, version: 2 }, contentChanges: [{ text: txt2 }] } });
    await sleep(15);
    const t0 = Date.now();
    s.send({ jsonrpc: "2.0", id: 77, method: "textDocument/hover", params: { textDocument: { uri: info.uri }, position: { line: 1, character: 5 } } });
    const h = await s.waitFor((m) => m.id === 77, 3000);
    if (!h.matched) return "Timed out waiting for hover #77";
    const elapsed = h.matched.at - t0;
    if (elapsed >= 350) return `Hover waited for debounce instead of flushing immediately (elapsed=${elapsed}ms)`;
    const json = JSON.stringify(h.matched.msg);
    if (!json.includes("freshVal")) return `Hover did not see freshly edited symbol freshVal: ${json}`;
    return "";
  } finally { await s.stop(); }
});

// 6. workspace/didChangeWatchedFiles burst coalesces into 1 workspace refresh
await runTest("BUG076f_WatchedFilesCoalescing", async () => {
  const s = startSession({ CLEF_LSP_DEBOUNCE_MS: "140", CLEF_LSP_THROTTLE_MS: "800" });
  try {
    const info = await s.init(join(tmp, "watch.clef"), "module Wat\nlet w = 1\n");
    await s.drain(20);
    for (let i = 0; i < 4; i++) {
      s.send({ jsonrpc: "2.0", method: "workspace/didChangeWatchedFiles", params: { changes: [{ uri: info.uri, type: 2 }] } });
      if (i < 3) await sleep(20);
    }
    const w = await s.waitFor((m) => m.method === "clef/workspaceUpdated", 3000);
    if (!w.matched) return "Timed out waiting for watched-files workspaceUpdated";
    const extra = await s.drain(220);
    const upds = [...w.seen, ...extra].filter((x) => x.msg.method === "clef/workspaceUpdated");
    if (upds.length !== 1) return `Expected 4 rapid didChangeWatchedFiles events to coalesce into 1 workspaceUpdated, got ${upds.length}`;
    return "";
  } finally { await s.stop(); }
});

// 7. Superseded broken edit never publishes stale error diagnostics once fixed inside debounce window
await runTest("BUG076g_NoStaleErrorDiagnosticsOnSupersededEdit", async () => {
  const s = startSession({ CLEF_LSP_DEBOUNCE_MS: "140", CLEF_LSP_THROTTLE_MS: "800" });
  try {
    const info = await s.init(join(tmp, "stale.clef"), "module Stale\nlet a = 1\n");
    await s.drain(20);
    s.send({ jsonrpc: "2.0", method: "textDocument/didChange", params: { textDocument: { uri: info.uri, version: 2 }, contentChanges: [{ text: "module Stale\nlet a : int = \"bad\"\n" }] } });
    await sleep(25);
    s.send({ jsonrpc: "2.0", method: "textDocument/didChange", params: { textDocument: { uri: info.uri, version: 3 }, contentChanges: [{ text: "module Stale\nlet a : int = 42\n" }] } });
    const w = await s.waitFor((m) => m.method === "clef/workspaceUpdated", 3000);
    if (!w.matched) return "Timed out waiting for workspaceUpdated";
    const extra = await s.drain(220);
    const diags = [...w.seen, ...extra].filter((x) => x.msg.method === "textDocument/publishDiagnostics");
    if (diags.length !== 1) return `Expected 1 publishDiagnostics (for final clean edit), got ${diags.length}: ${JSON.stringify(diags.map(d => d.msg.params))}`;
    if (diags[0].msg.params.diagnostics.length !== 0) return `Superseded broken edit leaked error diagnostics: ${JSON.stringify(diags[0].msg.params.diagnostics)}`;
    return "";
  } finally { await s.stop(); }
});

rmSync(tmp, { recursive: true, force: true });
console.log(`\nBUG-076 Server Summary: passed=${passed}, failed=${failed} (total=${passed + failed})`);
process.exit(strict && failed > 0 ? 1 : 0);
