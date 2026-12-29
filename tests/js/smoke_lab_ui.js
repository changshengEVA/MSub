const assert = require("assert");
const fs = require("fs");
const path = require("path");

const ROOT = path.resolve(__dirname, "..", "..");
const indexHtml = fs.readFileSync(
  path.join(ROOT, "src", "msub", "lab", "static", "index.html"),
  "utf8"
);
const mirrorCode = fs.readFileSync(
  path.join(ROOT, "src", "msub", "lab", "static", "trace-mirror.js"),
  "utf8"
);
const labCode = fs.readFileSync(
  path.join(ROOT, "src", "msub", "lab", "static", "lab.js"),
  "utf8"
);

function makeCtx() {
  const grad = { addColorStop() {} };
  return new Proxy(
    {},
    {
      get(_t, prop) {
        if (prop === "measureText") return (s) => ({ width: String(s || "").length * 7.2 });
        if (prop === "createRadialGradient" || prop === "createLinearGradient") return () => grad;
        return () => {};
      },
      set() {
        return true;
      },
    }
  );
}

function makeEl(id = "") {
  const classes = new Set();
  const listeners = new Map();
  const children = [];
  return {
    id,
    dataset: {},
    style: {},
    value: "",
    checked: true,
    textContent: "",
    innerHTML: "",
    className: "",
    scrollTop: 0,
    scrollHeight: 100,
    clientHeight: 100,
    offsetTop: 0,
    offsetHeight: 20,
    width: 640,
    height: 400,
    children,
    classList: {
      add: (...cs) => cs.forEach((c) => classes.add(c)),
      remove: (...cs) => cs.forEach((c) => classes.delete(c)),
      toggle: (c, f) => (f === undefined ? (classes.has(c) ? classes.delete(c) : classes.add(c)) : f ? classes.add(c) : classes.delete(c)),
      contains: (c) => classes.has(c),
    },
    appendChild: (ch) => {
      children.push(ch);
      return ch;
    },
    querySelector: () => makeEl(),
    addEventListener: (type, fn) => {
      if (!listeners.has(type)) listeners.set(type, []);
      listeners.get(type).push(fn);
    },
    dispatch: (type, ev = {}) => {
      const fns = listeners.get(type) || [];
      fns.forEach((fn) => fn(ev));
    },
    getBoundingClientRect: () => ({ width: 640, height: 400, left: 0, top: 0 }),
    getContext: () => makeCtx(),
    setPointerCapture: () => {},
    releasePointerCapture: () => {},
  };
}

const els = new Map();
globalThis.document = {
  documentElement: { classList: { contains: () => false, toggle: () => {} } },
  getElementById: (id) => {
    if (!els.has(id)) els.set(id, makeEl(id));
    return els.get(id);
  },
  querySelectorAll: () => [],
  createElement: () => makeEl(),
};
globalThis.window = {
  devicePixelRatio: 1,
  addEventListener: () => {},
  dispatchEvent: () => {},
};
globalThis.ResizeObserver = class {
  constructor(cb) { this.cb = cb; }
  observe() {}
};
globalThis.fetch = async () => ({ json: async () => ({ ok: true }) });

let esInstance = null;
globalThis.EventSource = class {
  constructor(url) {
    this.url = url;
    this.onmessage = null;
    this.onopen = null;
    this.onerror = null;
    esInstance = this;
  }
  close() {}
};

let rafCb = null;
globalThis.requestAnimationFrame = (cb) => {
  rafCb = cb;
  return 1;
};

eval(mirrorCode);
eval(labCode);

// Feed hello + sample trace records + clock via stubbed EventSource
esInstance.onopen();
const t0 = 78000000;
esInstance.onmessage({
  data: JSON.stringify({
    type: "hello",
    state: {
      start_ms: t0,
      now_ms: t0,
      speed: 1,
      backend_label: "模板",
      memory_label: "关键词",
      params: { u_floor: 0.12, beta: 0.2 },
      builtin_tracks: [{ id: "demo_ask_way", name: "问路打断" }],
      env_random_enabled: true,
    },
  }),
});
esInstance.onmessage({
  data: JSON.stringify({
    type: "trace",
    record: {
      seq: 1,
      event_type: "SIGNAL_EMITTED",
      timestamp_ms: t0,
      data: {
        signal_id: "sensory_text:1",
        source: "sensory_text",
        kind: "sensory_onset",
        onset_ms: t0,
        p0: 0.9,
        u0: 0.85,
        tau_p_ms: 6000,
        tau_r_ms: 1000,
        kappa: 0,
        tau_kappa_ms: null,
        stage_onset_ms: t0,
        fired_count: 0,
        last_fired_ms: null,
        payload: { text: "你好", stimulus_kind: "dialog" },
      },
    },
  }),
});
esInstance.onmessage({
  data: JSON.stringify({
    type: "clock",
    now_ms: t0 + 100,
    speed: 1,
    next_wake_ms: null,
    pending_events: 0,
  }),
});

if (typeof rafCb === "function") rafCb(performance.now() + 16);

// 1. Static layout containment checks on index.html
assert.ok(
  indexHtml.includes("grid-template-rows: minmax(0, 1fr);"),
  "#lab-main must define explicit grid-template-rows: minmax(0, 1fr)"
);
assert.ok(
  /#lab-main\s*\{[^}]*height:\s*clamp\(/s.test(indexHtml),
  "#lab-main must constrain height with clamp() on desktop"
);
for (const panelId of ["tab-panel-logs", "tab-panel-focus", "tab-panel-pool", "tab-panel-env"]) {
  const re = new RegExp(`id="${panelId}"[^>]*class="[^"]*\\babsolute\\b[^"]*\\binset-0\\b`);
  assert.ok(re.test(indexHtml), `${panelId} must be positioned absolute inset-0 inside #inspector-body`);
}
for (const wrapId of ["stage-wrap", "inspector-card", "inspector-body"]) {
  const re = new RegExp(`id="${wrapId}"[^>]*class="[^"]*md:flex-1`);
  assert.ok(!re.test(indexHtml), `${wrapId} must not use md:flex-1`);
}

// 2. Mind-scroll replay & expand toggle checks
esInstance.onmessage({
  data: JSON.stringify({
    type: "trace",
    record: {
      seq: 2,
      event_type: "SIGNAL_EMITTED",
      timestamp_ms: t0 + 2000,
      data: {
        signal_id: "sensory_text:2",
        source: "sensory_text",
        kind: "sensory_onset",
        onset_ms: t0 + 2000,
        p0: 0.85,
        u0: 0.72,
        tau_p_ms: 6000,
        tau_r_ms: 1000,
        kappa: 0,
        tau_kappa_ms: null,
        stage_onset_ms: t0 + 2000,
        fired_count: 0,
        last_fired_ms: null,
        payload: { text: "第二条消息", stimulus_kind: "dialog" },
      },
    },
  }),
});

const mindScroll = els.get("mind-scroll");
assert.strictEqual(mindScroll.children.length, 2, "expected 2 mind-scroll entries");
const [log1, log2] = mindScroll.children;

// Click log_1 to enter Replay at t0
log1.dispatch("click");
assert.strictEqual(log1.classList.contains("log-active"), true, "clicked log_1 must be .log-active");
assert.strictEqual(log2.classList.contains("log-future"), true, "future log_2 must be .log-future in replay");
assert.strictEqual(log2.classList.contains("hidden"), false, "future log_2 must remain visible (not .hidden) in replay");

// Click tl-go-live to return to Live
els.get("tl-go-live").dispatch("click");
assert.strictEqual(log2.classList.contains("log-future"), false, "log_2 must clear .log-future after goLive");
assert.strictEqual(log1.classList.contains("log-active"), false, "log_1 must clear .log-active after goLive");

// Toggle inspector expand button
const barWrap = els.get("bar-wrap");
const expandBtn = els.get("btn-expand-inspector");
expandBtn.dispatch("click");
assert.strictEqual(barWrap.classList.contains("hidden"), true, "bar-wrap must hide when expanded");
expandBtn.dispatch("click");
assert.strictEqual(barWrap.classList.contains("hidden"), false, "bar-wrap must restore when collapsed");

// 3. Mirror baseline snapshot & DIAG_* handling checks
const diagMirror = globalThis.MSubMirror.createMirror({ startMs: t0 });
diagMirror.ingest({
  seq: 1,
  event_type: "SIGNAL_EMITTED",
  timestamp_ms: t0,
  data: {
    signal_id: "drive:1",
    source: "drive",
    kind: "long_term_drive",
    onset_ms: t0 - 60000,
    p0: 0.8,
    u0: 0.1,
    tau_p_ms: 20000,
    tau_r_ms: 3600000,
    kappa: 0.45,
    tau_kappa_ms: 86400000,
    stage_onset_ms: null,
    fired_count: 1,
    last_fired_ms: t0 - 60000,
    payload: { text: "基线长期倾向" },
    _baseline_snapshot: true,
  },
});
assert.strictEqual(diagMirror.logs.length, 0, "_baseline_snapshot must not pollute mind-scroll logs");
assert.ok(diagMirror.getSignalById("drive:1"), "_baseline_snapshot signal must still exist for dynamics");
assert.ok(diagMirror.calcKappa(diagMirror.getSignalById("drive:1"), t0) > 0.4, "baseline kappa must be evaluated from original onset_ms");

diagMirror.ingest({
  seq: 2,
  event_type: "IGNITION_BROADCAST",
  timestamp_ms: t0 + 1000,
  data: { broadcast_id: 7, focus_id: "drive:1", focus_source: "drive", focus_kind: "long_term_drive", u: 0.4, theta: 0.12, stage_ids: ["drive:1"], focus_text: "基线长期倾向" },
});
diagMirror.ingest({
  seq: 3,
  event_type: "DIAG_LLM_CONTEXT",
  timestamp_ms: t0 + 1000,
  data: { gen_id: 99, trigger_broadcast_id: 7, messages: [{ role: "system", content: "sys" }] },
});
diagMirror.ingest({
  seq: 4,
  event_type: "DIAG_LLM_COMPLETE",
  timestamp_ms: t0 + 1500,
  data: { gen_id: 99, trigger_broadcast_id: 7, emitted_clauses: 1, raw_output: "<thought>ok</thought>" },
});
diagMirror.ingest({
  seq: 5,
  event_type: "DIAG_MEMORY_RETRIEVAL",
  timestamp_ms: t0 + 1200,
  data: { broadcast_id: 7, outcome: "no_eligible_hits", pool_size: 2, margin: 0.01, min_margin: 0.06, threshold: 0.4, top_candidates: [] },
});
assert.strictEqual(diagMirror.logs.length, 1, "DIAG_* events must not pollute mind-scroll logs");
const diagBundle = diagMirror.diagnosticsForBroadcast(diagMirror.broadcasts[0]);
assert.strictEqual(diagBundle.llmContexts.length, 1);
assert.strictEqual(diagBundle.llmCompletes.length, 1);
assert.strictEqual(diagBundle.memoryRetrievals.length, 1);

console.log(
  `LAB UI SMOKE PASS (clock=${els.get("sim-clock").textContent}, badge=${els.get("tab-badge-logs").textContent}, theta=${els.get("theta-readout").textContent})`
);
