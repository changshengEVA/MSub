/* MSub Trace Mirror (zero DOM dependencies; matches Python core/dynamics.py exactly) */
(() => {
  "use strict";

  const DEFAULT_PARAMS = {
    u_floor: 0.12,
    beta: 0.20,
    theta_max: 0.78,
    p_min: 0.02,
  };
  const DEFAULT_TAU_U_MS = 1500.0;
  const MAX_ANCHOR_HOPS = 4;
  const DAY_MS = 24 * 3600 * 1000;
  const HOUR_MS = 3600 * 1000;
  const MIN_MS = 60 * 1000;
  const START_SIM_MS = 21 * HOUR_MS + 40 * MIN_MS;
  const SUBSYSTEM_KEYS = [
    "sensory_text",
    "sensory_vision",
    "sensory_audio",
    "memory",
    "reasoning",
    "intention",
    "policy",
    "drive",
    "action",
  ];

  function normalizeSource(src) {
    const s = String(src || "");
    if (s === "sensory") return "sensory_text";
    if (s === "consciousness") return "reasoning";
    return s;
  }

  const KIND_MAP = {
    sensory_onset: "sensory",
    memory_echo: "memory",
    efference_copy: "efference_copy",
    thought: "thought",
    volition: "volition",
    episodic_intention: "intention",
    policy_signal: "policy",
    long_term_drive: "drive",
    custom: "custom",
  };

  function truncate(str, n = 16) {
    if (!str) return "";
    const s = String(str);
    return s.length > n ? s.slice(0, n) + "…" : s;
  }

  function hashUnit(str) {
    let h = 2166136261;
    const s = String(str || "");
    for (let i = 0; i < s.length; i++) {
      h ^= s.charCodeAt(i);
      h = Math.imul(h, 16777619);
    }
    return ((h >>> 0) % 10000) / 10000;
  }

  function sigAngle(sig) {
    const idx = SUBSYSTEM_KEYS.indexOf(sig.sys);
    const base = -Math.PI / 2 + ((idx >= 0 ? idx : 0) * Math.PI * 2) / SUBSYSTEM_KEYS.length;
    const offset = (hashUnit(sig.id) * 2 - 1) * 0.26;
    return base + offset;
  }

  // ---- Pure dynamics matching src/msub/core/dynamics.py (supports v1 legacy & v2) ----
  function effTauKappa(state) {
    return state.tau_kappa_ms === null || state.tau_kappa_ms === undefined
      ? state.tau_p_ms
      : state.tau_kappa_ms;
  }

  function effTauU(state) {
    return state.tau_u_ms === null || state.tau_u_ms === undefined
      ? DEFAULT_TAU_U_MS
      : state.tau_u_ms;
  }

  function evalPresence(state, tMs) {
    if (state.stage_onset_ms === null || state.stage_onset_ms === undefined) return 0.0;
    if (state.p0 <= 0.0) return 0.0;
    const dt = tMs - state.stage_onset_ms;
    if (dt <= 0) return state.p0;
    if (state.tau_p_ms <= 0) return 0.0;
    return state.p0 * Math.exp(-dt / state.tau_p_ms);
  }

  function evalKappa(state, tMs) {
    if (state.kappa <= 0.0) return 0.0;
    const dt = tMs - state.onset_ms;
    if (dt <= 0) return state.kappa;
    const tk = effTauKappa(state);
    if (tk <= 0) return 0.0;
    return state.kappa * Math.exp(-dt / tk);
  }

  function evalUrgencyV1(state, tMs) {
    if (state.last_fired_ms === null || state.last_fired_ms === undefined) {
      const dtOnset = tMs - state.onset_ms;
      if (dtOnset <= 0) return state.u0;
      const tk = effTauKappa(state);
      if (tk <= 0) return 0.0;
      return state.u0 * Math.exp(-dtOnset / tk);
    }
    const kap = evalKappa(state, tMs);
    if (kap <= 0.0) return 0.0;
    const dtFire = tMs - state.last_fired_ms;
    if (dtFire <= 0) return 0.0;
    if (state.tau_r_ms <= 0) return kap;
    return kap * (1.0 - Math.exp(-dtFire / state.tau_r_ms));
  }

  function evalUrgency(state, tMs, dynamicsVersion = 2) {
    if (dynamicsVersion < 2) {
      return evalUrgencyV1(state, tMs);
    }
    if (state.last_fired_ms === null || state.last_fired_ms === undefined) {
      const dtOnset = tMs - state.onset_ms;
      let uPulse = 0.0;
      if (state.u0 <= 0.0) {
        uPulse = 0.0;
      } else if (dtOnset <= 0) {
        uPulse = state.u0;
      } else {
        const tu = effTauU(state);
        uPulse = tu > 0.0 ? state.u0 * Math.exp(-dtOnset / tu) : 0.0;
      }

      const kap = evalKappa(state, tMs);
      let uRech = 0.0;
      if (kap <= 0.0 || dtOnset <= 0) {
        uRech = 0.0;
      } else if (state.tau_r_ms <= 0.0) {
        uRech = kap;
      } else {
        uRech = kap * (1.0 - Math.exp(-dtOnset / state.tau_r_ms));
      }
      return Math.max(uPulse, uRech);
    }
    const kap = evalKappa(state, tMs);
    if (kap <= 0.0) return 0.0;
    const tAbs = Math.max(0, Math.trunc(state.min_refire_interval_ms || 0));
    const dtRec = (tMs - state.last_fired_ms) - tAbs;
    if (dtRec <= 0) return 0.0;
    if (state.tau_r_ms <= 0.0) return kap;
    return kap * (1.0 - Math.exp(-dtRec / state.tau_r_ms));
  }

  function evalVitality(state, tMs, dynamicsVersion = 2, pMin = DEFAULT_PARAMS.p_min) {
    const armedU = state.last_fired_ms === null || state.last_fired_ms === undefined
      ? evalUrgency(state, tMs, dynamicsVersion)
      : 0.0;
    let pendingV = 0.0;
    if (
      dynamicsVersion >= 2 &&
      (state.stage_onset_ms === null || state.stage_onset_ms === undefined) &&
      state.anchor_id !== null &&
      state.anchor_id !== undefined &&
      state.p0 > pMin
    ) {
      const dt = Math.max(0, tMs - state.onset_ms);
      const tu = effTauU(state);
      pendingV = tu > 0.0 ? state.p0 * Math.exp(-dt / tu) : 0.0;
    }
    return Math.max(evalPresence(state, tMs), evalKappa(state, tMs), armedU, pendingV);
  }

  function cloneState(data) {
    return {
      signal_id: String(data.signal_id),
      source: normalizeSource(data.source),
      kind: String(data.kind),
      onset_ms: Number(data.onset_ms),
      p0: Number(data.p0),
      u0: Number(data.u0),
      tau_p_ms: Number(data.tau_p_ms),
      tau_r_ms: Number(data.tau_r_ms),
      kappa: Number(data.kappa),
      tau_kappa_ms: data.tau_kappa_ms === null || data.tau_kappa_ms === undefined ? null : Number(data.tau_kappa_ms),
      stage_onset_ms: data.stage_onset_ms === null || data.stage_onset_ms === undefined ? null : Number(data.stage_onset_ms),
      fired_count: Number(data.fired_count || 0),
      last_fired_ms: data.last_fired_ms === null || data.last_fired_ms === undefined ? null : Number(data.last_fired_ms),
      tau_u_ms: data.tau_u_ms === null || data.tau_u_ms === undefined ? null : Number(data.tau_u_ms),
      min_refire_interval_ms: Number(data.min_refire_interval_ms || 0),
      anchor_id: data.anchor_id === null || data.anchor_id === undefined ? null : String(data.anchor_id),
      payload: data.payload && typeof data.payload === "object" ? { ...data.payload } : { text: String(data.payload || "") },
    };
  }

  function createMirror(options = {}) {
    const onLog = typeof options.onLog === "function" ? options.onLog : null;
    const onBroadcast = typeof options.onBroadcast === "function" ? options.onBroadcast : null;
    const onSignal = typeof options.onSignal === "function" ? options.onSignal : null;
    const nowRealFn = typeof options.nowReal === "function"
      ? options.nowReal
      : () => (typeof performance !== "undefined" ? performance.now() : Date.now());

    let sessionStart = options.startMs !== undefined ? Number(options.startMs) : START_SIM_MS;
    let maxRecordT = sessionStart;
    let lastClockNowMs = sessionStart;
    let lastClockRealMs = nowRealFn();
    let speed = 1;
    let nextWakeMs = null;
    let nextEventMs = null;
    let pendingEvents = 0;
    let dynamicsVersion = 1;

    const allSignals = [];
    const sigMap = new Map();
    const broadcasts = [];
    const logs = [];
    const diagnostics = [];
    const paramHist = [{ t: sessionStart - 1000, ...DEFAULT_PARAMS }];
    let logSeq = 1;

    function lastEntryAt(arr, t) {
      let lo = 0, hi = arr.length - 1, ans = -1;
      while (lo <= hi) {
        const mid = (lo + hi) >> 1;
        if (arr[mid].t <= t) { ans = mid; lo = mid + 1; }
        else hi = mid - 1;
      }
      return ans >= 0 ? arr[ans] : null;
    }

    function paramsAt(t) {
      const p = lastEntryAt(paramHist, t) || paramHist[0];
      return {
        t: p.t,
        u_floor: p.u_floor,
        beta: p.beta,
        theta_max: p.theta_max,
        p_min: p.p_min,
        uFloor: p.u_floor,
        thetaMax: p.theta_max,
        pMin: p.p_min,
      };
    }

    function stateAt(sig, t) {
      if (!sig || !sig.versions || sig.versions.length === 0) return null;
      const entry = lastEntryAt(sig.versions, t);
      return entry ? entry.state : null;
    }

    function rawAliveAt(sig, t) {
      if (!sig) return false;
      if (t < sig.createdAt) return false;
      if (sig.removedAt !== null && t >= sig.removedAt) return false;
      return stateAt(sig, t) !== null;
    }

    function resolveRootState(sig, st, t) {
      let curSt = st;
      const visited = new Set([sig.id]);
      let hops = 0;
      while (curSt && curSt.anchor_id !== null && curSt.anchor_id !== undefined) {
        if (hops >= MAX_ANCHOR_HOPS) return null;
        const aid = curSt.anchor_id;
        if (visited.has(aid)) return null;
        const nextSig = sigMap.get(aid);
        if (!nextSig || !rawAliveAt(nextSig, t)) return null;
        const nextSt = stateAt(nextSig, t);
        if (!nextSt) return null;
        visited.add(aid);
        curSt = nextSt;
        hops++;
      }
      return curSt;
    }

    function calcP(sig, t) {
      if (!rawAliveAt(sig, t)) return 0.0;
      const st = stateAt(sig, t);
      if (!st) return 0.0;
      const pRaw = evalPresence(st, t);
      if (dynamicsVersion < 2 || pRaw <= 0.0 || st.anchor_id === null || st.anchor_id === undefined) {
        return pRaw;
      }
      const rootSt = resolveRootState(sig, st, t);
      if (!rootSt) return 0.0;
      const pRoot = evalPresence(rootSt, t);
      if (pRoot <= paramsAt(t).p_min) return 0.0;
      return Math.min(pRaw, pRoot);
    }

    function calcKappa(sig, t) {
      if (!rawAliveAt(sig, t)) return 0.0;
      const st = stateAt(sig, t);
      if (!st) return 0.0;
      return evalKappa(st, t);
    }

    function calcU(sig, t) {
      if (!rawAliveAt(sig, t)) return 0.0;
      const st = stateAt(sig, t);
      if (!st) return 0.0;
      return evalUrgency(st, t, dynamicsVersion);
    }

    function inStageAt(sig, t) {
      if (!rawAliveAt(sig, t)) return false;
      const pr = paramsAt(t);
      return calcP(sig, t) > pr.p_min;
    }

    function aliveAt(sig, t) {
      if (!rawAliveAt(sig, t)) return false;
      const pr = paramsAt(t);
      const st = stateAt(sig, t);
      if (!st) return false;
      const p = calcP(sig, t);
      const k = evalKappa(st, t);
      const armedU = st.last_fired_ms === null || st.last_fired_ms === undefined
        ? evalUrgency(st, t, dynamicsVersion)
        : 0.0;
      let pendingV = 0.0;
      if (
        dynamicsVersion >= 2 &&
        (st.stage_onset_ms === null || st.stage_onset_ms === undefined) &&
        st.anchor_id !== null &&
        st.anchor_id !== undefined &&
        st.p0 > pr.p_min
      ) {
        const dt = Math.max(0, t - st.onset_ms);
        const tu = effTauU(st);
        pendingV = tu > 0.0 ? st.p0 * Math.exp(-dt / tu) : 0.0;
      }
      return Math.max(p, k, armedU, pendingV) > pr.p_min;
    }

    function calcTheta(t) {
      const pr = paramsAt(t);
      let sumP = 0.0;
      for (let i = 0; i < allSignals.length; i++) {
        const sig = allSignals[i];
        if (!rawAliveAt(sig, t)) continue;
        const st = stateAt(sig, t);
        if (!st) continue;
        if (dynamicsVersion >= 2 && st.anchor_id !== null && st.anchor_id !== undefined) continue;
        const p = evalPresence(st, t);
        if (p > pr.p_min) sumP += p;
      }
      return Math.min(pr.theta_max, pr.u_floor + pr.beta * sumP);
    }

    function getSignalById(id) {
      return sigMap.get(id) || null;
    }

    function lastBroadcastAt(t) {
      let lo = 0, hi = broadcasts.length - 1, ans = -1;
      while (lo <= hi) {
        const mid = (lo + hi) >> 1;
        if (broadcasts[mid].t <= t) { ans = mid; lo = mid + 1; }
        else hi = mid - 1;
      }
      return ans >= 0 ? broadcasts[ans] : null;
    }

    function prevBroadcastBefore(t) {
      let lo = 0, hi = broadcasts.length - 1, ans = -1;
      while (lo <= hi) {
        const mid = (lo + hi) >> 1;
        if (broadcasts[mid].t < t) { ans = mid; lo = mid + 1; }
        else hi = mid - 1;
      }
      return ans >= 0 ? broadcasts[ans] : null;
    }

    function nextBroadcastAfter(t) {
      let lo = 0, hi = broadcasts.length - 1, ans = -1;
      while (lo <= hi) {
        const mid = (lo + hi) >> 1;
        if (broadcasts[mid].t > t) { ans = mid; hi = mid - 1; }
        else lo = mid + 1;
      }
      return ans >= 0 ? broadcasts[ans] : null;
    }

    function appendLog(rec) {
      const item = { id: `log_${logSeq++}`, ...rec };
      logs.push(item);
      if (onLog) onLog(item);
      return item;
    }

    function stimulusKindLabel(sk) {
      if (sk === "dialog") return "对话";
      if (sk === "work") return "工作区报错";
      if (sk === "tool") return "工具返回";
      if (sk === "system") return "系统反馈";
      if (sk === "env") return "环境";
      return sk || "输入";
    }

    function pushVersion(sig, t, seq, state) {
      sig.versions.push({ t, seq, state });
      sig.p0 = state.p0;
      if (state.payload && state.payload.text !== undefined) {
        sig.text = String(state.payload.text);
      }
    }

    function ingest(rec) {
      if (!rec || typeof rec !== "object") return;
      const t = Number(rec.timestamp_ms);
      const seq = Number(rec.seq || 0);
      const type = String(rec.event_type || "");
      const d = rec.data && typeof rec.data === "object" ? rec.data : {};

      if (Number.isFinite(t) && t > maxRecordT) {
        maxRecordT = t;
      }

      if (type === "TRACE_META") {
        if (Number.isFinite(Number(d.dynamics_version))) {
          dynamicsVersion = Number(d.dynamics_version);
        }
        return;
      } else if (type === "SIGNAL_EMITTED") {
        const isBaseline = Boolean(d._baseline_snapshot);
        const st = cloneState(d);
        const mappedKind = KIND_MAP[st.kind] || st.kind;
        let sig = sigMap.get(st.signal_id);
        if (!sig) {
          sig = {
            id: st.signal_id,
            sys: st.source,
            kind: mappedKind,
            rawKind: st.kind,
            text: String(st.payload.text || st.signal_id),
            src: st.payload.stimulus_kind || (mappedKind === "sensory" ? st.payload.channel : null) || null,
            origin: st.payload.origin || null,
            senderName: st.payload.sender_name || null,
            targetChannel: mappedKind !== "sensory" ? (st.payload.channel || null) : null,
            toolName: st.payload.tool || null,
            withdrawn: Boolean(st.payload.withdrawn),
            createdAt: t,
            removedAt: null,
            p0: st.p0,
            versions: [],
          };
          sig.angle = sigAngle(sig);
          sigMap.set(sig.id, sig);
          allSignals.push(sig);
        }
        if (st.payload && typeof st.payload === "object") {
          if (st.payload.origin) sig.origin = String(st.payload.origin);
          if (st.payload.sender_name) sig.senderName = String(st.payload.sender_name);
          if (sig.kind === "sensory" && st.payload.stimulus_kind) {
            sig.src = String(st.payload.stimulus_kind);
          } else if (sig.kind !== "sensory" && st.payload.channel) {
            sig.targetChannel = String(st.payload.channel);
          }
          if (st.payload.tool) sig.toolName = String(st.payload.tool);
          sig.withdrawn = Boolean(st.payload.withdrawn);
        }
        pushVersion(sig, t, seq, st);
        if (isBaseline) {
          return;
        }
        if (onSignal) onSignal(sig, rec);

        if (mappedKind === "sensory") {
          appendLog({
            t,
            type: "external",
            sys: sig.sys,
            meta: stimulusKindLabel(sig.src),
            text: sig.text,
            sigId: sig.id,
            origin: sig.origin,
            senderName: sig.senderName,
          });
        } else if (mappedKind === "thought") {
          appendLog({ t, type: "thought", sys: sig.sys, text: sig.text, sigId: sig.id });
        } else if (mappedKind === "volition") {
          appendLog({
            t,
            type: "volition",
            sys: sig.sys,
            text: sig.text,
            sigId: sig.id,
            targetChannel: sig.targetChannel,
            toolName: sig.toolName,
          });
        } else if (mappedKind === "memory") {
          appendLog({ t, type: "memory", sys: sig.sys, text: sig.text, sigId: sig.id });
        } else if (mappedKind === "intention") {
          const cue = st.payload.cue ? ` [线索: ${st.payload.cue}]` : "";
          appendLog({ t, type: "meta", sys: sig.sys, meta: "新增临时意图", text: `${sig.text}${cue}`, sigId: sig.id });
        } else if (mappedKind === "policy") {
          appendLog({ t, type: "meta", sys: sig.sys, meta: "行为准则/经验", text: sig.text, sigId: sig.id });
        } else if (mappedKind === "drive") {
          appendLog({ t, type: "meta", sys: sig.sys, meta: "长期倾向", text: sig.text, sigId: sig.id });
        }
      } else if (type === "ENVELOPE_UPDATED") {
        const st = cloneState(d);
        let sig = sigMap.get(st.signal_id);
        if (sig) {
          const prev = sig.versions.length > 0 ? sig.versions[sig.versions.length - 1].state : null;
          const wasWithdrawn = Boolean(prev && prev.payload && prev.payload.withdrawn);
          const nowWithdrawn = Boolean(st.payload && st.payload.withdrawn);
          sig.withdrawn = nowWithdrawn;
          if (sig.kind !== "sensory" && st.payload && st.payload.channel) {
            sig.targetChannel = String(st.payload.channel);
          } else if (sig.kind === "sensory" && st.payload && st.payload.stimulus_kind) {
            sig.src = String(st.payload.stimulus_kind);
          }
          pushVersion(sig, t, seq, st);
          if (sig.kind === "volition" && nowWithdrawn && !wasWithdrawn) {
            appendLog({
              t,
              type: "veto",
              sys: "policy",
              meta: "刹车撤回",
              text: sig.text,
              sigId: sig.id,
              targetChannel: sig.targetChannel,
            });
          } else if (prev && st.onset_ms > prev.onset_ms) {
            appendLog({ t, type: "meta", sys: sig.sys, meta: "推进/刷新", text: sig.text, sigId: sig.id });
          }
        }
      } else if (type === "SIGNAL_REMOVED") {
        const sig = sigMap.get(String(d.signal_id || ""));
        if (sig && sig.removedAt === null) {
          sig.removedAt = t;
        }
      } else if (type === "KAPPA_CLOSED") {
        const sid = String(d.signal_id || "");
        const sig = sigMap.get(sid);
        const text = d.payload && d.payload.text ? String(d.payload.text) : (sig ? sig.text : sid);
        appendLog({ t, type: "meta", sys: normalizeSource(d.source || (sig ? sig.sys : "")), meta: "闭合 κ←0", text, sigId: sid });
      } else if (type === "IGNITION_BROADCAST") {
        const focusId = String(d.focus_id || "");
        const sig = sigMap.get(focusId);
        const bRec = {
          n: Number(d.broadcast_id || broadcasts.length + 1),
          t,
          focusId,
          sys: normalizeSource(d.focus_source || (sig ? sig.sys : "sensory_text")),
          kind: KIND_MAP[String(d.focus_kind || "")] || String(d.focus_kind || ""),
          text: String(d.focus_text || (sig ? sig.text : "")),
          u: Number(d.u || 0),
          theta: Number(d.theta || 0),
          stageIds: Array.isArray(d.stage_ids) ? d.stage_ids.slice() : [],
          originAngle: sig ? sig.angle : 0,
        };
        broadcasts.push(bRec);
        appendLog({
          t,
          type: "broadcast",
          sys: bRec.sys,
          meta: { n: bRec.n, u: bRec.u, theta: bRec.theta },
          text: `广播 #${bRec.n}`,
          sigId: bRec.focusId,
        });
        if (onBroadcast) onBroadcast(bRec, rec);
      } else if (type === "ACTION_OUTPUT") {
        if (d.tool) {
          const arg = String(d.text || "").trim();
          appendLog({
            t,
            type: "action",
            sys: "action",
            text: arg ? `⚙ 调用工具 [${String(d.tool)}]：${arg}` : `⚙ 调用工具 [${String(d.tool)}]`,
          });
        } else {
          appendLog({ t, type: "action", sys: "action", text: `▶ 对外说出：${String(d.text || "")}` });
        }
      } else if (type === "STREAM_INTERRUPTED") {
        const len = Number(d.prefix_len || 0);
        appendLog({
          t,
          type: "meta",
          sys: "reasoning",
          meta: "流式打断",
          text: `插入新广播（保留前缀 ${len} 字）`,
          sigId: d.focus_id ? String(d.focus_id) : undefined,
        });
      } else if (type === "PARAMS_CHANGED") {
        const entry = {
          t,
          u_floor: Number(d.u_floor ?? DEFAULT_PARAMS.u_floor),
          beta: Number(d.beta ?? DEFAULT_PARAMS.beta),
          theta_max: Number(d.theta_max ?? DEFAULT_PARAMS.theta_max),
          p_min: Number(d.p_min ?? DEFAULT_PARAMS.p_min),
        };
        if (paramHist.length > 0 && paramHist[paramHist.length - 1].t === t) {
          paramHist[paramHist.length - 1] = entry;
        } else {
          paramHist.push(entry);
        }
      } else if (type === "IDLE_SLEEP") {
        appendLog({ t, type: "system", text: "进入零轮询休眠（IDLE_SLEEP）。" });
      } else if (type === "NOTE") {
        appendLog({ t, type: "system", text: String(d.message || "") });
      } else if (type === "SUBSYSTEM_ERROR") {
        appendLog({ t, type: "system", text: `[错误/${String(d.source || "?")}] ${String(d.error || "")}` });
      } else if (type === "COALITION_MERGED" || type === "COALITION_DISSOLVED" || type.startsWith("DIAG_")) {
        diagnostics.push({ seq, t, type, data: d });
      }
    }

    function diagnosticsForBroadcast(bRec) {
      const out = {
        llmContexts: [],
        llmCompletes: [],
        memoryRetrievals: [],
        policyDecisions: [],
        intentionDecisions: [],
      };
      if (!bRec) return out;
      const bn = Number(bRec.n);
      const genIds = new Set();
      for (let i = 0; i < diagnostics.length; i++) {
        const item = diagnostics[i];
        const dd = item.data || {};
        if (item.type === "DIAG_LLM_CONTEXT" && Number(dd.trigger_broadcast_id) === bn) {
          out.llmContexts.push(dd);
          if (dd.gen_id !== undefined && dd.gen_id !== null) genIds.add(Number(dd.gen_id));
        } else if (item.type === "DIAG_MEMORY_RETRIEVAL" && Number(dd.broadcast_id) === bn) {
          out.memoryRetrievals.push(dd);
        } else if (item.type === "DIAG_POLICY_DECISION" && Number(dd.broadcast_id) === bn) {
          out.policyDecisions.push(dd);
        } else if (item.type === "DIAG_INTENTION_DECISION" && Number(dd.broadcast_id) === bn) {
          out.intentionDecisions.push(dd);
        }
      }
      for (let i = 0; i < diagnostics.length; i++) {
        const item = diagnostics[i];
        if (item.type !== "DIAG_LLM_COMPLETE") continue;
        const dd = item.data || {};
        if (
          Number(dd.trigger_broadcast_id) === bn ||
          (dd.gen_id !== undefined && dd.gen_id !== null && genIds.has(Number(dd.gen_id)))
        ) {
          out.llmCompletes.push(dd);
        }
      }
      return out;
    }

    function updateClock(msg) {
      if (!msg || typeof msg !== "object") return;
      if (Number.isFinite(Number(msg.now_ms))) {
        lastClockNowMs = Number(msg.now_ms);
        lastClockRealMs = nowRealFn();
      }
      if (Number.isFinite(Number(msg.speed))) speed = Number(msg.speed);
      nextWakeMs = msg.next_wake_ms === null || msg.next_wake_ms === undefined ? null : Number(msg.next_wake_ms);
      nextEventMs = msg.next_event_ms === null || msg.next_event_ms === undefined ? null : Number(msg.next_event_ms);
      pendingEvents = Number(msg.pending_events || 0);
    }

    function getHead() {
      const elapsed = Math.max(0, nowRealFn() - lastClockRealMs);
      const est = lastClockNowMs + (speed > 0 ? elapsed * speed : 0);
      return Math.max(maxRecordT, est);
    }

    function reset(newStartMs) {
      sessionStart = newStartMs !== undefined ? Number(newStartMs) : START_SIM_MS;
      maxRecordT = sessionStart;
      lastClockNowMs = sessionStart;
      lastClockRealMs = nowRealFn();
      speed = 1;
      nextWakeMs = null;
      nextEventMs = null;
      pendingEvents = 0;
      dynamicsVersion = 1;
      allSignals.length = 0;
      sigMap.clear();
      broadcasts.length = 0;
      logs.length = 0;
      diagnostics.length = 0;
      paramHist.length = 0;
      paramHist.push({ t: sessionStart - 1000, ...DEFAULT_PARAMS });
      logSeq = 1;
    }

    return {
      P_MIN: DEFAULT_PARAMS.p_min,
      THETA_MAX: DEFAULT_PARAMS.theta_max,
      DAY_MS,
      HOUR_MS,
      MIN_MS,
      SUBSYSTEM_KEYS,
      get sessionStart() { return sessionStart; },
      set sessionStart(v) { sessionStart = Number(v); },
      get head() { return getHead(); },
      get speed() { return speed; },
      get nextWakeMs() { return nextWakeMs; },
      get nextEventMs() { return nextEventMs; },
      get pendingEvents() { return pendingEvents; },
      get dynamicsVersion() { return dynamicsVersion; },
      allSignals,
      broadcasts,
      logs,
      diagnostics,
      paramHist,
      ingest,
      diagnosticsForBroadcast,
      updateClock,
      reset,
      stateAt,
      rawAliveAt,
      inStageAt,
      aliveAt,
      calcP,
      calcKappa,
      calcU,
      calcTheta,
      paramsAt,
      getSignalById,
      lastBroadcastAt,
      prevBroadcastBefore,
      nextBroadcastAfter,
      sigAngle,
      truncate,
      evalPresence,
      evalKappa,
      evalUrgency,
      evalVitality,
    };
  }

  globalThis.MSubMirror = {
    createMirror,
    evalPresence,
    evalKappa,
    evalUrgency,
    evalVitality,
    DEFAULT_PARAMS,
    START_SIM_MS,
    DAY_MS,
    HOUR_MS,
    MIN_MS,
    SUBSYSTEM_KEYS,
    sigAngle,
    truncate,
  };
  globalThis.MAgentMirror = globalThis.MSubMirror;
})();
