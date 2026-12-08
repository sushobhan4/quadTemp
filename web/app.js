/* Exact Hardcoded Control Studio Frontend (Port 8785) */
(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const DEFAULT_ACT_LABELS = [
    "FL Coxa", "FL Femur", "FL Tibia",
    "FR Coxa", "FR Femur", "FR Tibia",
    "RL Coxa", "RL Femur", "RL Tibia",
    "RR Coxa", "RR Femur", "RR Tibia",
  ];

  const DEFAULT_TUNING = {
    lift_scale: 1.0,
    stride_scale: 1.0,
    swing_frac_override: 0.0,
    stance_width_scale: 1.0,
    com_bx_mm: 0.0,
    com_by_mm: 0.0,
    roll_trim_deg: 0.0,
    pitch_trim_deg: 0.0,
    imu_gain: 1.0,
  };

  let playing = true;
  let autoShowcase = false;
  let presetsSeeded = false;
  let streamAttached = false;
  let draggingRange = false;
  let pendingPost = null;

  const heldKeys = new Set();

  function syncSlider(el, labelEl, formatter) {
    if (!el) return;
    const min = Number(el.min || 0);
    const max = Number(el.max || 100);
    const val = Number(el.value || 0);
    const span = Math.max(1e-6, max - min);
    const pct = Math.max(0, Math.min(100, ((val - min) / span) * 100));
    el.style.setProperty("--attr-min", String(min));
    el.style.setProperty("--attr-max", String(max));
    el.style.setProperty("--control-value", String(val));
    el.style.setProperty("--slider-progress", `${pct.toFixed(2)}%`);
    const txt = formatter(val);
    el.setAttribute("aria-valuetext", txt);
    if (labelEl) labelEl.textContent = txt;
  }

  function zToMm(z) {
    if (z >= 0) return 58.514 + z * (85.800 - 58.514);
    return 58.514 + z * (58.514 - 23.000);
  }

  const sliderConfigs = [
    { id: "rng-hz", out: "val-hz", fmt: (v) => `${v.toFixed(2)} Hz` },
    { id: "rng-z", out: "val-z", fmt: (v) => `${v >= 0 ? "+" : ""}${v.toFixed(2)} (${zToMm(v).toFixed(1)} mm)` },
    { id: "rng-vx", out: "val-vx", fmt: (v) => `${v >= 0 ? "+" : ""}${v.toFixed(2)}` },
    { id: "rng-vy", out: "val-vy", fmt: (v) => `${v >= 0 ? "+" : ""}${v.toFixed(2)}` },
    { id: "rng-yaw", out: "val-yaw", fmt: (v) => `${v >= 0 ? "+" : ""}${v.toFixed(2)}` },
    { id: "rng-lift", out: "val-lift", fmt: (v) => `${v.toFixed(2)}x` },
    { id: "rng-stride", out: "val-stride", fmt: (v) => `${v.toFixed(2)}x` },
    { id: "rng-duty", out: "val-duty", fmt: (v) => (v <= 0.05 ? "Auto" : `${(v * 100).toFixed(0)}%`) },
    { id: "rng-width", out: "val-width", fmt: (v) => `${v.toFixed(2)}x` },
    { id: "rng-bx", out: "val-bx", fmt: (v) => `${v >= 0 ? "+" : ""}${v.toFixed(1)}` },
    { id: "rng-by", out: "val-by", fmt: (v) => `${v >= 0 ? "+" : ""}${v.toFixed(1)}` },
    { id: "rng-roll-trim", out: "val-roll-trim", fmt: (v) => `${v >= 0 ? "+" : ""}${v.toFixed(1)}°` },
    { id: "rng-pitch-trim", out: "val-pitch-trim", fmt: (v) => `${v >= 0 ? "+" : ""}${v.toFixed(1)}°` },
    { id: "rng-imu", out: "val-imu", fmt: (v) => `${v.toFixed(2)}x` },
    { id: "rng-speed", out: "val-speed", fmt: (v) => `${v.toFixed(2)}x` },
  ];

  function refreshAllSliderVisuals() {
    sliderConfigs.forEach((c) => syncSlider($(c.id), $(c.out), c.fmt));
  }

  async function postControl(payload) {
    try {
      const resp = await fetch("/api/control", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (resp.ok) {
        const state = await resp.json();
        renderTelemetry(state);
      }
    } catch (err) {
      $("status-msg").textContent = `Connection issue: ${err}`;
    }
  }

  function buildCommandPayload() {
    return {
      cmd: {
        vx: Number($("rng-vx").value),
        vy: Number($("rng-vy").value),
        yaw: Number($("rng-yaw").value),
        z: Number($("rng-z").value),
        gait_hz: Number($("rng-hz").value),
      },
    };
  }

  function buildTuningPayload() {
    return {
      sim_speed: Number($("rng-speed").value),
      tuning: {
        lift_scale: Number($("rng-lift").value),
        stride_scale: Number($("rng-stride").value),
        swing_frac_override: Number($("rng-duty").value),
        stance_width_scale: Number($("rng-width").value),
        com_bx_mm: Number($("rng-bx").value),
        com_by_mm: Number($("rng-by").value),
        roll_trim_deg: Number($("rng-roll-trim").value),
        pitch_trim_deg: Number($("rng-pitch-trim").value),
        imu_gain: Number($("rng-imu").value),
      },
    };
  }

  function schedulePost(kind) {
    if (pendingPost) clearTimeout(pendingPost);
    pendingPost = setTimeout(() => {
      pendingPost = null;
      postControl(kind === "cmd" ? buildCommandPayload() : buildTuningPayload());
    }, 15);
  }

  /* ---------- Wire Slider Inputs ---------- */
  ["rng-hz", "rng-z", "rng-vx", "rng-vy", "rng-yaw"].forEach((id) => {
    const el = $(id);
    el.addEventListener("pointerdown", () => { draggingRange = true; });
    el.addEventListener("pointerup", () => { draggingRange = false; });
    el.addEventListener("input", () => {
      refreshAllSliderVisuals();
      schedulePost("cmd");
    });
    el.addEventListener("change", () => {
      draggingRange = false;
      refreshAllSliderVisuals();
      postControl(buildCommandPayload());
    });
  });

  ["rng-lift", "rng-stride", "rng-duty", "rng-width", "rng-bx", "rng-by", "rng-roll-trim", "rng-pitch-trim", "rng-imu", "rng-speed"].forEach((id) => {
    const el = $(id);
    el.addEventListener("pointerdown", () => { draggingRange = true; });
    el.addEventListener("pointerup", () => { draggingRange = false; });
    el.addEventListener("input", () => {
      refreshAllSliderVisuals();
      schedulePost("tuning");
    });
    el.addEventListener("change", () => {
      draggingRange = false;
      refreshAllSliderVisuals();
      postControl(buildTuningPayload());
    });
  });

  /* ---------- Presets, Buttons & D-Pad ---------- */
  document.querySelectorAll("[data-hz]").forEach((btn) => {
    btn.addEventListener("click", () => {
      $("rng-hz").value = btn.dataset.hz;
      refreshAllSliderVisuals();
      postControl(buildCommandPayload());
    });
  });

  document.querySelectorAll("[data-z]").forEach((btn) => {
    btn.addEventListener("click", () => {
      $("rng-z").value = btn.dataset.z;
      refreshAllSliderVisuals();
      postControl(buildCommandPayload());
    });
  });

  document.querySelectorAll("[data-set-yaw]").forEach((btn) => {
    btn.addEventListener("click", () => {
      $("rng-yaw").value = btn.dataset.setYaw;
      refreshAllSliderVisuals();
      postControl(buildCommandPayload());
    });
  });

  document.querySelectorAll(".dpad").forEach((btn) => {
    btn.addEventListener("click", () => {
      $("rng-vx").value = btn.dataset.vx;
      $("rng-vy").value = btn.dataset.vy;
      if (btn.dataset.yaw !== undefined) $("rng-yaw").value = btn.dataset.yaw;
      refreshAllSliderVisuals();
      postControl(buildCommandPayload());
    });
  });

  $("btn-zero-cmd").addEventListener("click", () => {
    $("rng-vx").value = "0";
    $("rng-vy").value = "0";
    $("rng-yaw").value = "0";
    refreshAllSliderVisuals();
    postControl(buildCommandPayload());
  });

  $("sel-preset").addEventListener("change", (e) => {
    postControl({ subtrial_id: e.target.value });
  });

  $("btn-play").addEventListener("click", () => postControl({ playing: !playing }));
  $("btn-step").addEventListener("click", () => postControl({ step_once: true }));
  $("btn-reset").addEventListener("click", () => postControl({ reset: true }));
  $("btn-showcase").addEventListener("click", () => postControl({ auto_showcase: !autoShowcase }));
  $("btn-reset-tune").addEventListener("click", () => {
    $("rng-speed").value = "1.00";
    postControl({ reset_tuning: true, sim_speed: 1.0 });
  });

  $("chk-discrete").addEventListener("change", (e) => postControl({ discrete_cmd: e.target.checked }));
  $("chk-follow").addEventListener("change", (e) => postControl({ follow_robot: e.target.checked }));
  $("chk-shadows").addEventListener("change", (e) => postControl({ show_shadows: e.target.checked }));
  $("chk-auto-bump").addEventListener("change", (e) => postControl({ auto_bump: e.target.checked }));
  $("btn-cam-reset").addEventListener("click", () => postControl({ camera: { reset: true } }));

  document.querySelectorAll(".bump-btn").forEach((btn) => {
    btn.addEventListener("click", () => postControl({ bump: btn.dataset.bump }));
  });

  /* ---------- Interactive 3D Viewport Mouse Orbit / Pan / Zoom ---------- */
  const vp = $("sim-viewport");
  let dragMode = null;
  let lastPx = 0;
  let lastPy = 0;
  let camThrottle = 0;

  vp.addEventListener("contextmenu", (e) => e.preventDefault());
  vp.addEventListener("pointerdown", (e) => {
    dragMode = (e.button === 2 || e.shiftKey) ? "pan" : "orbit";
    lastPx = e.clientX;
    lastPy = e.clientY;
    vp.setPointerCapture(e.pointerId);
  });
  vp.addEventListener("pointermove", (e) => {
    if (!dragMode) return;
    const dx = e.clientX - lastPx;
    const dy = e.clientY - lastPy;
    lastPx = e.clientX;
    lastPy = e.clientY;
    const now = performance.now();
    if (now - camThrottle < 30) return;
    camThrottle = now;
    if (dragMode === "orbit") {
      postControl({ camera: { delta_azimuth: -dx * 0.45, delta_elevation: dy * 0.35 } });
    } else {
      postControl({ camera: { delta_pan: [-dx * 0.0025, dy * 0.0025] } });
    }
  });
  vp.addEventListener("pointerup", () => { dragMode = null; });
  vp.addEventListener("wheel", (e) => {
    e.preventDefault();
    postControl({ camera: { delta_distance: e.deltaY * 0.00045 } });
  }, { passive: false });

  /* ---------- Keyboard Controls (Optional via WASD Checkbox) ---------- */
  function applyKeyboard() {
    if (!$("chk-kbd").checked) return;
    const vx = (heldKeys.has("KeyW") ? 1 : 0) - (heldKeys.has("KeyS") ? 1 : 0);
    const vy = (heldKeys.has("KeyA") ? 1 : 0) - (heldKeys.has("KeyD") ? 1 : 0);
    const yaw = (heldKeys.has("ArrowLeft") ? 1 : 0) - (heldKeys.has("ArrowRight") ? 1 : 0);
    $("rng-vx").value = String(vx);
    $("rng-vy").value = String(vy);
    $("rng-yaw").value = String(yaw);
    refreshAllSliderVisuals();
    postControl(buildCommandPayload());
  }

  window.addEventListener("keydown", (e) => {
    if (!$("chk-kbd").checked) return;
    if (["INPUT", "SELECT", "TEXTAREA"].includes(document.activeElement?.tagName || "")) return;
    if (["KeyW", "KeyA", "KeyS", "KeyD", "ArrowLeft", "ArrowRight"].includes(e.code)) {
      e.preventDefault();
      if (!heldKeys.has(e.code)) {
        heldKeys.add(e.code);
        applyKeyboard();
      }
    } else if (e.code === "KeyQ" || e.code === "KeyE") {
      const z = Number($("rng-z").value) + (e.code === "KeyE" ? 0.1 : -0.1);
      $("rng-z").value = String(Math.max(-1, Math.min(1, z)));
      refreshAllSliderVisuals();
      postControl(buildCommandPayload());
    } else if (e.code === "BracketLeft" || e.code === "BracketRight") {
      const hz = Number($("rng-hz").value) + (e.code === "BracketRight" ? 0.1 : -0.1);
      $("rng-hz").value = String(Math.max(0.6, Math.min(Number($("rng-hz").max), hz)));
      refreshAllSliderVisuals();
      postControl(buildCommandPayload());
    }
  });

  window.addEventListener("keyup", (e) => {
    if (heldKeys.delete(e.code)) applyKeyboard();
  });

  /* ---------- Physical Gamepad API Adapter ---------- */
  let activeGamepadIndex = null;
  let gpOffsets = {};
  let gpWasActive = false;
  let gpLastSent = { vx: 0, vy: 0, yaw: 0 };
  let gpLastPostAt = 0;

  function gpConnectedList() {
    if (typeof navigator.getGamepads !== "function") return [];
    const raw = navigator.getGamepads() || [];
    const out = [];
    for (let i = 0; i < raw.length; i += 1) {
      if (raw[i] && raw[i].connected) out.push(raw[i]);
    }
    return out;
  }

  function refreshGamepadSelect() {
    const sel = $("sel-gamepad");
    if (!sel) return;
    const list = gpConnectedList();
    if (list.length === 0) {
      activeGamepadIndex = null;
      const opt = document.createElement("option");
      opt.value = "";
      opt.textContent = "No gamepad detected";
      sel.replaceChildren(opt);
      $("gp-status").textContent = "No gamepad";
      return;
    }
    if (activeGamepadIndex === null || !list.some((g) => g.index === activeGamepadIndex)) {
      activeGamepadIndex = list[0].index;
    }
    const opts = list.map((g) => {
      const opt = document.createElement("option");
      opt.value = String(g.index);
      const shortId = String(g.id || `Gamepad ${g.index}`).slice(0, 34);
      opt.textContent = `[${g.index}] ${shortId}`;
      opt.selected = g.index === activeGamepadIndex;
      return opt;
    });
    sel.replaceChildren(...opts);
    $("gp-status").textContent = $("chk-gp-enable").checked ? `Active #${activeGamepadIndex}` : `Paused #${activeGamepadIndex}`;
  }

  function zeroCommandFromGamepad(reasonText) {
    $("rng-vx").value = "0";
    $("rng-vy").value = "0";
    $("rng-yaw").value = "0";
    refreshAllSliderVisuals();
    gpLastSent = { vx: 0, vy: 0, yaw: 0 };
    postControl(buildCommandPayload());
    if ($("gp-live")) $("gp-live").textContent = reasonText || "axes: zeroed";
  }

  function calibrateActiveGamepad() {
    const gp = gpConnectedList().find((g) => g.index === activeGamepadIndex);
    if (!gp) {
      $("gp-status").textContent = "No gamepad";
      return;
    }
    gpOffsets[gp.index] = Array.from(gp.axes || [], (v) => Number(v || 0));
    $("gp-status").textContent = `Calibrated #${gp.index}`;
  }

  function shapeGamepadAxis(rawVal, offset, dz, inv) {
    let v = (Number(rawVal || 0) - Number(offset || 0)) * (inv ? -1 : 1);
    const av = Math.abs(v);
    if (av <= dz) return 0;
    const norm = Math.min(1, (av - dz) / Math.max(0.05, 1.0 - dz));
    const curved = norm * (0.65 + 0.35 * norm);
    return Math.round(Math.sign(v) * curved * 100) / 100;
  }

  function pollGamepadLoop() {
    const enabled = Boolean($("chk-gp-enable")?.checked);
    const gp = enabled ? gpConnectedList().find((g) => g.index === activeGamepadIndex) : null;

    if (!gp) {
      if (gpWasActive) {
        gpWasActive = false;
        zeroCommandFromGamepad(enabled ? "axes: disconnected -> 0" : "axes: disabled -> 0");
        refreshGamepadSelect();
      }
      if (gpConnectedList().length > 0 || gpWasActive) {
        requestAnimationFrame(pollGamepadLoop);
      }
      return;
    }

    gpWasActive = true;
    const dz = Number($("rng-gp-dz")?.value || 0.08);
    const off = gpOffsets[gp.index] || [];
    const axVx = Number($("sel-gp-ax-vx")?.value || 1);
    const axVy = Number($("sel-gp-ax-vy")?.value || 0);
    const axYaw = Number($("sel-gp-ax-yaw")?.value || 2);

    const vx = shapeGamepadAxis(gp.axes[axVx], off[axVx], dz, Boolean($("chk-gp-inv-vx")?.checked));
    const vy = shapeGamepadAxis(gp.axes[axVy], off[axVy], dz, Boolean($("chk-gp-inv-vy")?.checked));
    const yaw = shapeGamepadAxis(gp.axes[axYaw], off[axYaw], dz, Boolean($("chk-gp-inv-yaw")?.checked));

    if ($("gp-live")) {
      $("gp-live").textContent = `vx=${vx >= 0 ? "+" : ""}${vx.toFixed(2)}  vy=${vy >= 0 ? "+" : ""}${vy.toFixed(2)}  yaw=${yaw >= 0 ? "+" : ""}${yaw.toFixed(2)}`;
    }

    const changed =
      Math.abs(vx - gpLastSent.vx) >= 0.015 ||
      Math.abs(vy - gpLastSent.vy) >= 0.015 ||
      Math.abs(yaw - gpLastSent.yaw) >= 0.015;
    const returnedZero =
      vx === 0 && vy === 0 && yaw === 0 &&
      (gpLastSent.vx !== 0 || gpLastSent.vy !== 0 || gpLastSent.yaw !== 0);
    const now = performance.now();

    if (returnedZero || (changed && now - gpLastPostAt >= 33)) {
      gpLastPostAt = now;
      gpLastSent = { vx, vy, yaw };
      $("rng-vx").value = String(vx);
      $("rng-vy").value = String(vy);
      $("rng-yaw").value = String(yaw);
      refreshAllSliderVisuals();
      postControl(buildCommandPayload());
    }

    requestAnimationFrame(pollGamepadLoop);
  }

  if ($("sel-gamepad")) {
    $("sel-gamepad").addEventListener("change", (e) => {
      activeGamepadIndex = e.target.value === "" ? null : Number(e.target.value);
      refreshGamepadSelect();
      requestAnimationFrame(pollGamepadLoop);
    });
    $("btn-gp-cal").addEventListener("click", calibrateActiveGamepad);
    $("chk-gp-enable").addEventListener("change", (e) => {
      if (!e.target.checked && gpWasActive) {
        gpWasActive = false;
        zeroCommandFromGamepad("axes: disabled -> 0");
      }
      refreshGamepadSelect();
      if (e.target.checked) requestAnimationFrame(pollGamepadLoop);
    });
    $("rng-gp-dz").addEventListener("input", (e) => {
      const val = Number(e.target.value || 0).toFixed(2);
      $("lbl-gp-dz").textContent = val;
      e.target.setAttribute("aria-valuetext", `${val} deadzone`);
    });
    window.addEventListener("gamepadconnected", (e) => {
      if (activeGamepadIndex === null) activeGamepadIndex = e.gamepad.index;
      refreshGamepadSelect();
      requestAnimationFrame(pollGamepadLoop);
    });
    window.addEventListener("gamepaddisconnected", (e) => {
      if (e.gamepad.index === activeGamepadIndex) {
        activeGamepadIndex = null;
        if (gpWasActive) {
          gpWasActive = false;
          zeroCommandFromGamepad("axes: disconnected -> 0");
        }
      }
      refreshGamepadSelect();
    });
    refreshGamepadSelect();
  }

  /* ---------- Render SVG Velocity + Angular Velocity Trace ---------- */
  function renderSpeedChart(history) {
    const svg = $("speed-svg");
    if (!svg) return;
    const W = 600, H = 185, PL = 38, PR = 12, PT = 14, PB = 22;
    const iw = W - PL - PR;
    const ih = H - PT - PB;
    const ym = PT + ih * 0.5;

    const linScale = 0.25; // +-0.25 m/s mapped to +-half height
    const yawScale = 1.60; // +-1.60 rad/s mapped to +-half height

    const yLin = (v) => ym - Math.max(-1, Math.min(1, v / linScale)) * (ih * 0.48);
    const yYaw = (r) => ym - Math.max(-1, Math.min(1, r / yawScale)) * (ih * 0.48);

    let out = `
      <line x1="${PL}" y1="${PT}" x2="${PL}" y2="${H - PB}" stroke="currentColor" stroke-opacity="0.22"/>
      <line x1="${PL}" y1="${ym}" x2="${W - PR}" y2="${ym}" stroke="currentColor" stroke-opacity="0.32" stroke-dasharray="4 4"/>
      <text x="4" y="${PT + 9}" font-size="10" fill="currentColor" opacity="0.65">+0.25</text>
      <text x="4" y="${ym + 3}" font-size="10" fill="currentColor" opacity="0.65">0.00</text>
      <text x="4" y="${H - PB}" font-size="10" fill="currentColor" opacity="0.65">-0.25</text>
    `;

    if (history && history.length >= 2) {
      const n = history.length;
      const pts = (fn) => history.map((p, i) => `${(PL + (i / (n - 1)) * iw).toFixed(1)},${fn(p).toFixed(1)}`).join(" ");
      out += `<polyline fill="none" stroke="#10a372" stroke-opacity="0.45" stroke-width="1.5" stroke-dasharray="4 3" points="${pts((p) => yLin(p.tvx))}"/>`;
      out += `<polyline fill="none" stroke="#f59e0b" stroke-opacity="0.45" stroke-width="1.5" stroke-dasharray="4 3" points="${pts((p) => yYaw(p.tyaw_rps))}"/>`;
      out += `<polyline fill="none" stroke="#10a372" stroke-width="2.2" points="${pts((p) => yLin(p.vx))}"/>`;
      out += `<polyline fill="none" stroke="#3b82f6" stroke-width="2.0" points="${pts((p) => yLin(p.vy))}"/>`;
      out += `<polyline fill="none" stroke="#f59e0b" stroke-width="2.2" points="${pts((p) => yYaw(p.yaw_rps))}"/>`;
    }
    svg.innerHTML = out;
  }

  /* ---------- Telemetry Renderer ---------- */
  function renderTelemetry(st) {
    if (!st) return;
    playing = Boolean(st.playing);
    autoShowcase = Boolean(st.auto_showcase);

    $("btn-play").textContent = playing ? "Pause Sim" : "Play Sim";
    $("btn-showcase").setAttribute("aria-pressed", autoShowcase ? "true" : "false");
    $("btn-showcase").textContent = autoShowcase ? "Showcase ON" : "Auto Showcase (17)";

    if (!presetsSeeded && Array.isArray(st.presets) && st.presets.length > 0) {
      const sel = $("sel-preset");
      st.presets.forEach((p) => {
        const opt = document.createElement("option");
        opt.value = p.id;
        opt.textContent = `${p.id} (cmd=[${p.cmd.join(",")}] @ ${p.gait_hz.toFixed(2)}Hz)`;
        sel.appendChild(opt);
      });
      presetsSeeded = true;
    }

    $("regime-pill").textContent = st.gait_regime || "STAND";
    $("preset-pill").textContent = st.active_preset || "manual";
    $("hz-regime-note").textContent = `${Number(st.cmd?.gait_hz || 2).toFixed(2)} Hz · ${(st.cmd?.gait_hz || 2) < 0.8 ? "Crawl" : "Trot"}`;
    $("bump-pill").textContent = st.bump_active ? "PUSH ACTIVE" : "Ready";
    $("bump-pill").className = st.bump_active ? "pill amber" : "pill muted";

    $("fps-pill").textContent = playing ? `${Number(st.fps || 0).toFixed(1)} FPS` : "Paused";
    $("rew-pill").textContent = `Step ${Number(st.step_reward || 0) >= 0 ? "+" : ""}${Number(st.step_reward || 0).toFixed(2)} | Ep ${Number(st.ep_reward || 0) >= 0 ? "+" : ""}${Number(st.ep_reward || 0).toFixed(1)}`;

    const tr = st.trunk || {};
    $("pos-pill").textContent = `pos (${Number(tr.x_m || 0).toFixed(2)}, ${Number(tr.y_m || 0).toFixed(2)}) m`;
    $("phase-pill").textContent = `phase ${Number(st.gait_phase || 0).toFixed(2)}`;

    const sgn = (v, d = 3) => `${v >= 0 ? "+" : ""}${Number(v).toFixed(d)}`;
    const vxM = Number(tr.vx_mps || 0);
    const vyM = Number(tr.vy_mps || 0);
    const spdM = Number(tr.speed_mps || 0);
    const tvxM = Number(tr.target_vx_mps || 0);
    const tvyM = Number(tr.target_vy_mps || 0);

    const vxCm = Number(tr.vx_cmps ?? vxM * 100);
    const vyCm = Number(tr.vy_cmps ?? vyM * 100);
    const spdCm = Number(tr.speed_cmps ?? spdM * 100);
    const tvxCm = Number(tr.target_vx_cmps ?? tvxM * 100);
    const tvyCm = Number(tr.target_vy_cmps ?? tvyM * 100);
    const tspdCm = Number(tr.target_speed_cmps ?? Math.hypot(tvxCm, tvyCm));

    $("m-vx").textContent = `${sgn(vxCm, 1)} cm/s`;
    $("m-tvx").textContent = `target ${sgn(tvxCm, 1)} cm/s (${sgn(tvxM, 3)} m/s)`;
    $("m-vy").textContent = `${sgn(vyCm, 1)} cm/s`;
    $("m-tvy").textContent = `target ${sgn(tvyCm, 1)} cm/s (${sgn(tvyM, 3)} m/s)`;
    $("m-spd").textContent = `${spdCm.toFixed(1)} cm/s`;
    $("m-spd-cm").textContent = `target ${tspdCm.toFixed(1)} cm/s (${spdM.toFixed(3)} m/s)`;

    const yr = Number(tr.yaw_rate_rps || 0);
    const yrd = Number(tr.yaw_rate_dps || 0);
    const tyr = Number(tr.target_yaw_rps || 0);
    const tyrd = Number(tr.target_yaw_dps ?? (tyr * 180) / Math.PI);
    $("m-yr").textContent = `${sgn(yrd, 1)} °/s`;
    $("m-yr-deg").textContent = `target ${sgn(tyrd, 1)} °/s (${sgn(yr, 2)} rad/s)`;

    $("m-rp-rate").textContent = `${sgn(tr.roll_rate_dps || 0, 1)} / ${sgn(tr.pitch_rate_dps || 0, 1)} °/s`;
    $("m-rpy").textContent = `att ${sgn(tr.roll_deg || 0, 1)}° / ${sgn(tr.pitch_deg || 0, 1)}° / ${Number(tr.yaw_deg || 0).toFixed(0)}°`;
    $("m-z").textContent = `${Number(tr.z_mm || 58.5).toFixed(1)} mm`;
    $("m-pos").textContent = `x=${Number(tr.x_m || 0).toFixed(2)}m y=${Number(tr.y_m || 0).toFixed(2)}m`;

    if (!draggingRange && st.cmd) {
      $("rng-vx").value = Number(st.cmd.vx ?? 0).toFixed(2);
      $("rng-vy").value = Number(st.cmd.vy ?? 0).toFixed(2);
      $("rng-yaw").value = Number(st.cmd.yaw ?? 0).toFixed(2);
      $("rng-z").value = Number(st.cmd.z ?? 0).toFixed(2);
      $("rng-hz").value = Number(st.cmd.gait_hz ?? 2.0).toFixed(2);
    }
    if (!draggingRange && st.tuning) {
      $("rng-lift").value = Number(st.tuning.lift_scale ?? 1.0).toFixed(2);
      $("rng-stride").value = Number(st.tuning.stride_scale ?? 1.0).toFixed(2);
      $("rng-duty").value = Number(st.tuning.swing_frac_override ?? 0.0).toFixed(2);
      $("rng-width").value = Number(st.tuning.stance_width_scale ?? 1.0).toFixed(2);
      $("rng-bx").value = Number(st.tuning.com_bx_mm ?? 0.0).toFixed(1);
      $("rng-by").value = Number(st.tuning.com_by_mm ?? 0.0).toFixed(1);
      $("rng-roll-trim").value = Number(st.tuning.roll_trim_deg ?? 0.0).toFixed(1);
      $("rng-pitch-trim").value = Number(st.tuning.pitch_trim_deg ?? 0.0).toFixed(1);
      $("rng-imu").value = Number(st.tuning.imu_gain ?? 1.0).toFixed(2);
      $("rng-speed").value = Number(st.sim_speed ?? 1.0).toFixed(2);
    }
    if (!draggingRange) refreshAllSliderVisuals();

    $("chk-discrete").checked = Boolean(st.discrete_cmd);
    $("chk-follow").checked = Boolean(st.follow_robot);
    $("chk-shadows").checked = Boolean(st.show_shadows);
    $("chk-auto-bump").checked = Boolean(st.auto_bump);
    if ($("sel-preset").value !== (st.active_preset || "manual") && presetsSeeded) {
      $("sel-preset").value = st.active_preset || "manual";
    }

    const fc = st.foot_clear_mm || [0, 0, 0, 0];
    const tc = st.touch || [true, true, true, true];
    const feet = st.feet || [];
    const [bandLo, , bandHi] = st.peak_band_mm || [10.0, 20.0, 25.0];

    ["fl", "fr", "rl", "rr"].forEach((k, idx) => {
      const curMm = Number(fc[idx] || 0);
      const planted = Boolean(tc[idx]) || curMm <= 0.4;
      const foot = feet[idx] || {};
      const swings = Number(foot.swings || 0);
      const peakMm = Number(foot.peak_mm || 0);
      const slipMm = Number(foot.slip_mm || 0);
      const missed = Number(foot.missed || 0);
      const noStance = Number(foot.no_stance || 0);
      const outside = Number(foot.outside || 0);

      const curEl = $(`cur-${k}`);
      if (curEl) {
        curEl.textContent = planted ? `Planted (${curMm.toFixed(1)} mm)` : `Swing ${curMm.toFixed(1)} mm`;
        curEl.className = `cur-badge ${planted ? "planted" : "swing"}`;
      }

      const barMm = swings > 0 ? peakMm : curMm;
      const pct = Math.max(0, Math.min(100, (barMm / 40.0) * 100));
      const inBand = swings > 0 && peakMm >= bandLo && peakMm <= bandHi;
      const outBand = swings > 0 && !inBand;

      const barEl = $(`bar-${k}`);
      if (barEl) {
        barEl.style.inlineSize = `${pct.toFixed(1)}%`;
        barEl.className = `band-fill${outBand ? " out-band" : ""}`;
      }

      const peakEl = $(`peak-${k}`);
      if (peakEl) {
        peakEl.textContent = swings > 0 ? `peak ${peakMm.toFixed(1)} mm` : "peak -- mm";
        peakEl.className = `peak-readout${inBand ? " in-band" : outBand ? " out-band" : ""}`;
      }

      const slipEl = $(`slip-${k}`);
      if (slipEl) slipEl.textContent = `${slipMm.toFixed(1)} mm/st`;

      const missEl = $(`miss-${k}`);
      if (missEl) {
        if (missed > 0 || noStance > 0) {
          missEl.textContent = `MISS ${missed + noStance}`;
          missEl.className = "miss-badge warn";
        } else if (outside > 0 && swings > 0) {
          missEl.textContent = `OUT ${outside}`;
          missEl.className = "miss-badge warn";
        } else {
          missEl.textContent = swings > 0 ? `OK (${swings})` : "OK";
          missEl.className = "miss-badge ok";
        }
      }
    });

    const labels = st.act_labels || DEFAULT_ACT_LABELS;
    const degs = st.servo_deg || [];
    if (degs.length === 12) {
      const cells = degs.map((d, i) => {
        const cell = document.createElement("div");
        cell.className = "servo-cell";
        const sp = document.createElement("span");
        sp.textContent = String(labels[i] || i);
        const stg = document.createElement("strong");
        stg.className = "mono";
        stg.textContent = `${Number(d).toFixed(1)}°`;
        cell.replaceChildren(sp, stg);
        return cell;
      });
      $("servo-grid").replaceChildren(...cells);
    }

    renderSpeedChart(st.history);
  }

  async function pollState() {
    try {
      const r = await fetch("/api/state", { cache: "no-store" });
      if (r.ok) renderTelemetry(await r.json());
    } catch {
      /* ignore transient poll error */
    }
  }

  function init() {
    refreshAllSliderVisuals();
    if (!streamAttached) {
      $("sim-stream").src = `/stream.mjpg?t=${Date.now()}`;
      streamAttached = true;
    }
    pollState();
    setInterval(pollState, 160);
  }

  init();
})();
