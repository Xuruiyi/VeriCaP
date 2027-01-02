/**
 * VeriCaP — Modern 5-Axis Robotics Showcase Engine
 * Modular JSON lazy loading (+ file:// fallback), viewport video pause,
 * and 20 Hz master-clock multi-camera synchronization.
 */
(function () {
  "use strict";

  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));
  const FPS = 20;
  const FRAME_DT = 1 / FPS;
  const prefersReduced =
    window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  function esc(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function fmtRate(val) {
    return val === null || val === undefined ? "—" : `${Number(val).toFixed(1)}%`;
  }

  let toastTimer = null;
  function showToast(msg) {
    const el = $("#toast");
    if (!el) return;
    el.textContent = msg;
    el.hidden = false;
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => {
      el.hidden = true;
    }, 2800);
  }

  async function copyText(text, msg) {
    try {
      if (navigator.clipboard && navigator.clipboard.writeText) {
        await navigator.clipboard.writeText(text);
      } else {
        const ta = document.createElement("textarea");
        ta.value = text;
        ta.style.position = "fixed";
        ta.style.opacity = "0";
        document.body.appendChild(ta);
        ta.select();
        document.execCommand("copy");
        document.body.removeChild(ta);
      }
      showToast(msg || "Copied.");
    } catch (_) {
      showToast("Select and copy manually.");
    }
  }

  /* --------------------------------------------------------------------------
   * Modular Data Loader (HTTP lazy fetch + file:// fallback)
   * ------------------------------------------------------------------------ */
  const cache = new Map();
  let bundlePromise = null;

  function loadBundle() {
    if (window.__VERICAP_FILE_BUNDLE__) return Promise.resolve(window.__VERICAP_FILE_BUNDLE__);
    if (bundlePromise) return bundlePromise;
    bundlePromise = new Promise((resolve, reject) => {
      const s = document.createElement("script");
      s.src = "data/file-fallback.js";
      s.onload = () => resolve(window.__VERICAP_FILE_BUNDLE__ || {});
      s.onerror = () => reject(new Error("Missing data/file-fallback.js"));
      document.head.appendChild(s);
    });
    return bundlePromise;
  }

  async function loadJson(relPath) {
    if (cache.has(relPath)) return cache.get(relPath);
    const key = relPath === "manifest.json" ? "manifest" : relPath;
    if (window.location.protocol === "file:") {
      const b = await loadBundle();
      cache.set(relPath, b[key]);
      return b[key];
    }
    try {
      const r = await fetch(`data/${relPath}`);
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      const json = await r.json();
      cache.set(relPath, json);
      return json;
    } catch (err) {
      const b = await loadBundle();
      if (key in b) {
        cache.set(relPath, b[key]);
        return b[key];
      }
      throw err;
    }
  }

  /* --------------------------------------------------------------------------
   * Viewport-Aware Autoplay Controller
   * ------------------------------------------------------------------------ */
  const vidObs =
    "IntersectionObserver" in window
      ? new IntersectionObserver(
          (entries) => {
            entries.forEach((e) => {
              const v = e.target;
              if (v.dataset.autoPlay !== "true" || prefersReduced) return;
              if (e.isIntersecting) v.play().catch(() => {});
              else if (!v.paused) v.pause();
            });
          },
          { threshold: 0.2 }
        )
      : null;

  function watchVideo(v, enabled) {
    if (!v) return;
    v.dataset.autoPlay = enabled ? "true" : "false";
    if (vidObs) vidObs.observe(v);
    else if (enabled && !prefersReduced) v.play().catch(() => {});
  }

  /* --------------------------------------------------------------------------
   * Master-Clock Multi-Camera Sync (20 Hz ±1 frame stepping)
   * ------------------------------------------------------------------------ */
  function attachSync({ getVideos, playBtn, restartBtn, prevF, nextF, scrub, timeEl, speedEl, labels }) {
    let rate = speedEl ? Number(speedEl.value) || 1 : 1;
    let dragging = false;
    let raf = null;

    const list = () => getVideos().filter(Boolean);

    function refresh() {
      const vids = list();
      const m = vids[0];
      if (!m) return;
      const t = m.currentTime || 0;
      const dur = Number.isFinite(m.duration) && m.duration > 0 ? m.duration : 0;
      if (timeEl) timeEl.textContent = dur ? `${t.toFixed(2)} / ${dur.toFixed(2)} s` : `${t.toFixed(2)} s`;
      if (scrub && !dragging && dur > 0) scrub.value = String(Math.round((t / dur) * 1000));
      for (let i = 1; i < vids.length; i += 1) {
        if (Math.abs((vids[i].currentTime || 0) - t) > 0.12 && vids[i].readyState >= 2) {
          try {
            vids[i].currentTime = Math.min(t, vids[i].duration || t);
          } catch (_) {}
        }
      }
    }

    function updateBtn() {
      if (!playBtn) return;
      const playing = list().some((v) => !v.paused);
      playBtn.textContent = playing ? labels.pause : labels.play;
    }

    function loop() {
      if (raf) cancelAnimationFrame(raf);
      const step = () => {
        refresh();
        if (list().some((v) => !v.paused)) raf = requestAnimationFrame(step);
        else raf = null;
      };
      raf = requestAnimationFrame(step);
    }

    function seek(sec) {
      list().forEach((v) => {
        const d = Number.isFinite(v.duration) && v.duration > 0 ? v.duration : sec;
        try {
          v.currentTime = Math.max(0, Math.min(sec, d));
        } catch (_) {}
      });
      refresh();
    }

    playBtn?.addEventListener("click", () => {
      const vids = list();
      const shouldPlay = vids.some((v) => v.paused);
      const t = vids[0]?.currentTime || 0;
      vids.forEach((v) => {
        v.playbackRate = rate;
        if (shouldPlay) {
          if (Math.abs(v.currentTime - t) > 0.1 && v.readyState >= 2) {
            try {
              v.currentTime = Math.min(t, v.duration || t);
            } catch (_) {}
          }
          v.play().catch(() => {});
        } else {
          v.pause();
        }
      });
      updateBtn();
      if (shouldPlay) loop();
    });

    restartBtn?.addEventListener("click", () => {
      seek(0);
      list().forEach((v) => {
        v.playbackRate = rate;
        v.play().catch(() => {});
      });
      updateBtn();
      loop();
    });

    prevF?.addEventListener("click", () => {
      const vids = list();
      vids.forEach((v) => v.pause());
      seek((vids[0]?.currentTime || 0) - FRAME_DT);
      updateBtn();
    });

    nextF?.addEventListener("click", () => {
      const vids = list();
      vids.forEach((v) => v.pause());
      seek((vids[0]?.currentTime || 0) + FRAME_DT);
      updateBtn();
    });

    scrub?.addEventListener("input", () => {
      dragging = true;
      const m = list()[0];
      if (m && Number.isFinite(m.duration) && m.duration > 0) {
        seek((Number(scrub.value) / 1000) * m.duration);
      }
    });
    scrub?.addEventListener("change", () => {
      dragging = false;
    });

    speedEl?.addEventListener("change", () => {
      rate = Number(speedEl.value) || 1;
      list().forEach((v) => {
        v.playbackRate = rate;
      });
    });

    return {
      rebind() {
        const vids = list();
        vids.forEach((v) => {
          v.playbackRate = rate;
        });
        if (vids[0]) {
          vids[0].addEventListener("loadedmetadata", refresh, { once: true });
          vids[0].addEventListener("play", () => {
            updateBtn();
            loop();
          });
          vids[0].addEventListener("pause", updateBtn);
        }
        refresh();
        updateBtn();
      },
    };
  }

  let openVideoInStudio = null;

  /* --------------------------------------------------------------------------
   * 1. Hero & Method
   * ------------------------------------------------------------------------ */
  function initHeroAndMethod(manifest) {
    const m = manifest.meta;
    document.title = m.fullTitle;
    $("#hero-eyebrow").textContent = m.eyebrow;
    $("#hero-title").innerHTML = m.heroTitleHtml;
    $("#hero-lead").textContent = m.heroLead;

    $("#nav-code-link").href = m.links.code;
    const paperEl = $("#nav-paper-link");
    if (m.links.paper) {
      paperEl.href = m.links.paper;
      paperEl.target = "_blank";
      paperEl.rel = "noopener noreferrer";
    } else {
      paperEl.addEventListener("click", (e) => {
        e.preventDefault();
        showToast("arXiv preprint coming soon.");
      });
    }

    $("#hero-affiliation").innerHTML = `
      <img src="${esc(m.affiliation.logo)}" alt="${esc(m.affiliation.name)}" width="24" height="24">
      <span>${esc(m.affiliation.name)}</span>`;

    let playing = !prefersReduced;
    const hvWrap = $("#hero-videos");
    hvWrap.innerHTML = manifest.heroVideos
      .map(
        (v) => `
        <div class="hero-vid-card" data-clip="${esc(v.clipId)}" role="button" tabindex="0" title="Inspect in Multi-View Video Theater">
          <video src="${esc(v.video)}" poster="${esc(v.poster)}" muted loop playsinline preload="metadata" aria-label="${esc(v.caption)}"></video>
          <div class="hero-vid-foot">
            <div>
              <strong>${esc(v.caption)}</strong>
              <span>${esc(v.category)}</span>
            </div>
            <span class="rate-pill">${esc(v.rate)}</span>
          </div>
        </div>`
      )
      .join("");

    $$("video", hvWrap).forEach((v) => watchVideo(v, playing));
    $$(".hero-vid-card", hvWrap).forEach((card) => {
      const go = () => openVideoInStudio && openVideoInStudio(card.dataset.clip);
      card.addEventListener("click", go);
      card.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          go();
        }
      });
    });

    const btn = $("#hero-motion-btn");
    if (!playing) btn.textContent = "▶ Play";
    btn.addEventListener("click", () => {
      playing = !playing;
      $$("video", hvWrap).forEach((v) => {
        v.dataset.autoPlay = playing ? "true" : "false";
        if (playing) v.play().catch(() => {});
        else v.pause();
      });
      btn.textContent = playing ? "Ⅱ Pause" : "▶ Play";
      btn.setAttribute("aria-pressed", String(!playing));
    });

    // Method 3 pillars
    $("#method-pillars").innerHTML = manifest.methodPillars
      .map(
        (p) => `
        <article class="pillar">
          <span class="pillar-num">${esc(p.num)}</span>
          <h3>${esc(p.title)}</h3>
          <p>${esc(p.desc)}</p>
          <div class="pillar-formula">${esc(p.formula)}</div>
        </article>`
      )
      .join("");
  }

  /* --------------------------------------------------------------------------
   * 2. Five-Axis Evaluation Hub (#evaluation) — Rate-Only Primary Cards + Details
   * ------------------------------------------------------------------------ */
  function initEvaluation(manifest) {
    const validCats = new Set(manifest.categories.map((c) => c.id));
    const urlCat = new URLSearchParams(window.location.search).get("cat");
    let activeCat = urlCat && validCats.has(urlCat) ? urlCat : "reliability";
    const cardsEl = $("#category-cards");
    const detailEl = $("#category-detail");

    function renderCards() {
      cardsEl.innerHTML = manifest.categories
        .map(
          (c) => `
          <button type="button" class="cat-card" role="tab" data-cat="${esc(c.id)}" aria-selected="${c.id === activeCat}">
            <div class="cat-head">
              <span class="cat-num">${esc(c.num)}</span>
              <h3>${esc(c.title)}</h3>
              <span class="cat-sub">${esc(c.subtitle)}</span>
            </div>
            <div class="cat-metrics">
              ${c.benchmarks
                .map(
                  (b) => `
                <div class="cat-metric-row">
                  <span class="cat-bench-name">${esc(b.name)}</span>
                  <strong class="cat-rate ${b.rate === null ? "empty" : ""}">${esc(fmtRate(b.rate))}</strong>
                </div>`
                )
                .join("")}
            </div>
          </button>`
        )
        .join("");

      $$(".cat-card", cardsEl).forEach((b) =>
        b.addEventListener("click", () => selectCategory(b.dataset.cat))
      );
    }

    async function selectCategory(catId) {
      activeCat = catId;
      renderCards();
      detailEl.innerHTML = `<p class="loading-state">Loading ${esc(catId.replace("_", " "))}...</p>`;

      try {
        if (catId === "reliability") {
          renderReliability(detailEl, await loadJson("panels/reliability.json"));
        } else if (catId === "cross_task") {
          renderCrossTask(detailEl, await loadJson("panels/cross-task.json"));
        } else {
          const ext = await loadJson("panels/external.json");
          if (catId === "cross_benchmark") renderCrossBenchmark(detailEl, ext.crossBenchmark);
          else if (catId === "cross_engine") renderCrossEngine(detailEl, ext.crossEngine);
          else renderCrossEmbodiment(detailEl, ext.crossEmbodiment);
        }
      } catch (err) {
        detailEl.innerHTML = `<p class="loading-state">Failed to load panel: ${esc(err.message)}</p>`;
      }
    }

    renderCards();
    selectCategory(activeCat);
  }

  function renderReliability(el, data) {
    let suiteFilter = "all";
    let proAxis = "task";
    let proIdx = 34;

    el.innerHTML = `
      <div class="bench-split">
        <!-- LIBERO (99.5%) -->
        <div class="bench-box full">
          <div class="bench-box-head">
            <div>
              <h4>${esc(data.libero.name)}</h4>
              <p>Standard 40-task manipulation suite across four domains</p>
            </div>
            <span class="big-rate ${data.libero.rate === null ? "empty" : ""}">${esc(fmtRate(data.libero.rate))}</span>
          </div>

          <div class="suite-rate-row">
            ${data.libero.suites
              .map(
                (s) => `
              <div class="suite-rate-card">
                <span>${esc(s.label)}</span>
                <strong>${esc(fmtRate(s.rate))}</strong>
              </div>`
              )
              .join("")}
          </div>

          <div class="mini-toolbar">
            <div class="mini-pills" id="libero-suite-pills">
              <button type="button" data-sf="all" aria-pressed="true">All Tasks</button>
              <button type="button" data-sf="l40_long" aria-pressed="false">LIBERO-10</button>
              <button type="button" data-sf="l40_goal" aria-pressed="false">LIBERO-Goal</button>
              <button type="button" data-sf="l40_object" aria-pressed="false">LIBERO-Object</button>
              <button type="button" data-sf="l40_spatial" aria-pressed="false">LIBERO-Spatial</button>
            </div>
            <span style="font-size:12px;color:var(--muted)">Click any task to watch its multi-view rollout</span>
          </div>

          <div class="task-rate-grid" id="libero-task-grid"></div>
        </div>

        <!-- LIBERO-Pro (—) -->
        <div class="bench-box full">
          <div class="bench-box-head">
            <div>
              <h4>${esc(data.liberoPro.name)}</h4>
              <p>Interim formal result · 357 of 367 completed trials passed. Each trial counts once across versions, including retests on known layouts.</p>
              <p><button type="button" class="formal-link" id="watch-formal">Watch the recorded trials</button> · <a class="formal-link" href="https://github.com/Xuruiyi/VeriCaP/tree/main/results/formal">View results</a></p>
            </div>
            <span class="big-rate ${data.liberoPro.rate === null ? "empty" : ""}">${esc(fmtRate(data.liberoPro.rate))}</span>
          </div>

          <div class="pro-axes-row" id="pro-axes-row"></div>

          <div class="pro-preview">
            <select id="pro-task-select" aria-label="Preview LIBERO-Pro template">
              ${data.liberoPro.rows
                .map(
                  (r) => `<option value="${r.idx}" ${r.idx === proIdx ? "selected" : ""}>${esc(r.shortTitle)}</option>`
                )
                .join("")}
            </select>
            <div class="pro-diff-cards" id="pro-diff-cards"></div>
          </div>
        </div>
      </div>`;

    $("#watch-formal").onclick = () => openVideoInStudio("formal_001");

    function drawLiberoGrid() {
      const list =
        suiteFilter === "all"
          ? data.libero.tasks
          : data.libero.tasks.filter((t) => t.suiteKey === suiteFilter);
      const g = $("#libero-task-grid", el);
      g.innerHTML = list
        .map(
          (t) => `
          <button type="button" class="task-rate-chip ${t.rate < 100 ? "sub100" : ""}" data-watch="${esc(t.taskId)}" title="${esc(t.fullTask)}">
            <span>${esc(t.title)}</span>
            <strong>${esc(fmtRate(t.rate))}</strong>
          </button>`
        )
        .join("");
      $$("[data-watch]", g).forEach((b) =>
        b.addEventListener("click", () => {
          if (openVideoInStudio) openVideoInStudio(b.dataset.watch);
        })
      );
    }

    function drawPro() {
      const row = data.liberoPro.rows[proIdx] || data.liberoPro.rows[0];
      const axesEl = $("#pro-axes-row", el);
      axesEl.innerHTML = data.liberoPro.axes
        .map(
          (ax) => `
          <button type="button" class="pro-axis-pill" data-pax="${esc(ax.key)}" aria-pressed="${ax.key === proAxis}">
            <span>${esc(ax.label)}</span>
            <strong>${esc(fmtRate(ax.rate))}</strong>
          </button>`
        )
        .join("");
      $$("[data-pax]", axesEl).forEach((b) =>
        b.addEventListener("click", () => {
          proAxis = b.dataset.pax;
          drawPro();
        })
      );

      const cell = row.axes[proAxis];
      const axLabel = data.liberoPro.axes.find((a) => a.key === proAxis)?.label || proAxis;
      $("#pro-diff-cards", el).innerHTML = `
        <div class="diff-card">
          <small>Original Instruction</small>
          <p>${esc(row.original)}</p>
        </div>
        <div class="diff-card ${cell.changed ? "changed" : ""}">
          <small>LIBERO-Pro · ${esc(axLabel)}</small>
          <p>${esc(cell.language)}</p>
        </div>`;
    }

    $$("#libero-suite-pills button", el).forEach((b) =>
      b.addEventListener("click", () => {
        suiteFilter = b.dataset.sf;
        $$("#libero-suite-pills button", el).forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
        drawLiberoGrid();
      })
    );
    $("#pro-task-select", el).addEventListener("change", (e) => {
      proIdx = Number(e.target.value);
      drawPro();
    });

    drawLiberoGrid();
    drawPro();
  }

  function renderCrossTask(el, data) {
    let q = "";
    el.innerHTML = `
      <div class="bench-split">
        <div class="bench-box">
          <div class="bench-box-head">
            <div>
              <h4>${esc(data.unseen.name)}</h4>
              <p>Newly composed manipulation goals authored first-shot</p>
            </div>
            <span class="big-rate">${esc(fmtRate(data.unseen.rate))}</span>
          </div>
          <div class="rate-list" id="unseen-rate-list">
            ${data.unseen.tasks
              .map(
                (t) => `
              <div class="rate-row clickable" data-watch="${esc(t.id)}" role="button" tabindex="0">
                <div class="rate-row-top">
                  <strong>${esc(t.title)}</strong>
                  <span>${esc(fmtRate(t.rate))}</span>
                </div>
                <span class="rate-row-sub">${esc(t.constraint)}</span>
                <div class="rate-bar-track"><div class="rate-bar-fill" style="width:${t.rate}%"></div></div>
              </div>`
              )
              .join("")}
          </div>
        </div>

        <div class="bench-box">
          <div class="bench-box-head">
            <div>
              <h4>${esc(data.libero90.name)}</h4>
              <p>Full 90-task cross-task benchmark</p>
            </div>
            <span class="big-rate ${data.libero90.rate === null ? "empty" : ""}">${esc(fmtRate(data.libero90.rate))}</span>
          </div>
          <div class="mini-toolbar">
            <input type="search" id="l90-q" class="mini-search" placeholder="Filter LIBERO-90 tasks...">
          </div>
          <div class="catalog-list" id="l90-catalog"></div>
        </div>
      </div>`;

    $$("[data-watch]", el).forEach((node) => {
      const go = () => openVideoInStudio && openVideoInStudio(node.dataset.watch);
      node.addEventListener("click", go);
      node.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          go();
        }
      });
    });

    function drawL90() {
      const term = q.trim().toLowerCase();
      const items = data.libero90.tasks.filter((t) => !term || t.language.toLowerCase().includes(term));
      $("#l90-catalog", el).innerHTML = items
        .map(
          (t) => `
          <div class="catalog-item">
            <span>${esc(t.language)}</span>
            <strong>${esc(fmtRate(t.rate))}</strong>
          </div>`
        )
        .join("");
    }
    $("#l90-q", el).addEventListener("input", (e) => {
      q = e.target.value;
      drawL90();
    });
    drawL90();
  }

  function renderCrossBenchmark(el, data) {
    let casaFilter = "all";
    el.innerHTML = `
      <div class="bench-split">
        <div class="bench-box">
          <div class="bench-box-head">
            <div>
              <h4>${esc(data.robosuite.name)}</h4>
              <p>Single-arm &amp; synchronized bimanual manipulation</p>
            </div>
            <span class="big-rate">${esc(fmtRate(data.robosuite.rate))}</span>
          </div>
          <div class="rate-list">
            ${data.robosuite.tasks
              .map(
                (t) => `
              <div class="rate-row clickable" data-watch="${esc(t.id)}" role="button" tabindex="0">
                <div class="rate-row-top">
                  <strong>${esc(t.title)}</strong>
                  <span>${esc(fmtRate(t.rate))}</span>
                </div>
                <span class="rate-row-sub">${esc(t.setup)}</span>
                <div class="rate-bar-track"><div class="rate-bar-fill" style="width:${t.rate}%"></div></div>
              </div>`
              )
              .join("")}
          </div>
        </div>

        <div class="bench-box">
          <div class="bench-box-head">
            <div>
              <h4>${esc(data.robocasa365.name)}</h4>
              <p>Mobile-base atomic &amp; composite kitchen manipulation</p>
            </div>
            <span class="big-rate ${data.robocasa365.rate === null ? "empty" : ""}">${esc(fmtRate(data.robocasa365.rate))}</span>
          </div>
          <div class="mini-toolbar">
            <div class="mini-pills" id="casa-pills">
              <button type="button" data-cf="all" aria-pressed="true">All</button>
              <button type="button" data-cf="Atomic" aria-pressed="false">Atomic</button>
              <button type="button" data-cf="Composite" aria-pressed="false">Composite</button>
            </div>
          </div>
          <div class="catalog-list" id="casa-catalog"></div>
        </div>
      </div>`;

    $$("[data-watch]", el).forEach((node) => {
      const go = () => openVideoInStudio && openVideoInStudio(node.dataset.watch);
      node.addEventListener("click", go);
      node.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          go();
        }
      });
    });

    function drawCasa() {
      const items =
        casaFilter === "all"
          ? data.robocasa365.tasks
          : data.robocasa365.tasks.filter((t) => t.category === casaFilter);
      $("#casa-catalog", el).innerHTML = items
        .map(
          (t) => `
          <div class="catalog-item">
            <span>${esc(t.title)}<small>${esc(t.category)}</small></span>
            <strong>${esc(fmtRate(t.rate))}</strong>
          </div>`
        )
        .join("");
    }
    $$("#casa-pills button", el).forEach((b) =>
      b.addEventListener("click", () => {
        casaFilter = b.dataset.cf;
        $$("#casa-pills button", el).forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
        drawCasa();
      })
    );
    drawCasa();
  }

  function renderCrossEngine(el, data) {
    const ms = data.maniskill3;
    el.innerHTML = `
      <div class="bench-box">
        <div class="bench-box-head">
          <div>
            <h4>${esc(ms.name)}</h4>
            <p>Physics engine transfer · ${esc(ms.engine)}</p>
          </div>
          <span class="big-rate ${ms.rate === null ? "empty" : ""}">${esc(fmtRate(ms.rate))}</span>
        </div>
        <div class="catalog-list cols-4">
          ${ms.tasks
            .map(
              (t) => `
            <div class="catalog-item">
              <span>${esc(t.title)}<small>${esc(t.family)}</small></span>
              <strong>${esc(fmtRate(t.rate))}</strong>
            </div>`
            )
            .join("")}
        </div>
      </div>`;
  }

  function renderCrossEmbodiment(el, data) {
    el.innerHTML = `
      <div class="bench-box">
        <div class="bench-box-head">
          <div>
            <h4>Robosuite Single-Arm Embodiment Transfer</h4>
            <p>Matched initial object states across distinct arm kinematics</p>
          </div>
          <div style="display:flex;gap:18px;align-items:baseline">
            <span style="font-size:13px;color:var(--muted)">IIWA <b class="big-rate ${data.iiwa.rate === null ? "empty" : ""}" style="font-size:24px;margin-left:4px">${esc(fmtRate(data.iiwa.rate))}</b></span>
            <span style="font-size:13px;color:var(--muted)">UR5e <b class="big-rate ${data.ur5e.rate === null ? "empty" : ""}" style="font-size:24px;margin-left:4px">${esc(fmtRate(data.ur5e.rate))}</b></span>
          </div>
        </div>
        <div class="clean-table-wrap">
          <table class="clean-table">
            <thead>
              <tr>
                <th>Task</th>
                <th class="num">Panda (Reference)</th>
                <th class="num">IIWA</th>
                <th class="num">UR5e</th>
              </tr>
            </thead>
            <tbody>
              ${data.tasks
                .map(
                  (t) => `
                <tr>
                  <td><strong>${esc(t.title)}</strong></td>
                  <td class="num ${t.panda === null ? "empty" : ""}">${esc(fmtRate(t.panda))}</td>
                  <td class="num ${t.iiwa === null ? "empty" : ""}">${esc(fmtRate(t.iiwa))}</td>
                  <td class="num ${t.ur5e === null ? "empty" : ""}">${esc(fmtRate(t.ur5e))}</td>
                </tr>`
                )
                .join("")}
            </tbody>
          </table>
        </div>
      </div>`;
  }

  /* --------------------------------------------------------------------------
   * 3. Verification Catches & Paired Skill Transfer (#verification)
   * ------------------------------------------------------------------------ */
  function initVerification(manifest, studio) {
    $("#verification-tiers").innerHTML = manifest.verificationTiers
      .map(
        (t) => `
        <div class="tier-step ${t.active ? "active" : ""}">
          <small>TIER ${esc(t.tier)}</small>
          <strong>${esc(t.name)}</strong>
          <p>${esc(t.desc)}</p>
        </div>`
      )
      .join("");

    // Replay Catches
    const catches = studio.auditCatches;
    let catchIdx = 0;

    function renderCatch() {
      const c = catches[catchIdx];
      const tabs = $("#catch-tabs");
      tabs.innerHTML = catches
        .map(
          (item, i) =>
            `<button type="button" data-ci="${i}" aria-pressed="${i === catchIdx}">${esc(item.shortTitle)}</button>`
        )
        .join("");
      $$("button", tabs).forEach((b) =>
        b.addEventListener("click", () => {
          catchIdx = Number(b.dataset.ci);
          renderCatch();
        })
      );

      $("#catch-stage").innerHTML = `
        <div class="catch-videos">
          ${c.cameras
            .map(
              (cam, ci) => `
            <div class="vid-frame">
              <video src="${esc(cam.src)}" ${ci === 0 ? `poster="${esc(c.thumb)}"` : ""} muted loop playsinline controls preload="metadata" aria-label="${esc(c.title)} — ${esc(cam.name)}"></video>
              <div class="vid-cap"><span>${esc(cam.name)}</span><span>${esc(c.rateLabel)}</span></div>
            </div>`
            )
            .join("")}
        </div>
        <div class="catch-card">
          <div class="verdict-row">
            <span class="v-badge warn">${esc(c.nativeVerdict)}</span>
            <span class="v-badge fail">${esc(c.replayVerdict)}</span>
          </div>
          <h4>${esc(c.title)}</h4>
          <p>${esc(c.summary)}</p>
          <button type="button" class="link-btn" data-open="${esc(c.id)}">Open in Video Theater</button>
        </div>`;

      $$("#catch-stage video").forEach((v) => watchVideo(v, !prefersReduced));
      $("[data-open]", $("#catch-stage"))?.addEventListener("click", (e) => {
        if (openVideoInStudio) openVideoInStudio(e.currentTarget.dataset.open);
      });
    }
    renderCatch();

    // Paired Skill Transfer
    const pairs = studio.pairedRescues;
    let pairIdx = 0;

    const pairSync = attachSync({
      getVideos: () => $$("#paired-videos video"),
      playBtn: $("#paired-play"),
      restartBtn: $("#paired-restart"),
      prevF: $("#paired-prev-f"),
      nextF: $("#paired-next-f"),
      scrub: $("#paired-scrub"),
      timeEl: $("#paired-time"),
      labels: { play: "▶ Play", pause: "Ⅱ Pause" },
    });

    function renderPair() {
      const p = pairs[pairIdx];
      const tabs = $("#paired-tabs");
      tabs.innerHTML = pairs
        .map(
          (item, i) =>
            `<button type="button" data-pi="${i}" aria-pressed="${i === pairIdx}">${esc(item.tab)}</button>`
        )
        .join("");
      $$("button", tabs).forEach((b) =>
        b.addEventListener("click", () => {
          pairIdx = Number(b.dataset.pi);
          renderPair();
        })
      );

      $("#paired-title").textContent = p.title;
      $("#paired-desc").textContent = p.description;
      $("#paired-videos").innerHTML = `
        <div class="vid-frame">
          <video src="${esc(p.baselineVideo)}" poster="${esc(p.baselinePoster)}" muted loop playsinline preload="metadata" aria-label="${esc(p.baselineLabel)}"></video>
          <div class="vid-cap fail">&#10005; ${esc(p.baselineLabel)}</div>
        </div>
        <div class="vid-frame">
          <video src="${esc(p.oursVideo)}" poster="${esc(p.oursPoster)}" muted loop playsinline preload="metadata" aria-label="${esc(p.oursLabel)}"></video>
          <div class="vid-cap pass">&#10003; ${esc(p.oursLabel)}</div>
        </div>`;

      $$("#paired-videos video").forEach((v) => watchVideo(v, !prefersReduced));
      pairSync.rebind();
    }
    renderPair();
  }

  /* --------------------------------------------------------------------------
   * 4. Dark Multi-View Video Theater (#videos)
   * ------------------------------------------------------------------------ */
  function initVideoStudio(studio) {
    const formal = window.vericapFormal.map(row => {
      const n = String(row.slot).padStart(3, "0");
      const id = "formal_" + n;
      const [, domain, axis] = row.suite.split("_");
      const variation = {swap: "Position", object: "Object", lan: "Semantic", task: "Task"}[axis];
      const label = domain[0].toUpperCase() + domain.slice(1) + " · " + variation;
      const reason = {zero_actions: "initial frame only", support: "support", release: "release"}[row.reason];
      return {
        id, suite: "formal", suiteLabel: "LIBERO-Pro · Slot " + n,
        title: row.instruction, shortTitle: "#" + n + " · " + label,
        summary: label, outcome: row.outcome, still: !row.steps,
        rateLabel: (row.outcome === "pass" ? "Pass" : "Fail · " + reason) + (row.attempts > 1 ? " · Retest" : ""),
        thumb: "assets/thumbs/" + id + "_ext.jpg",
        cameras: [["External", "ext"], ["Wrist", "wrist"]].map(([name, view]) => ({
          name, src: "assets/videos/" + id + "_" + view + ".mp4",
          poster: "assets/thumbs/" + id + "_" + view + ".jpg"
        }))
      };
    });
    const tasks = studio.tasks.concat(formal);
    const pages = $("#studio-pages");
    const [prev, next] = $$("button", pages);
    const pageSize = 10;
    let activeSuite = "l40_long";
    let activeId = tasks.find((t) => t.suite === activeSuite).id;
    let searchQ = "";

    const tabBtns = $$("#studio-tabs button");
    const playersEl = $("#studio-players");
    const gridEl = $("#studio-grid");
    const searchEl = $("#studio-search");

    const sync = attachSync({
      getVideos: () => $$("#studio-players video"),
      playBtn: $("#studio-play"),
      restartBtn: $("#studio-restart"),
      prevF: $("#studio-prev-f"),
      nextF: $("#studio-next-f"),
      scrub: $("#studio-scrub"),
      timeEl: $("#studio-time"),
      speedEl: $("#studio-speed"),
      labels: { play: "▶ Play synced", pause: "Ⅱ Pause synced" },
    });

    function visibleList() {
      const q = searchQ.trim().toLowerCase();
      if (/^#?\d+$/.test(q)) {
        return formal.filter(t => Number(t.id.slice(7)) === Number(q.replace("#", "")));
      }
      if (q) {
        return tasks.filter((t) =>
          `${t.title} ${t.shortTitle} ${t.suiteLabel} ${t.summary} ${t.rateLabel}`.toLowerCase().includes(q)
        );
      }
      return tasks.filter((t) => t.suite === activeSuite);
    }

    function render() {
      const list = visibleList();
      pages.hidden = list.length <= pageSize;
      if (!list.length) {
        gridEl.innerHTML = `<p style="grid-column:1/-1;color:#94a3b8;font-family:var(--mono);font-size:12.5px">No matching clips.</p>`;
        return;
      }
      let clip = list.find((t) => t.id === activeId);
      if (!clip) {
        clip = list[0];
        activeId = clip.id;
      }

      tabBtns.forEach((b) =>
        b.setAttribute("aria-pressed", String(!searchQ.trim() && b.dataset.suite === activeSuite))
      );

      $("#studio-suite-chip").textContent = clip.suiteLabel;
      $("#studio-rate-chip").textContent = clip.rateLabel || "Verified";
      $("#studio-task-title").textContent = clip.title;
      $("#studio-rate-chip").dataset.outcome = clip.outcome || "";
      $("#videos .sync-controls").hidden = Boolean(clip.still);

      playersEl.className =
        clip.cameras.length >= 3
          ? "studio-players triple"
          : clip.cameras.length === 1
            ? "studio-players single"
            : "studio-players";
      playersEl.innerHTML = clip.cameras
        .map(
          (cam, ci) => `
          <div class="vid-frame">
            ${clip.still
              ? `<img src="${esc(cam.poster)}" alt="${esc(cam.name)} initial frame">`
              : `<video src="${esc(cam.src)}" poster="${esc(cam.poster || (ci === 0 ? clip.thumb : ""))}" muted loop playsinline controls preload="metadata" aria-label="${esc(clip.title)} — ${esc(cam.name)}"></video>`}
            <div class="vid-cap"><span>${esc(cam.name)}</span><span>${clip.still ? "No actions" : "20 Hz"}</span></div>
          </div>`
        )
        .join("");

      sync.rebind();

      const start = Math.floor(list.indexOf(clip) / pageSize) * pageSize;
      prev.disabled = start === 0;
      next.disabled = start + pageSize >= list.length;
      $("span", pages).textContent = `${start + 1}–${Math.min(start + pageSize, list.length)} of ${list.length}`;
      function goTo(index) {
        activeId = list[index].id;
        render();
      }
      prev.onclick = () => goTo(start - pageSize);
      next.onclick = () => goTo(start + pageSize);
      gridEl.innerHTML = list.slice(start, start + pageSize)
        .map(
          (t) => `
          <button type="button" class="studio-thumb" data-outcome="${esc(t.outcome || "")}" data-cid="${esc(t.id)}" aria-pressed="${t.id === activeId}">
            <img src="${esc(t.thumb)}" alt="${esc(t.shortTitle)}">
            <span>${esc(t.shortTitle)}<small>${esc(t.rateLabel)}</small></span>
          </button>`
        )
        .join("");

      $$(".studio-thumb", gridEl).forEach((b) =>
        b.addEventListener("click", () => {
          activeId = b.dataset.cid;
          render();
        })
      );
    }

    tabBtns.forEach((b) =>
      b.addEventListener("click", () => {
        searchQ = "";
        searchEl.value = "";
        activeSuite = b.dataset.suite;
        activeId = tasks.find((t) => t.suite === activeSuite).id;
        render();
      })
    );

    searchEl.addEventListener("input", (e) => {
      searchQ = e.target.value;
      render();
    });

    $("#studio-prev").addEventListener("click", () => {
      const list = visibleList();
      if (!list.length) return;
      const idx = list.findIndex((t) => t.id === activeId);
      activeId = list[(idx - 1 + list.length) % list.length].id;
      render();
    });

    $("#studio-next").addEventListener("click", () => {
      const list = visibleList();
      if (!list.length) return;
      const idx = list.findIndex((t) => t.id === activeId);
      activeId = list[(idx + 1) % list.length].id;
      render();
    });

    openVideoInStudio = (clipId) => {
      const hit = tasks.find((t) => t.id === clipId);
      if (!hit) return;
      searchQ = "";
      searchEl.value = "";
      activeSuite = hit.suite;
      activeId = hit.id;
      render();
      $("#videos").scrollIntoView({ behavior: "smooth" });
    };

    render();
  }

  /* --------------------------------------------------------------------------
   * 5. Citation, Lightbox & Active Nav Highlighting
   * ------------------------------------------------------------------------ */
  function initChrome(manifest) {
    $("#bibtex").textContent = manifest.citation;
    $("#copy-bibtex").addEventListener("click", () =>
      copyText(manifest.citation, "Copied BibTeX to clipboard.")
    );

    const lb = $("#lightbox");
    const lbImg = $("#lightbox-img");
    const openLb = () => {
      lbImg.src = $("#arch-img").src;
      lbImg.alt = $("#arch-img").alt;
      lb.hidden = false;
      document.body.style.overflow = "hidden";
    };
    const closeLb = () => {
      lb.hidden = true;
      lbImg.src = "";
      document.body.style.overflow = "";
    };

    $("#arch-img").addEventListener("click", openLb);
    $("#arch-enlarge").addEventListener("click", openLb);
    $("#lightbox-close").addEventListener("click", closeLb);
    lb.addEventListener("click", (e) => {
      if (e.target === lb) closeLb();
    });
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && !lb.hidden) closeLb();
    });

    const navLinks = $$("#nav-links a[href^='#']");
    if ("IntersectionObserver" in window && navLinks.length) {
      const map = new Map(
        navLinks
          .map((a) => [a.getAttribute("href").slice(1), a])
          .filter(([id]) => document.getElementById(id))
      );
      const navObs = new IntersectionObserver(
        (entries) => {
          entries.forEach((entry) => {
            if (entry.isIntersecting) {
              navLinks.forEach((a) => a.classList.remove("active"));
              map.get(entry.target.id)?.classList.add("active");
            }
          });
        },
        { rootMargin: "-25% 0px -65% 0px", threshold: 0 }
      );
      map.forEach((_, id) => navObs.observe(document.getElementById(id)));
    }
  }

  /* --------------------------------------------------------------------------
   * Boot
   * ------------------------------------------------------------------------ */
  async function boot() {
    try {
      const [manifest, studio] = await Promise.all([
        loadJson("manifest.json"),
        loadJson("panels/studio.json"),
      ]);
      initHeroAndMethod(manifest);
      initEvaluation(manifest);
      initChrome(manifest);
      initVerification(manifest, studio);
      initVideoStudio(studio);
    } catch (err) {
      console.error("VeriCaP boot failed:", err);
      showToast(`Load error: ${err.message}`);
    }
  }

  boot();
})();
