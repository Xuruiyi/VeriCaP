/**
 * VeriCaP Project Website — Interactive Application Engine
 * Pure vanilla ES6+, zero external runtime dependencies, works over file:// and HTTP.
 */
(function () {
  "use strict";

  const DATA = window.VERICAP_DATA;
  if (!DATA) {
    console.error("VERICAP_DATA missing. Ensure data/site-data.js loads first.");
    return;
  }

  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

  function esc(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  const prefersReduced =
    window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  let jumpToExplorerTask = null;

  /* --------------------------------------------------------------------------
   * 1. Hero & Dual Live Rollout Previews
   * ------------------------------------------------------------------------ */
  function initHero() {
    const m = DATA.meta;
    document.title = m.fullTitle;
    $("#hero-eyebrow").textContent = m.eyebrow;
    $("#hero-title").innerHTML = m.heroTitleHtml;
    $("#hero-deck").textContent = m.heroDeck;

    const toastEl = $("#site-toast");
    let toastTimer = null;
    function showToast(msg) {
      if (!toastEl) return;
      toastEl.textContent = msg;
      toastEl.hidden = false;
      clearTimeout(toastTimer);
      toastTimer = setTimeout(() => {
        toastEl.hidden = true;
      }, 3200);
    }

    ["#nav-github-link", "#strip-github-link"].forEach((sel) => {
      const el = $(sel);
      if (el && m.links.code) el.href = m.links.code;
    });

    ["#nav-paper-link", "#strip-paper-link"].forEach((sel) => {
      const el = $(sel);
      if (!el) return;
      if (m.links.paper) {
        el.href = m.links.paper;
        el.target = "_blank";
        el.rel = "noopener noreferrer";
      } else {
        el.href = "#paper-coming-soon";
        el.removeAttribute("target");
        el.removeAttribute("rel");
        el.addEventListener("click", (e) => {
          e.preventDefault();
          showToast("Paper preprint on arXiv coming soon.");
        });
      }
    });

    $("#hero-authors").innerHTML = m.authors
      .map((a) => {
        const logo = a.logo
          ? `<img class="author-logo" src="${esc(a.logo)}" alt="${esc(a.name)} logo" width="28" height="28">`
          : "";
        const sup = a.aff ? `<sup>${esc(a.aff)}</sup>` : "";
        return `<span class="author-item">${logo}<span>${esc(a.name)}</span>${sup}</span>`;
      })
      .join("");

    const affWrap = $("#hero-affiliations");
    if (m.affiliations && m.affiliations.length) {
      affWrap.hidden = false;
      affWrap.innerHTML = m.affiliations
        .map((af) => `<span><sup>${esc(af.id)}</sup> ${esc(af.name)}</span>`)
        .join("");
    } else {
      affWrap.innerHTML = "";
      affWrap.hidden = true;
    }

    const mediaWrap = $("#hero-media");
    mediaWrap.innerHTML = DATA.heroMedia
      .map(
        (item, idx) => `
        <div class="hero-media-card">
          <video id="hero-vid-${idx}" src="${esc(item.video)}" poster="${esc(item.poster)}" muted loop playsinline ${prefersReduced ? "" : "autoplay"} preload="metadata" aria-label="${esc(item.label)}"></video>
          <span class="hero-media-tag">${esc(item.label)} <em>${esc(item.badge)}</em></span>
        </div>`
      )
      .join("");

    const toggleBtn = $("#motion-toggle");
    let heroPlaying = !prefersReduced;
    if (!heroPlaying) {
      toggleBtn.textContent = "▶ Play previews";
      toggleBtn.setAttribute("aria-pressed", "true");
    }

    toggleBtn.addEventListener("click", () => {
      heroPlaying = !heroPlaying;
      $$("video", mediaWrap).forEach((v) => {
        if (heroPlaying) v.play().catch(() => {});
        else v.pause();
      });
      toggleBtn.textContent = heroPlaying ? "Ⅱ Pause previews" : "▶ Play previews";
      toggleBtn.setAttribute("aria-pressed", String(!heroPlaying));
    });
  }

  /* --------------------------------------------------------------------------
   * 2. Showcase Carousel (#showcase)
   * ------------------------------------------------------------------------ */
  function initShowcase() {
    const sc = DATA.showcase;
    $("#showcase-eyebrow").textContent = sc.eyebrow;
    $("#showcase-title").innerHTML = sc.titleHtml;

    const PAGE_SIZE = 3;
    let activeCollection = sc.collections[0].id;
    let page = 0;
    let playing = !prefersReduced;

    const tabsWrap = $("#showcase-tabs");
    tabsWrap.innerHTML = sc.collections
      .map(
        (c, i) =>
          `<button type="button" data-collection="${esc(c.id)}" aria-pressed="${i === 0}">${esc(c.label)} <span>${esc(c.badge)}</span></button>`
      )
      .join("");

    const motionBtn = $("#showcase-motion");
    if (!playing) motionBtn.textContent = "▶ Play videos";

    function renderShowcase() {
      const col = sc.collections.find((c) => c.id === activeCollection);
      const items = DATA.tasks.filter((t) => t.suite === activeCollection);
      const totalPages = Math.max(1, Math.ceil(items.length / PAGE_SIZE));
      if (page >= totalPages) page = totalPages - 1;
      const start = page * PAGE_SIZE;
      const slice = items.slice(start, start + PAGE_SIZE);

      $("#showcase-videos").innerHTML = slice
        .map(
          (t) => `
          <figure class="showcase-card">
            <video src="${esc(t.cameras[0].src)}" poster="${esc(t.thumb)}" muted loop playsinline ${playing ? "autoplay" : ""} preload="metadata" aria-label="${esc(t.title)}"></video>
            <figcaption>
              <div class="showcase-meta-row">
                <span class="showcase-label">${esc(t.codeId)}</span>
                <span class="pass-pill">${esc(t.passRate)}</span>
              </div>
              <h3>${esc(t.shortTitle)}</h3>
              <p class="showcase-card-desc">${esc(t.summary)}</p>
              <div class="showcase-card-foot">
                <span>${esc(t.seed)}</span>
                <button type="button" data-open-task="${esc(t.id)}">Multi-view &#8599;</button>
              </div>
            </figcaption>
          </figure>`
        )
        .join("");

      $$("[data-open-task]", $("#showcase-videos")).forEach((btn) => {
        btn.addEventListener("click", () => {
          if (jumpToExplorerTask) jumpToExplorerTask(btn.dataset.openTask);
        });
      });

      $("#showcase-summary").textContent = col ? col.summary : "";
      $("#showcase-page").textContent = `${page + 1} / ${totalPages}`;
      $("#showcase-prev").disabled = page === 0;
      $("#showcase-next").disabled = page >= totalPages - 1;
    }

    $$("button", tabsWrap).forEach((btn) => {
      btn.addEventListener("click", () => {
        activeCollection = btn.dataset.collection;
        page = 0;
        $$("button", tabsWrap).forEach((b) => b.setAttribute("aria-pressed", String(b === btn)));
        renderShowcase();
      });
    });

    $("#showcase-prev").addEventListener("click", () => {
      if (page > 0) {
        page -= 1;
        renderShowcase();
      }
    });

    $("#showcase-next").addEventListener("click", () => {
      const items = DATA.tasks.filter((t) => t.suite === activeCollection);
      const totalPages = Math.ceil(items.length / PAGE_SIZE);
      if (page < totalPages - 1) {
        page += 1;
        renderShowcase();
      }
    });

    motionBtn.addEventListener("click", () => {
      playing = !playing;
      $$("#showcase-videos video").forEach((v) => {
        if (playing) v.play().catch(() => {});
        else v.pause();
      });
      motionBtn.textContent = playing ? "Ⅱ Pause videos" : "▶ Play videos";
    });

    renderShowcase();
  }

  /* --------------------------------------------------------------------------
   * 3. Interactive 4-Tier Verification Audit Slider (#method)
   * ------------------------------------------------------------------------ */
  function initAuditSlider() {
    const ad = DATA.auditDemo;
    $("#audit-demo-title").textContent = ad.title;
    $("#audit-demo-note").textContent = ad.note;

    const slider = $("#audit-slider");
    const out = $("#audit-level-val");
    const tiersWrap = $("#audit-tiers");
    const descEl = $("#audit-stage-desc");

    function renderAudit() {
      const level = Number(slider.value);
      const activeStage = ad.stages[level - 1];
      out.textContent = activeStage.label;
      descEl.textContent = activeStage.desc;

      tiersWrap.innerHTML = ad.stages
        .map((st, idx) => {
          const on = idx < level;
          const isCurrent = idx === level - 1;
          return `
            <div class="tier-card ${isCurrent ? "active" : ""}" style="opacity:${on ? 1 : 0.45}">
              <small>TIER 0${idx + 1}</small>
              <strong>${esc(st.label.split(" · ")[1])}</strong>
              <span>r01 (800): <b>${esc(st.r01)}</b></span>
              <span>Dev (909): ${esc(st.dev)}</span>
              <span>3-Panel (150): ${esc(st.cdef)}</span>
            </div>`;
        })
        .join("");
    }

    slider.addEventListener("input", renderAudit);
    renderAudit();
  }

  /* --------------------------------------------------------------------------
   * 4. Headline Results, 4-Suite Strip & Sortable Multi-Tab Leaderboard (#results)
   * ------------------------------------------------------------------------ */
  function initResults() {
    const res = DATA.results;

    $("#headline-stats").innerHTML = res.headlineStats
      .map(
        (s) => `
        <article>
          <div class="stat-number">${esc(s.value)}<span>${esc(s.unit)}</span></div>
          <h3>${esc(s.title)}</h3>
          <p>${esc(s.desc)}</p>
          <small>${esc(s.source)}</small>
        </article>`
      )
      .join("");

    $("#headline-note").textContent = res.headlineNote;

    const stripEl = $("#suite-strip");
    if (stripEl && res.suiteStrip) {
      stripEl.innerHTML =
        `<div class="suite-strip-intro">
          <span class="eyebrow">LIBERO 40-TASK BREAKDOWN</span>
          <h3>Four standard suites, 200 fresh layouts each.</h3>
          <p>Unified freeze r01 · 0 formal protection breaches · 40/40 tasks qualified</p>
        </div>` +
        res.suiteStrip
          .map(
            (s) => `
            <div class="suite-strip-card">
              <span class="suite-strip-label">${esc(s.label)}</span>
              <p class="suite-strip-score"><strong>${esc(s.rate)}</strong> <span>${esc(s.score)}</span></p>
              <small>${esc(s.meta)}</small>
            </div>`
          )
          .join("");
    }

    let activeTable = "libero40";
    let sortKey = res.tables.libero40.defaultSort;
    let sortDir = res.tables.libero40.defaultDir || "desc";
    let l40SuiteFilter = "all";

    const tabBtns = $$("#result-tabs button");
    const sortSelect = $("#result-sort");
    const dirBtn = $("#result-direction");
    const filterBar = $("#table-filter-bar");

    const L40_FILTERS = [
      { key: "all", label: "All 40 Tasks" },
      { key: "l40_long", label: "LIBERO-10 (10)" },
      { key: "l40_goal", label: "LIBERO-Goal (10)" },
      { key: "l40_object", label: "LIBERO-Object (10)" },
      { key: "l40_spatial", label: "LIBERO-Spatial (10)" },
      { key: "non100", label: "Non-100% Only (3)" },
    ];

    function syncSortSelect() {
      const cfg = res.tables[activeTable];
      sortSelect.innerHTML = cfg.columns
        .filter((c) => c.type === "num")
        .map((c) => `<option value="${esc(c.key)}" ${c.key === sortKey ? "selected" : ""}>${esc(c.label)}</option>`)
        .join("");
      dirBtn.innerHTML = sortDir === "desc" ? "&darr;" : "&uarr;";
    }

    function renderFilterBar() {
      const cfg = res.tables[activeTable];
      if (!cfg.hasSuiteFilter) {
        filterBar.hidden = true;
        filterBar.innerHTML = "";
        return;
      }
      filterBar.hidden = false;
      filterBar.innerHTML = L40_FILTERS.map(
        (f) =>
          `<button type="button" data-sfilter="${esc(f.key)}" aria-pressed="${f.key === l40SuiteFilter}">${esc(f.label)}</button>`
      ).join("");
      $$("button", filterBar).forEach((btn) => {
        btn.addEventListener("click", () => {
          l40SuiteFilter = btn.dataset.sfilter;
          renderFilterBar();
          renderTable();
        });
      });
    }

    function renderTable() {
      const cfg = res.tables[activeTable];
      $("#result-table-title").textContent = cfg.title;
      $("#result-table-scope").textContent = cfg.scope;
      $("#result-table-note").textContent = cfg.protocol;

      let sourceRows = cfg.rows;
      if (cfg.hasSuiteFilter && l40SuiteFilter !== "all") {
        if (l40SuiteFilter === "non100") {
          sourceRows = sourceRows.filter((r) => r.rate < 100);
        } else {
          sourceRows = sourceRows.filter((r) => r.suiteKey === l40SuiteFilter);
        }
      }

      const sorted = [...sourceRows].sort((a, b) => {
        const av = a[sortKey];
        const bv = b[sortKey];
        const aMissing = av === null || av === undefined || av === "";
        const bMissing = bv === null || bv === undefined || bv === "";
        if (aMissing && bMissing) return 0;
        if (aMissing) return 1;
        if (bMissing) return -1;
        if (typeof av === "number" && typeof bv === "number") {
          return sortDir === "desc" ? bv - av : av - bv;
        }
        return sortDir === "desc" ? String(bv).localeCompare(String(av)) : String(av).localeCompare(String(bv));
      });

      const activeCol = cfg.columns.find((c) => c.key === sortKey);
      $("#result-sort-status").textContent = `Showing ${sorted.length} rows · Sorted by ${activeCol ? activeCol.label : sortKey} (${sortDir === "desc" ? "high → low" : "low → high"})`;

      const showVideoCol = Boolean(cfg.hasSuiteFilter);
      const head = `<thead><tr><th class="rank-col">#</th>${cfg.columns
        .map((col) => {
          const isSorted = col.key === sortKey;
          const arrow = isSorted ? (sortDir === "desc" ? " ↓" : " ↑") : "";
          return `<th class="${col.type === "num" ? "numeric" : ""} ${isSorted ? "sorted-col" : ""}" data-col="${esc(col.key)}">${esc(col.label)}${arrow}</th>`;
        })
        .join("")}${showVideoCol ? '<th class="numeric">Video</th>' : ""}</tr></thead>`;

      const body = `<tbody>${sorted
        .map((row, i) => {
          const rankCell =
            row[sortKey] === null || row[sortKey] === undefined || row[sortKey] === ""
              ? "&mdash;"
              : String(i + 1);
          const isWeak = cfg.hasSuiteFilter && row.rate < 100;
          return `
          <tr class="${row.isOurs ? "ours-row" : ""} ${isWeak ? "weak-row" : ""}">
            <td class="rank-col">${rankCell}</td>
            ${cfg.columns
              .map((col) => {
                const val = row[col.key];
                const isSorted = col.key === sortKey;
                if (col.key === "method") {
                  return `<td class="name-col" title="${esc(row.fullTask || val)}">${esc(val)}${row.isOurs ? '<span class="ours-badge">OURS</span>' : ""}</td>`;
                }
                if (col.type === "num") {
                  if (val === null || val === undefined) {
                    return `<td class="numeric pending-val ${isSorted ? "sorted-col" : ""}" title="To be updated">&mdash;</td>`;
                  }
                  const suffix = col.suffix !== undefined ? col.suffix : "%";
                  const formatted =
                    col.key === "idx"
                      ? `#${String(val).padStart(2, "0")}`
                      : suffix === "%"
                        ? `${Number(val).toFixed(1)}%`
                        : Number(val).toLocaleString();
                  return `<td class="numeric ${isSorted ? "sorted-col" : ""}">${formatted}</td>`;
                }
                return `<td>${esc(val)}</td>`;
              })
              .join("")}${
            showVideoCol
              ? `<td class="numeric"><button type="button" class="table-watch-btn" data-watch-task="${esc(row.taskId)}">Watch &#8599;</button></td>`
              : ""
          }
          </tr>`;
        })
        .join("")}</tbody>`;

      const tableEl = $("#paper-results-table");
      tableEl.innerHTML = head + body;

      $$("thead th[data-col]", tableEl).forEach((th) => {
        th.addEventListener("click", () => {
          const k = th.dataset.col;
          if (sortKey === k) sortDir = sortDir === "desc" ? "asc" : "desc";
          else {
            sortKey = k;
            sortDir = k === "idx" ? "asc" : "desc";
          }
          syncSortSelect();
          renderTable();
        });
      });

      $$("[data-watch-task]", tableEl).forEach((btn) => {
        btn.addEventListener("click", () => {
          if (jumpToExplorerTask) jumpToExplorerTask(btn.dataset.watchTask);
        });
      });
    }

    tabBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        activeTable = btn.dataset.table;
        sortKey = res.tables[activeTable].defaultSort;
        sortDir = res.tables[activeTable].defaultDir || "desc";
        l40SuiteFilter = "all";
        tabBtns.forEach((b) => b.setAttribute("aria-pressed", String(b === btn)));
        syncSortSelect();
        renderFilterBar();
        renderTable();
      });
    });

    sortSelect.addEventListener("change", (e) => {
      sortKey = e.target.value;
      renderTable();
    });

    dirBtn.addEventListener("click", () => {
      sortDir = sortDir === "desc" ? "asc" : "desc";
      dirBtn.innerHTML = sortDir === "desc" ? "&darr;" : "&uarr;";
      renderTable();
    });

    $("#result-reset").addEventListener("click", () => {
      sortKey = res.tables[activeTable].defaultSort;
      sortDir = res.tables[activeTable].defaultDir || "desc";
      l40SuiteFilter = "all";
      syncSortSelect();
      renderFilterBar();
      renderTable();
    });

    syncSortSelect();
    renderFilterBar();
    renderTable();
  }

  /* --------------------------------------------------------------------------
   * 5. Interactive 800-Slot Acceptance Matrix & Failure Audit (#matrix)
   * ------------------------------------------------------------------------ */
  function initMatrix() {
    const mx = DATA.libero40Matrix;
    if (!mx) return;

    const boardEl = $("#matrix-board");
    const inspEl = $("#matrix-inspector");
    const failPillsEl = $("#matrix-fail-pills");
    const filterBtns = $$("#matrix-filters button");
    const ledgerEl = $("#audit-ledger");

    let filterMode = "all"; // "all" | "weak"
    let selectedTaskIdx = 34;
    let selectedSlot = 1; // Default to formal failure 34/1 so visitors immediately inspect transparent failure evidence
    let camMode = "ext"; // "ext" | "wrist"

    // Populate quick failure pills
    const failKeys = ["34-1", "36-9", "36-12", "38-2"];
    failPillsEl.innerHTML =
      '<span class="fail-pills-label">4 FORMAL MISSES:</span>' +
      failKeys
        .map((fk) => {
          const f = mx.failures[fk];
          const shortTag = f.taskIdx === 38 ? "Identity Abort" : "Reset Eject";
          return `<button type="button" data-fail-key="${esc(fk)}">#${f.taskIdx} / Slot ${f.slot} · ${esc(shortTag)}</button>`;
        })
        .join("");

    // Render audit accounting ledger
    ledgerEl.innerHTML = mx.auditLedger
      .map(
        (item) => `
        <article class="ledger-card">
          <small>${esc(item.k)}</small>
          <strong>${esc(item.v)}</strong>
          <span>${esc(item.sub)}</span>
        </article>`
      )
      .join("");

    function renderBoard() {
      const grouped = mx.suites
        .map((s) => {
          const rows = mx.tasks.filter(
            (t) => t.suiteKey === s.key && (filterMode === "all" || t.passed < 20)
          );
          if (!rows.length) return "";
          const rowsHtml = rows
            .map((t) => {
              const cells = t.slots
                .map(([slot, seed, passed, steps]) => {
                  const isActive = t.idx === selectedTaskIdx && slot === selectedSlot;
                  const isRep = slot === t.repSlot && passed === 1;
                  const cls = [
                    "mcell",
                    passed ? "pass" : "fail",
                    isRep ? "rep" : "",
                    isActive ? "active" : "",
                  ]
                    .filter(Boolean)
                    .join(" ");
                  const title = `Task #${String(t.idx).padStart(2, "0")} · Slot ${slot} · Seed ${seed} · ${passed ? "PASS" : "FAIL"} (${steps} steps)`;
                  return `<button type="button" class="${cls}" data-tidx="${t.idx}" data-slot="${slot}" title="${esc(title)}" aria-label="${esc(title)}">${slot}</button>`;
                })
                .join("");
              return `
                <div class="mrow ${t.passed < 20 ? "is-weak" : ""}">
                  <span class="m-id">#${String(t.idx).padStart(2, "0")}</span>
                  <button type="button" class="m-name" data-tidx="${t.idx}" data-slot="${t.repSlot}" title="${esc(t.title)}">${esc(t.shortTitle)}</button>
                  <b class="m-score">${t.passed}/20</b>
                  <div class="m-cells">${cells}</div>
                </div>`;
            })
            .join("");

          return `
            <div class="mgroup">
              <div class="mgroup-head">
                <h4>${esc(s.label)}</h4>
                <span>${esc(s.score)}</span>
              </div>
              ${rowsHtml}
            </div>`;
        })
        .join("");

      boardEl.innerHTML = grouped;

      $$("[data-tidx]", boardEl).forEach((btn) => {
        btn.addEventListener("click", () => {
          selectedTaskIdx = Number(btn.dataset.tidx);
          selectedSlot = Number(btn.dataset.slot);
          renderBoard();
          renderInspector();
        });
      });

      const activeFailKey = `${selectedTaskIdx}-${selectedSlot}`;
      $$("button[data-fail-key]", failPillsEl).forEach((b) => {
        b.setAttribute("aria-pressed", String(b.dataset.failKey === activeFailKey));
      });
    }

    function renderInspector() {
      const task = mx.tasks[selectedTaskIdx];
      const slotRec = task.slots[selectedSlot];
      const [slot, seed, passed, steps] = slotRec;
      const failKey = `${selectedTaskIdx}-${selectedSlot}`;
      const failInfo = mx.failures[failKey];

      const videoSrc = failInfo
        ? camMode === "wrist"
          ? failInfo.wristVideo
          : failInfo.extVideo
        : camMode === "wrist"
          ? task.wristVideo
          : task.extVideo;
      const posterSrc = failInfo ? failInfo.thumb : task.thumb;

      const isFeaturedSlot = failInfo || selectedSlot === task.repSlot;
      const videoCaption = failInfo
        ? `Exact archived r01 recording · Task #${selectedTaskIdx} Slot ${selectedSlot} (${steps} steps · ${(steps / 20).toFixed(2)} s)`
        : isFeaturedSlot
          ? `Exact archived r01 recording · Task #${selectedTaskIdx} Slot ${selectedSlot} (${steps} steps · ${(steps / 20).toFixed(1)} s)`
          : `Representative r01 passing video (Slot ${task.repSlot}) · Selected Slot ${selectedSlot} independently passed in ${steps} steps (${(steps / 20).toFixed(1)} s)`;

      inspEl.innerHTML = `
        <div class="insp-top">
          <span class="insp-slot">TASK #${String(task.idx).padStart(2, "0")} · SLOT ${selectedSlot} / 19</span>
          <span class="insp-badge ${passed ? "pass" : "fail"}">${passed ? "&#10003; PASS · 0 BREACH" : "&#10005; FAIL · 0 BREACH"}</span>
        </div>
        <h3>${esc(failInfo ? failInfo.title : task.shortTitle)}</h3>
        <p class="insp-lang">${esc(task.title)}</p>

        <div class="insp-cam-switch" role="group" aria-label="Switch camera view">
          <button type="button" data-cam="ext" aria-pressed="${camMode === "ext"}">External (agentview)</button>
          <button type="button" data-cam="wrist" aria-pressed="${camMode === "wrist"}">Wrist (eye_in_hand)</button>
        </div>

        <div class="insp-video-wrap">
          <video id="insp-video" src="${esc(videoSrc)}" poster="${esc(posterSrc)}" muted loop playsinline controls ${prefersReduced ? "" : "autoplay"} preload="metadata"></video>
        </div>
        <p class="insp-vcap">${esc(videoCaption)}</p>

        <div class="insp-facts">
          <div><small>SUITE / SCOPE</small><strong>${esc(task.scope)}</strong></div>
          <div><small>SEED</small><strong>${esc(seed)}</strong></div>
          <div><small>REPLAYED STEPS</small><strong>${steps.toLocaleString()} (+10 settle)</strong></div>
          <div><small>TASK r01 / GATE</small><strong>${task.passed}/20 · ${task.gatePassed}/10</strong></div>
        </div>

        ${
          failInfo
            ? `<div class="insp-diagnosis fail-box">
                <small>${esc(failInfo.category.toUpperCase())}</small>
                <ul>
                  <li><b>Tick 0 elevation:</b> ${esc(failInfo.initZ)}</li>
                  <li><b>Tick 0 kinematics:</b> ${esc(failInfo.initSpeed)}</li>
                  <li><b>Tick 5 state:</b> ${esc(failInfo.tick5Z)}</li>
                </ul>
                <p>${esc(failInfo.diagnosis)}</p>
              </div>`
            : `<div class="insp-diagnosis pass-box">
                <small>INDEPENDENT REPLAY VERDICT</small>
                <p>Native goal satisfied at stop and across all 10 zero-delta settling ticks, target object cleanly released with &ge;50% direct support on the registered surface, and 0 protection breaches across all 800 r01 slots.</p>
              </div>`
        }

        <div class="insp-actions">
          <button type="button" id="insp-open-explorer">Open dual-view in Explorer &#8595;</button>
        </div>
      `;

      $$("[data-cam]", inspEl).forEach((btn) => {
        btn.addEventListener("click", () => {
          const prevVid = $("#insp-video", inspEl);
          const prevTime = prevVid ? prevVid.currentTime : 0;
          const wasPaused = prevVid ? prevVid.paused : false;
          camMode = btn.dataset.cam;
          renderInspector();
          const newVid = $("#insp-video", inspEl);
          if (newVid) {
            newVid.addEventListener(
              "loadedmetadata",
              () => {
                if (prevTime > 0 && prevTime < (newVid.duration || Infinity)) {
                  newVid.currentTime = prevTime;
                }
                if (!wasPaused) newVid.play().catch(() => {});
              },
              { once: true }
            );
          }
        });
      });

      const openBtn = $("#insp-open-explorer", inspEl);
      if (openBtn) {
        openBtn.addEventListener("click", () => {
          if (jumpToExplorerTask) jumpToExplorerTask(task.id);
        });
      }
    }

    filterBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        filterMode = btn.dataset.mfilter;
        filterBtns.forEach((b) => b.setAttribute("aria-pressed", String(b === btn)));
        if (filterMode === "weak" && mx.tasks[selectedTaskIdx].passed === 20) {
          selectedTaskIdx = 34;
          selectedSlot = 1;
        }
        renderBoard();
        renderInspector();
      });
    });

    $$("button[data-fail-key]", failPillsEl).forEach((btn) => {
      btn.addEventListener("click", () => {
        const [ti, sl] = btn.dataset.failKey.split("-").map(Number);
        selectedTaskIdx = ti;
        selectedSlot = sl;
        renderBoard();
        renderInspector();
      });
    });

    renderBoard();
    renderInspector();
  }

  /* --------------------------------------------------------------------------
   * 6. Paired Same-Seed Rescue Diagnostics & Pass-Rate Profile (#diagnostics)
   * ------------------------------------------------------------------------ */
  function initDiagnostics() {
    const pairs = DATA.pairedRescues;
    let activeIdx = 0;
    let playing = !prefersReduced;

    const tabsWrap = $("#rescue-tabs");
    tabsWrap.innerHTML = pairs
      .map(
        (p, i) =>
          `<button type="button" data-idx="${i}" aria-pressed="${i === 0}">${esc(p.tab)}</button>`
      )
      .join("");

    const playBtn = $("#paired-play");
    if (!playing) playBtn.textContent = "▶ Play pair";

    function renderPair() {
      const p = pairs[activeIdx];
      $("#paired-eyebrow").textContent = p.eyebrow;
      $("#paired-title").textContent = p.title;
      $("#paired-desc").textContent = p.description;

      $("#paired-videos").innerHTML = `
        <div class="paired-video-box">
          <video src="${esc(p.baselineVideo)}" poster="${esc(p.baselinePoster)}" muted loop playsinline ${playing ? "autoplay" : ""} controls preload="metadata" aria-label="${esc(p.baselineLabel)}"></video>
          <div class="paired-video-cap fail"><span>&#10005; ${esc(p.baselineLabel)}</span></div>
        </div>
        <div class="paired-video-box">
          <video src="${esc(p.oursVideo)}" poster="${esc(p.oursPoster)}" muted loop playsinline ${playing ? "autoplay" : ""} controls preload="metadata" aria-label="${esc(p.oursLabel)}"></video>
          <div class="paired-video-cap pass"><span>&#10003; ${esc(p.oursLabel)}</span></div>
        </div>`;

      $("#paired-metrics").innerHTML = p.metrics
        .map(
          (m) => `
          <div class="paired-metric">
            <small>${esc(m.k)}</small>
            <strong>${esc(m.v)}</strong>
          </div>`
        )
        .join("");
    }

    $$("button", tabsWrap).forEach((btn) => {
      btn.addEventListener("click", () => {
        activeIdx = Number(btn.dataset.idx);
        $$("button", tabsWrap).forEach((b) => b.setAttribute("aria-pressed", String(b === btn)));
        renderPair();
      });
    });

    playBtn.addEventListener("click", () => {
      playing = !playing;
      $$("#paired-videos video").forEach((v) => {
        if (playing) v.play().catch(() => {});
        else v.pause();
      });
      playBtn.textContent = playing ? "Ⅱ Pause pair" : "▶ Play pair";
    });

    $("#paired-restart").addEventListener("click", () => {
      playing = true;
      playBtn.textContent = "Ⅱ Pause pair";
      $$("#paired-videos video").forEach((v) => {
        v.currentTime = 0;
        v.play().catch(() => {});
      });
    });

    $("#progression-bars").innerHTML = DATA.progressionBars
      .map((b) => {
        const isPending = b.value === null || b.value === undefined;
        const width = isPending ? 0 : Math.max(2, b.value);
        const valText = isPending
          ? "TBD"
          : `${b.value.toFixed(1)}%${b.detail ? ` (${b.detail})` : ""}`;
        return `
        <div class="bar-row bar-row-wide ${b.ours ? "ours" : ""} ${isPending ? "pending" : ""}">
          <span>${esc(b.label)}</span>
          <div class="bar-track"><div class="bar-fill" style="width:${width}%"></div></div>
          <span class="bar-val">${esc(valText)}</span>
        </div>`;
      })
      .join("");

    renderPair();
  }

  /* --------------------------------------------------------------------------
   * 7. Multi-Camera Video Explorer (#demos) — 55 Tasks across 7 Suites
   * ------------------------------------------------------------------------ */
  function initVideoExplorer() {
    const suiteNames = {
      l40_long: "LIBERO-10 · LONG (100% · 200/200)",
      l40_goal: "LIBERO-GOAL (100% · 200/200)",
      l40_object: "LIBERO-OBJECT (100% · 200/200)",
      l40_spatial: "LIBERO-SPATIAL (98% · 196/200)",
      pos: "POS · PAIRED LIBERO-PRO (94% · 47/50)",
      task: "TASK · UNSEEN FIRST-SHOT (94% · 47/50)",
      cross: "CROSS-BENCHMARK · ROBOSUITE (90% · 45/50)",
    };

    let activeSuite = "l40_long";
    let activeTaskId = DATA.tasks.find((t) => t.suite === activeSuite).id;
    let playbackRate = 1;

    const suiteBtns = $$("#suite-tabs button");
    const taskSelect = $("#task-select");
    const playersWrap = $("#players");
    const gridWrap = $("#task-grid");
    const playAllBtn = $("#play-all");

    function getSuiteTasks() {
      return DATA.tasks.filter((t) => t.suite === activeSuite);
    }

    function renderExplorer() {
      const list = getSuiteTasks();
      let task = list.find((t) => t.id === activeTaskId);
      if (!task) {
        task = list[0];
        activeTaskId = task.id;
      }

      suiteBtns.forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.suite === activeSuite)));

      taskSelect.innerHTML = list
        .map(
          (t) =>
            `<option value="${esc(t.id)}" ${t.id === activeTaskId ? "selected" : ""}>${esc(t.shortTitle)} — ${esc(t.passRate)} (${esc(t.codeId)})</option>`
        )
        .join("");

      $("#selected-task").textContent = task.title;
      $("#task-meta").textContent = `${task.codeId} · ${task.passRate} · ${task.seed} · ${task.steps} · ${task.program}`;

      playersWrap.className = task.cameras.length >= 3 ? "players triple" : "players";
      playersWrap.innerHTML = task.cameras
        .map(
          (cam, camIdx) => `
          <figure class="video-card">
            <video src="${esc(cam.src)}" ${camIdx === 0 ? `poster="${esc(task.thumb)}"` : ""} muted loop playsinline controls preload="metadata" aria-label="${esc(task.title)} — ${esc(cam.name)}"></video>
            <figcaption>
              <strong>${esc(cam.name)}</strong>
              <span>${esc(cam.tag)}</span>
            </figcaption>
          </figure>`
        )
        .join("");

      $$("video", playersWrap).forEach((v) => {
        v.playbackRate = playbackRate;
      });
      playAllBtn.textContent = "▶ Play synced";
      $("#playback-note").textContent = `${task.cameras.length} synchronized camera streams · 20 Hz`;

      $("#browse-suite").textContent = suiteNames[activeSuite] || activeSuite;
      const idx = list.findIndex((t) => t.id === activeTaskId);
      $("#task-counter").textContent = `Task ${idx + 1} of ${list.length}`;

      gridWrap.innerHTML = list
        .map(
          (t) => `
          <button type="button" class="task-card" data-task-id="${esc(t.id)}" aria-pressed="${t.id === activeTaskId}">
            <img src="${esc(t.thumb)}" alt="${esc(t.shortTitle)} preview frame">
            <span>${esc(t.shortTitle)}<small>${esc(t.passRate)}</small></span>
          </button>`
        )
        .join("");

      $$(".task-card", gridWrap).forEach((btn) => {
        btn.addEventListener("click", () => {
          activeTaskId = btn.dataset.taskId;
          renderExplorer();
        });
      });
    }

    suiteBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        activeSuite = btn.dataset.suite;
        activeTaskId = getSuiteTasks()[0].id;
        renderExplorer();
      });
    });

    taskSelect.addEventListener("change", (e) => {
      activeTaskId = e.target.value;
      renderExplorer();
    });

    $("#prev-task").addEventListener("click", () => {
      const list = getSuiteTasks();
      const idx = list.findIndex((t) => t.id === activeTaskId);
      activeTaskId = list[(idx - 1 + list.length) % list.length].id;
      renderExplorer();
    });

    $("#next-task").addEventListener("click", () => {
      const list = getSuiteTasks();
      const idx = list.findIndex((t) => t.id === activeTaskId);
      activeTaskId = list[(idx + 1) % list.length].id;
      renderExplorer();
    });

    playAllBtn.addEventListener("click", () => {
      const vids = $$("video", playersWrap);
      const anyPaused = vids.some((v) => v.paused);
      vids.forEach((v) => {
        v.playbackRate = playbackRate;
        if (anyPaused) v.play().catch(() => {});
        else v.pause();
      });
      playAllBtn.textContent = anyPaused ? "Ⅱ Pause synced" : "▶ Play synced";
    });

    $("#restart-all").addEventListener("click", () => {
      const vids = $$("video", playersWrap);
      vids.forEach((v) => {
        v.currentTime = 0;
        v.playbackRate = playbackRate;
        v.play().catch(() => {});
      });
      playAllBtn.textContent = "Ⅱ Pause synced";
    });

    $("#playback-speed").addEventListener("change", (e) => {
      playbackRate = Number(e.target.value) || 1;
      $$("video", playersWrap).forEach((v) => {
        v.playbackRate = playbackRate;
      });
    });

    jumpToExplorerTask = (taskId) => {
      const found = DATA.tasks.find((t) => t.id === taskId);
      if (!found) return;
      activeSuite = found.suite;
      activeTaskId = found.id;
      renderExplorer();
      $("#demos").scrollIntoView({ behavior: "smooth" });
    };

    renderExplorer();
  }

  /* --------------------------------------------------------------------------
   * 8. Citation, Lightbox & Active Nav Highlighting
   * ------------------------------------------------------------------------ */
  function initCitationAndChrome() {
    $("#bibtex").textContent = DATA.citation;
    $("#copy-citation").addEventListener("click", async () => {
      const status = $("#copy-status");
      try {
        if (navigator.clipboard && navigator.clipboard.writeText) {
          await navigator.clipboard.writeText(DATA.citation);
        } else {
          const ta = document.createElement("textarea");
          ta.value = DATA.citation;
          ta.style.position = "fixed";
          ta.style.opacity = "0";
          document.body.appendChild(ta);
          ta.select();
          document.execCommand("copy");
          document.body.removeChild(ta);
        }
        status.textContent = "Copied BibTeX to clipboard.";
        setTimeout(() => (status.textContent = ""), 2500);
      } catch (e) {
        status.textContent = "Select and copy the BibTeX entry above.";
      }
    });

    const lb = $("#lightbox");
    const lbImg = $("#lightbox-img");
    const lbCap = $("#lightbox-caption");

    function openLightbox(src, cap) {
      lbImg.src = src;
      lbImg.alt = cap || "Figure";
      lbCap.textContent = cap || "";
      lb.hidden = false;
      document.body.style.overflow = "hidden";
    }

    function closeLightbox() {
      lb.hidden = true;
      lbImg.src = "";
      document.body.style.overflow = "";
    }

    $("#arch-img").addEventListener("click", () =>
      openLightbox("assets/figures/VeriCaP-EN.svg", "VeriCaP: Verifiable Code-as-Policies Framework")
    );
    $("#arch-enlarge").addEventListener("click", () =>
      openLightbox("assets/figures/VeriCaP-EN.svg", "VeriCaP: Verifiable Code-as-Policies Framework")
    );
    $("#lightbox-close").addEventListener("click", closeLightbox);
    lb.addEventListener("click", (e) => {
      if (e.target === lb) closeLightbox();
    });
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && !lb.hidden) closeLightbox();
    });

    const navLinks = $$(".nav-links a[href^='#']");
    if ("IntersectionObserver" in window && navLinks.length) {
      const linkMap = new Map(
        navLinks
          .map((a) => [a.getAttribute("href").slice(1), a])
          .filter(([id]) => document.getElementById(id))
      );
      const observer = new IntersectionObserver(
        (entries) => {
          entries.forEach((entry) => {
            if (entry.isIntersecting) {
              navLinks.forEach((a) => a.classList.remove("active"));
              const active = linkMap.get(entry.target.id);
              if (active) active.classList.add("active");
            }
          });
        },
        { rootMargin: "-28% 0px -60% 0px", threshold: 0 }
      );
      linkMap.forEach((_, id) => observer.observe(document.getElementById(id)));
    }
  }

  /* --------------------------------------------------------------------------
   * Boot
   * ------------------------------------------------------------------------ */
  initHero();
  initShowcase();
  initAuditSlider();
  initResults();
  initMatrix();
  initDiagnostics();
  initVideoExplorer();
  initCitationAndChrome();
})();
