/**
 * VeriCaP Project Website — InteractVLA-Style Interactive Application Engine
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

  /* --------------------------------------------------------------------------
   * 1. Hero & Dual Live Rollout Previews
   * ------------------------------------------------------------------------ */
  function initHero() {
    const m = DATA.meta;
    document.title = m.fullTitle;
    $("#hero-eyebrow").textContent = m.eyebrow;
    $("#hero-title").innerHTML = m.heroTitleHtml;
    $("#hero-deck").textContent = m.heroDeck;

    // Wire GitHub & Paper links cleanly (paper link ready to populate in data/site-data.js)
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
  let jumpToExplorerTask = null;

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
              <span>Integrated 150: ${esc(st.cdef)}</span>
              <span>Pos Portfolio B: ${esc(st.dual)}</span>
            </div>`;
        })
        .join("");
    }

    slider.addEventListener("input", renderAudit);
    renderAudit();
  }

  /* --------------------------------------------------------------------------
   * 4. Headline Results & Sortable Multi-Tab Leaderboard (#results)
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

    res.vsAspirePairs.forEach((pair, idx) => {
      const el = $(`#vs-aspire-slot-${idx}`);
      if (el) {
        const beforeHtml = pair.before
          ? esc(pair.before)
          : '<span class="pending-before" title="To be updated">TBD</span>';
        el.innerHTML = `<span>${esc(pair.label)}</span><p>${beforeHtml} <b>&rarr;</b> <strong>${esc(pair.after)}</strong></p>`;
      }
    });

    let activeTable = "overall";
    let sortKey = res.tables.overall.defaultSort;
    let sortDir = "desc";

    const tabBtns = $$("#result-tabs button");
    const sortSelect = $("#result-sort");
    const dirBtn = $("#result-direction");

    function syncSortSelect() {
      const cfg = res.tables[activeTable];
      sortSelect.innerHTML = cfg.columns
        .filter((c) => c.type === "num")
        .map((c) => `<option value="${esc(c.key)}" ${c.key === sortKey ? "selected" : ""}>${esc(c.label)}</option>`)
        .join("");
    }

    function renderTable() {
      const cfg = res.tables[activeTable];
      $("#result-table-title").textContent = cfg.title;
      $("#result-table-scope").textContent = cfg.scope;
      $("#result-table-note").textContent = cfg.protocol;

      const sorted = [...cfg.rows].sort((a, b) => {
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
      $("#result-sort-status").textContent = `Sorted by ${activeCol ? activeCol.label : sortKey} (${sortDir === "desc" ? "high → low" : "low → high"})`;

      const head = `<thead><tr><th class="rank-col">#</th>${cfg.columns
        .map((col) => {
          const isSorted = col.key === sortKey;
          const arrow = isSorted ? (sortDir === "desc" ? " ↓" : " ↑") : "";
          return `<th class="${col.type === "num" ? "numeric" : ""} ${isSorted ? "sorted-col" : ""}" data-col="${esc(col.key)}">${esc(col.label)}${arrow}</th>`;
        })
        .join("")}</tr></thead>`;

      const body = `<tbody>${sorted
        .map((row, i) => {
          const rankCell =
            row[sortKey] === null || row[sortKey] === undefined || row[sortKey] === ""
              ? "&mdash;"
              : String(i + 1);
          return `
          <tr class="${row.isOurs ? "ours-row" : ""}">
            <td class="rank-col">${rankCell}</td>
            ${cfg.columns
              .map((col) => {
                const val = row[col.key];
                const isSorted = col.key === sortKey;
                if (col.key === "method") {
                  return `<td class="name-col">${esc(val)}${row.isOurs ? '<span class="ours-badge">OURS</span>' : ""}</td>`;
                }
                if (col.type === "num") {
                  if (val === null || val === undefined) {
                    return `<td class="numeric pending-val ${isSorted ? "sorted-col" : ""}" title="To be updated">&mdash;</td>`;
                  }
                  const suffix = col.suffix !== undefined ? col.suffix : "%";
                  const formatted = suffix === "%" ? `${Number(val).toFixed(1)}%` : Number(val).toLocaleString();
                  return `<td class="numeric ${isSorted ? "sorted-col" : ""}">${formatted}</td>`;
                }
                return `<td>${esc(val)}</td>`;
              })
              .join("")}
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
            sortDir = "desc";
          }
          dirBtn.innerHTML = sortDir === "desc" ? "&darr;" : "&uarr;";
          syncSortSelect();
          renderTable();
        });
      });
    }

    tabBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        activeTable = btn.dataset.table;
        sortKey = res.tables[activeTable].defaultSort;
        sortDir = "desc";
        dirBtn.innerHTML = "&darr;";
        tabBtns.forEach((b) => b.setAttribute("aria-pressed", String(b === btn)));
        syncSortSelect();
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
      sortDir = "desc";
      dirBtn.innerHTML = "&darr;";
      syncSortSelect();
      renderTable();
    });

    syncSortSelect();
    renderTable();
  }

  /* --------------------------------------------------------------------------
   * 5. Paired Same-Seed Rescue Diagnostics & Progression Bars (#diagnostics)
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

    // Progression horizontal bar chart
    $("#progression-bars").innerHTML = DATA.progressionBars
      .map((b) => {
        const isPending = b.value === null || b.value === undefined;
        const width = isPending ? 0 : Math.max(2, b.value);
        const valText = isPending ? "TBD" : `${b.value.toFixed(1)}%`;
        return `
        <div class="bar-row ${b.ours ? "ours" : ""} ${isPending ? "pending" : ""}">
          <span>${esc(b.label)}</span>
          <div class="bar-track"><div class="bar-fill" style="width:${width}%"></div></div>
          <span class="bar-val">${valText}</span>
        </div>`;
      })
      .join("");

    renderPair();
  }

  /* --------------------------------------------------------------------------
   * 6. Multi-Camera Video Explorer (#demos)
   * ------------------------------------------------------------------------ */
  function initVideoExplorer() {
    const suiteNames = {
      pos: "POS · FAMILIAR (94%)",
      task: "TASK · UNSEEN (94%)",
      cross: "CROSS-BENCHMARK · ROBOSUITE (90%)"
    };

    let activeSuite = "pos";
    let activeTaskId = DATA.tasks.find((t) => t.suite === "pos").id;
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
          (cam) => `
          <figure class="video-card">
            <video src="${esc(cam.src)}" poster="${esc(task.thumb)}" muted loop playsinline controls preload="metadata" aria-label="${esc(task.title)} — ${esc(cam.name)}"></video>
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

      $("#browse-suite").textContent = suiteNames[activeSuite];
      const idx = list.findIndex((t) => t.id === activeTaskId);
      $("#task-counter").textContent = `Task ${idx + 1} of ${list.length}`;

      gridWrap.innerHTML = list
        .map(
          (t) => `
          <button type="button" class="task-card" data-task-id="${esc(t.id)}" aria-pressed="${t.id === activeTaskId}">
            <img src="${esc(t.thumb)}" alt="${esc(t.shortTitle)} preview frame" loading="lazy">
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

    // Expose jump hook for Showcase cards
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
   * 7. Citation, Lightbox & Active Nav Highlighting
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

    // Lightbox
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

    // Active section highlight in sticky navbar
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
  initDiagnostics();
  initVideoExplorer();
  initCitationAndChrome();
})();
