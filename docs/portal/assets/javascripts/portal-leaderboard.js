/* ParticleGAN Research Portal — Interactive Leaderboard, Energy Pareto,
 * Working theory coverage and live-streamed Hugging Face training GIFs.
 * Zero external JS dependencies; works in both light and dark Material themes.
 */
((globalScope) => {
  "use strict";

  const DEFAULT_HF_REPO = "HyperGAN/particlegan-forge-evidence";
  const GITHUB_REPO = "HyperGAN/ParticleGAN";
  const DEFAULT_BRANCH = "develop";

  function escapeHtml(value) {
    return String(value ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function formatRecipeText(value) {
    // Only render inline code and emphasis from the recipe notes.
    return escapeHtml(value).replace(/`([^`\n]+)`|\*\*([^*\n]+)\*\*/g,
      (_, code, bold) => code ? `<code>${code}</code>` : `<strong>${bold}</strong>`);
  }

  function toNum(value) {
    if (value == null || value === "" || typeof value === "boolean") return null;
    const n = Number(value);
    return Number.isFinite(n) ? n : null;
  }

  function formatNumber(value, digits = 2, suffix = "") {
    const n = toNum(value);
    if (n === null) return "—";
    const text =
      Math.abs(n) >= 1000
        ? n.toLocaleString("en-US", {
            minimumFractionDigits: digits,
            maximumFractionDigits: digits,
          })
        : n.toFixed(digits);
    return suffix ? `${text}${suffix}` : text;
  }

  function formatJoules(value) {
    const n = toNum(value);
    if (n === null) return "—";
    if (n >= 1000) {
      return `${n.toLocaleString("en-US", { maximumFractionDigits: 0 })} J`;
    }
    return `${n.toFixed(1)} J`;
  }

  function shortHash(value, len = 10) {
    if (!value) return "—";
    const s = String(value).trim();
    return s.length > len ? s.slice(0, len) : s;
  }

  function resolveLawDocHref(siteRoot, anchor, docPath) {
    const base = String(siteRoot || "");
    const frag = anchor ? `#${encodeURIComponent(anchor)}` : "";
    const normalized = String(docPath || "")
      .trim()
      .replace(/^\/+/, "");
    let route = "laws/theory-laws/";
    // Early snapshots omitted doc_path and stored the redirect's numbered headings.
    const legacyAnchor = !normalized && /^law-\d+--/.test(anchor || "");
    if (legacyAnchor || normalized === "docs/four-laws.md" || normalized === "laws/four-laws.md") {
      route = "laws/four-laws/";
    } else if (normalized === "docs/theory-learnings.md" || normalized === "laws/theory-learnings.md") {
      route = "laws/theory-learnings/";
    }
    return `${base}${route}${frag}`;
  }

  function hfGifUrl(repo, rev, relpath) {
    if (!relpath) return null;
    if (/^https?:\/\//i.test(relpath)) return relpath;
    const cleaned = String(relpath).replace(/^\/+/, "");
    const safeRepo = repo || DEFAULT_HF_REPO;
    const safeRev = rev || "main";
    return `https://huggingface.co/datasets/${safeRepo}/resolve/${encodeURIComponent(safeRev)}/${cleaned}`;
  }

  function detectSiteRootUrl() {
    if (typeof document === "undefined") return "./";
    const scripts = Array.from(document.querySelectorAll("script[src]"));
    for (const script of scripts) {
      const src = script.getAttribute("src") || "";
      const marker = "assets/javascripts/portal-leaderboard.js";
      const idx = src.indexOf(marker);
      if (idx !== -1) {
        return src.slice(0, idx) || "./";
      }
    }
    return "../";
  }

  function statusBadgeClass(status) {
    const norm = String(status || "").trim().toLowerCase();
    if (norm === "pass" || norm === "passed") return "pg-badge-pass";
    if (norm === "fail" || norm === "failed") return "pg-badge-fail";
    if (norm === "blocked" || norm === "stale") return "pg-badge-warn";
    if (norm === "required" || norm === "active") return "pg-badge-info";
    return "pg-badge-muted";
  }

  // The fixed suite retains every task, including attempts without a numerical outcome.
  function measurementGaps(suite) {
    const gaps = [`${suite.not_measured ?? 0} not measured`];
    const outcomes = Object.entries(suite.other_breakdown || {});
    for (const [status, count] of outcomes) {
      if (count) gaps.push(`${count} ${status.toLowerCase().replace(/_/g, " ")}`);
    }
    if (!outcomes.length && suite.other) gaps.push(`${suite.other} other`);
    return gaps.join(" · ");
  }

  function taskOutcome(row) {
    const status = String(row?.recorded_status || row?.status || "UNKNOWN").trim().toUpperCase();
    return ["NOT_RUN", "UNKNOWN"].includes(status) ? "NOT MEASURED" : status;
  }

  function hasOnlyStudyRecords(rows = []) {
    return rows.length > 0 && rows.every((row) => String(row.evidence_scope).includes("study"));
  }

  function energyReportHref(data, row) {
    // A run can predate its report. Pin the file to the published inventory.
    const revision = encodeURIComponent(data.git_commit || DEFAULT_BRANCH);
    return `https://github.com/${GITHUB_REPO}/blob/${revision}/${row.source_file}`;
  }

  function mechanismLabel(entry) {
    switch (entry?.status) {
      case "addressed": return "Mechanism described";
      case "partial": return "Partial mechanism";
      case "unaddressed": return "No mechanism described";
      case "not_applicable": return "N/A";
      default: return "No description";
    }
  }

  // Match the selected recipe and recorded verdicts used by the capability matrix.
  // A contextual task can succeed without demonstrating the capability.
  function lawEvidence(data, family, law) {
    const capabilities = new Map((data.capabilities || []).map((c) => [c.id, c]));
    const active = (data.task_definitions || []).filter((task) => task.in_full_suite);
    const verdicts = new Map();
    for (const row of data.tasks || []) {
      if (row.family_id !== family.id || row.candidate_id !== family.candidate_id) continue;
      if (family.source_digest && row.source_hash && family.source_digest !== row.source_hash) continue;
      if (family.recipe_sha256 && row.recipe_hash && family.recipe_sha256 !== row.recipe_hash) continue;
      if (family.cohort_anchor && row.cohort && family.cohort_anchor !== row.cohort) continue;
      verdicts.set(row.task_id, taskOutcome(row));
    }

    const rows = [];
    for (const subLaw of law.sub_laws || []) {
      for (const id of subLaw.capabilities || []) {
        const capability = capabilities.get(id);
        if (!capability) continue;
        // Older portal snapshots expose only the task annotations.
        const direct = capability.active_isolating_tasks ??
          active.filter((t) => t.capabilities?.isolates?.includes(id)).map((t) => t.task_id);
        const contextual = active.filter((t) => t.capabilities?.exercises?.includes(id)).length;
        const counts = new Map();
        for (const taskId of direct) {
          const status = verdicts.get(taskId) || "NOT MEASURED";
          counts.set(status, (counts.get(status) || 0) + 1);
        }
        const summary = [];
        if (!direct.length) summary.push("No active direct test");
        else if (!counts.has("PASS") && !counts.has("FAIL")) summary.push("No measured result");
        else summary.push(`${counts.get("PASS") || 0} of ${direct.length} passed`);
        for (const [status, count] of counts) {
          if (status !== "PASS") summary.push(`${count} ${status === "FAIL" ? "failed" : status.toLowerCase()}`);
        }
        if (contextual) summary.push(`${contextual} contextual test${contextual === 1 ? "" : "s"} in the suite`);
        rows.push({ capability, subLaw, summary: summary.join(" · ") });
      }
    }
    return rows;
  }

  function renderLawEvidence(data, family, law, siteRoot) {
    const evidence = lawEvidence(data, family, law);
    if (!evidence.length) return "";
    const links = evidence.map(({ capability, subLaw, summary }) => {
      const href = `${siteRoot}capabilities/${encodeURIComponent(capability.id)}/#family-${encodeURIComponent(family.id)}`;
      return `<li>
        <a href="${escapeHtml(href)}">${escapeHtml(capability.question || capability.title || capability.id)}</a>
        <span>${escapeHtml(subLaw.short_label || subLaw.id)} · ${escapeHtml(summary)}</span>
      </li>`;
    });
    return `
      <p>Open a question to see the tests and thresholds. Only direct tests isolate a capability.
      A contextual test can pass without it.</p>
      <ul class="portal-capabilities">${links.join("")}</ul>
    `;
  }

  const FLAGSHIP_VISUAL_TASKS = [
    "ring16_acquisition",
    "grid100",
    "rotated100",
    "staggered100",
    "vector_spiral",
    "img_bars4",
    "img_stripes2",
    "img_blobs4",
    "two_pole",
    "gaussian1d_smoke",
    "ae_gan_hold",
    "vector_two_broad",
  ];

  function rankFamiliesByPerformance(families) {
    return [...(families || [])].sort((a, b) => {
      const fpDiff = (toNum(b.full_suite?.pass) ?? 0) - (toNum(a.full_suite?.pass) ?? 0);
      if (fpDiff !== 0) return fpDiff;
      const tvDiff =
        (toNum(b.total_view_requirements?.pass) ?? 0) -
        (toNum(a.total_view_requirements?.pass) ?? 0);
      if (tvDiff !== 0) return tvDiff;
      const t1Diff = (toNum(b.tiers?.["1"]?.pass) ?? 0) - (toNum(a.tiers?.["1"]?.pass) ?? 0);
      if (t1Diff !== 0) return t1Diff;
      const failDiff = (toNum(a.full_suite?.fail) ?? 0) - (toNum(b.full_suite?.fail) ?? 0);
      if (failDiff !== 0) return failDiff;
      const staleDiff = (a.stale ? 1 : 0) - (b.stale ? 1 : 0);
      if (staleDiff !== 0) return staleDiff;
      return String(a.label || a.id).localeCompare(String(b.label || b.id));
    });
  }

  function pickDefaultGifFamilies(taskId, rankedFamilies, tasksRows, count = 2) {
    const byFam = new Map();
    for (const row of tasksRows || []) {
      if (row.task_id === taskId) byFam.set(row.family_id, row);
    }
    const withGif = (rankedFamilies || []).filter((f) => Boolean(byFam.get(f.id)?.gif_relpath));
    const withoutGif = (rankedFamilies || []).filter((f) => !byFam.get(f.id)?.gif_relpath);
    return [...withGif, ...withoutGif].slice(0, count).map((f) => f.id);
  }

  function pickDefaultGifTask(taskNames, rankedFamilies, tasksRows) {
    if (!taskNames || !taskNames.length) return "";
    const top2 = new Set((rankedFamilies || []).slice(0, 2).map((f) => f.id));
    const top4 = new Set((rankedFamilies || []).slice(0, 4).map((f) => f.id));
    const stats = new Map(taskNames.map((t) => [t, { taskId: t, top2: 0, top4: 0, total: 0 }]));
    for (const row of tasksRows || []) {
      if (!row.gif_relpath) continue;
      const st = stats.get(row.task_id);
      if (!st) continue;
      st.total += 1;
      if (top2.has(row.family_id)) st.top2 += 1;
      if (top4.has(row.family_id)) st.top4 += 1;
    }
    for (const flagship of FLAGSHIP_VISUAL_TASKS) {
      const st = stats.get(flagship);
      if (st && st.top2 >= Math.min(2, top2.size) && st.total > 0) return flagship;
    }
    for (const flagship of FLAGSHIP_VISUAL_TASKS) {
      const st = stats.get(flagship);
      if (st && st.top4 > 0) return flagship;
    }
    const best = [...stats.values()].sort(
      (a, b) =>
        b.top2 - a.top2 || b.top4 - a.top4 || b.total - a.total || a.taskId.localeCompare(b.taskId)
    )[0];
    return best ? best.taskId : taskNames[0];
  }

  function pickContrastGifPair(taskId, rankedFamilies, tasksRows) {
    const byFam = new Map();
    for (const row of tasksRows || []) {
      if (row.task_id === taskId) byFam.set(row.family_id, row);
    }
    const passGif = (rankedFamilies || []).find((f) => {
      const r = byFam.get(f.id);
      return r && r.gif_relpath && taskOutcome(r) === "PASS";
    });
    const failGif = (rankedFamilies || []).find((f) => {
      const r = byFam.get(f.id);
      return r && r.gif_relpath && taskOutcome(r) === "FAIL";
    });
    if (passGif && failGif) return [passGif.id, failGif.id];
    const passAny = (rankedFamilies || []).find(
      (f) => taskOutcome(byFam.get(f.id)) === "PASS"
    );
    const failAny = (rankedFamilies || []).find(
      (f) => taskOutcome(byFam.get(f.id)) === "FAIL"
    );
    if (passAny && failAny) return [passAny.id, failAny.id];
    return pickDefaultGifFamilies(taskId, rankedFamilies, tasksRows, 2);
  }

  function sortFamilies(families, sortKey, sortDir) {
    const dir = sortDir === "asc" ? 1 : -1;
    const getter = {
      label: (f) => String(f.label || f.id || "").toLowerCase(),
      full_pass: (f) => toNum(f.full_suite?.pass) ?? -1,
      full_fail: (f) => toNum(f.full_suite?.fail) ?? 1e9,
      tier1: (f) => toNum(f.tiers?.["1"]?.pass) ?? -1,
      tier2: (f) => toNum(f.tiers?.["2"]?.pass) ?? -1,
      total_view: (f) => toNum(f.total_view_requirements?.pass) ?? -1,
      stretch: (f) => toNum(f.stretch?.total?.pass) ?? -1,
      r256_ms: (f) => toNum(f.scaling_r256_ms ?? f.r256_ms_per_step) ?? 1e12,
    }[sortKey] || ((f) => toNum(f.full_suite?.pass) ?? -1);

    return [...families].sort((a, b) => {
      const av = getter(a);
      const bv = getter(b);
      if (typeof av === "string" || typeof bv === "string") {
        const cmp = String(av).localeCompare(String(bv));
        if (cmp !== 0) return cmp * dir;
      } else if (av !== bv) {
        return (av < bv ? -1 : 1) * dir;
      }
      const pCmp = (toNum(b.full_suite?.pass) ?? 0) - (toNum(a.full_suite?.pass) ?? 0);
      if (pCmp !== 0) return pCmp;
      return String(a.label || a.id).localeCompare(String(b.label || b.id));
    });
  }

  function computeParetoFrontier(points) {
    // Minimize x (energy/latency), maximize y (pass rate / passes).
    const valid = points
      .filter((p) => Number.isFinite(p.x) && Number.isFinite(p.y))
      .sort((a, b) => (a.x !== b.x ? a.x - b.x : b.y - a.y));
    const frontier = [];
    let bestY = -Infinity;
    for (const pt of valid) {
      if (pt.y > bestY) {
        frontier.push(pt);
        bestY = pt.y;
      }
    }
    return frontier;
  }

  function cohortCategory(row) {
    if (row.contended === true) return "contended";
    const gpu = String(row.hardware_gpu || "").toLowerCase();
    if (gpu.includes("a6000")) return "idle_a6000";
    if (gpu) return "idle_other";
    return "unspecified";
  }

  function cohortColor(cat) {
    if (cat === "idle_a6000") return "#4f46e5";
    if (cat === "idle_other") return "#0891b2";
    if (cat === "contended") return "#d97706";
    return "#64748b";
  }

  function cohortLabel(cat) {
    if (cat === "idle_a6000") return "Idle RTX A6000";
    if (cat === "idle_other") return "Idle (Other GPU)";
    if (cat === "contended") return "Contended GPU";
    return "Unspecified Cohort";
  }

  function createPortalApp(rootEl) {
    const siteRoot = detectSiteRootUrl();
    const dataUrl =
      rootEl.getAttribute("data-json-url") || `${siteRoot}assets/data/leaderboard.json`;

    const state = {
      data: null,
      filterMode: "all",
      search: "",
      sortKey: "full_pass",
      sortDir: "desc",
      expandedFamilyId: null,
      paretoX: "r256_joules_per_step",
      paretoIdleOnly: true,
      selectedEnergyIdx: null,
      selectedLawCell: null,
      gifLayout: "compare", // "compare" | "top4" | "grid"
      gifSearch: "",
      gifTask: "",
      gifFamilyA: "",
      gifFamilyB: "",
      gifNextSlot: "b",
      gifSyncNonce: 0,
      gifHideMissing: false,
      gifLightbox: null, // { taskId, familyIds, index }
    };

    function familyPageHref(fam) {
      const id = String(fam.id || "").trim();
      return `${siteRoot}families/${encodeURIComponent(id)}/`;
    }

    function experimentPageHref(taskId) {
      return `${siteRoot}experiments/${encodeURIComponent(String(taskId || "").trim())}/`;
    }

    function lawDocHref(anchor, docPath) {
      const resolvedPath = docPath !== undefined ? docPath : state.data?.laws_meta?.doc_path;
      return resolveLawDocHref(siteRoot, anchor, resolvedPath);
    }

    function renderKpis(data) {
      const s = data.summary || {};
      const commit = shortHash(data.git_commit, 9);
      const genDate = (data.generated_at || "").slice(0, 10) || "—";
      const current = (data.families || []).filter((f) => !f.stale).length;
      const revision = data.declared_view_revisions?.[data.view];
      const source = data.git_commit
        ? `<a href="https://github.com/${GITHUB_REPO}/commit/${encodeURIComponent(data.git_commit)}">${escapeHtml(commit)}</a>`
        : "";
      return `
        <div class="portal-kpi-grid">
          <div class="portal-kpi">
            <div class="portal-kpi-label">Selected families</div>
            <div class="portal-kpi-val">${escapeHtml(s.selected_families ?? (data.families || []).length)}</div>
            <div class="portal-kpi-sub">${current} with current sources</div>
          </div>
          <div class="portal-kpi">
            <div class="portal-kpi-label">Full suite</div>
            <div class="portal-kpi-val">${escapeHtml(s.full_suite_tests ?? data.full_suite_list?.count ?? "—")}</div>
            <div class="portal-kpi-sub">Each test counts once</div>
          </div>
          <div class="portal-kpi">
            <div class="portal-kpi-label">View requirements</div>
            <div class="portal-kpi-val">${escapeHtml(s.counted_view_requirements ?? "—")}</div>
            <div class="portal-kpi-sub">${escapeHtml(s.distinct_required_tests ?? "—")} tests, some in multiple views</div>
          </div>
          <div class="portal-kpi">
            <div class="portal-kpi-label">${hasOnlyStudyRecords(data.energy_benchmarks) ? "Energy study records" : "Energy records"}</div>
            <div class="portal-kpi-val">${escapeHtml(s.energy_benchmark_rows ?? (data.energy_benchmarks || []).length)}</div>
            <div class="portal-kpi-sub"><a href="#pg-energy">Compare GPU runs ↓</a></div>
          </div>
        </div>
        <details>
          <summary>How to read the counts · snapshot of ${escapeHtml(genDate)}</summary>
          <p>Every family uses the same full suite${data.full_suite_list?.dated ? ` dated ${escapeHtml(data.full_suite_list.dated)}` : ""}.
          A view groups tests around a research question. Tier columns show passes at each qualification stage.
          The view total includes all tiers and counts a test once per view that requires it.
          Stretch tests appear in the full suite and stay outside the required view total.</p>
          ${revision && data.view_revision && revision !== data.view_revision ? `<p>Counts for
          <code>${escapeHtml(data.view)}</code> use revision ${escapeHtml(revision)}.
          The recorded comparison uses revision ${escapeHtml(data.view_revision)}.
          Check the <a href="${escapeHtml(siteRoot)}technique-inventory/">policy notes</a> before comparing qualifications.</p>` : ""}
          <p>Timing and energy show measurements per training step at 256 × 256 resolution, where available.
          Check the candidate and hardware before comparing runs. ${source ? `Site source at ${source}.` : ""}</p>
        </details>
      `;
    }

    function renderStackBar(fs) {
      const total = Math.max(1, toNum(fs?.total) || 1);
      const pPct = ((toNum(fs?.pass) || 0) / total) * 100;
      const fPct = ((toNum(fs?.fail) || 0) / total) * 100;
      const oPct = ((toNum(fs?.other) || 0) / total) * 100;
      const uPct = Math.max(0, 100 - pPct - fPct - oPct);
      return `
        <div class="pg-stack-bar" title="PASS ${fs?.pass || 0} · FAIL ${fs?.fail || 0} · Other ${fs?.other || 0} · Not measured ${fs?.not_measured || 0}">
          <span class="pg-stack-pass" style="width:${pPct.toFixed(1)}%"></span>
          <span class="pg-stack-fail" style="width:${fPct.toFixed(1)}%"></span>
          <span class="pg-stack-other" style="width:${oPct.toFixed(1)}%"></span>
          <span class="pg-stack-unmeasured" style="width:${uPct.toFixed(1)}%"></span>
        </div>
      `;
    }

    function renderLeaderboardPanel(data) {
      const allFamilies = data.families || [];
      const q = state.search.trim().toLowerCase();
      const filtered = allFamilies.filter((f) => {
        if (state.filterMode === "active" && f.stale) return false;
        if (state.filterMode === "stale" && !f.stale) return false;
        if (q) {
          const hay = `${f.id} ${f.label} ${f.selected_recipe || ""} ${f.candidate_id || ""}`.toLowerCase();
          if (!hay.includes(q)) return false;
        }
        return true;
      });
      const sorted = sortFamilies(filtered, state.sortKey, state.sortDir);

      const headers = [
        ["label", "Family"],
        ["full_pass", "Suite passes"],
        ["full_fail", "Failures"],
        ["tier1", "Tier 1"],
        ["tier2", "Tier 2"],
        ["total_view", "All views"],
        ["stretch", "Stretch"],
        ["r256_ms", "r256 time"],
      ].map(([key, label]) => {
        const active = state.sortKey === key;
        const direction = state.sortDir === "asc" ? "ascending" : "descending";
        const arrow = active ? (state.sortDir === "asc" ? " ▲" : " ▼") : "";
        return `<th scope="col" class="is-sortable"${active ? ` aria-sort="${direction}"` : ""}>
          <button type="button" data-sort="${key}">${label}${arrow}</button>
        </th>`;
      }).join("");

      const rowsHtml = sorted
        .map((f) => {
          const fs = f.full_suite || {};
          const t1 = f.tiers?.["1"] || {};
          const t2 = f.tiers?.["2"] || {};
          const tot = f.total_view_requirements || {};
          const st = f.stretch?.total || {};
          const speedVal = toNum(f.scaling_r256_ms ?? f.r256_ms_per_step);
          const energyVal = toNum(f.r256_joules_per_step);
          const speedText =
            speedVal !== null
              ? `${formatNumber(speedVal, 2, " ms")}${energyVal !== null ? ` · ${formatNumber(energyVal, 1, " J")}` : ""}`
              : energyVal !== null
                ? formatNumber(energyVal, 1, " J/step")
                : "No timing";
          const expanded = state.expandedFamilyId === f.id;
          const cohort = familyPageHref(f) + (f.cohort_anchor ? `#${encodeURIComponent(f.cohort_anchor)}` : "");
          const statusBadge = f.stale
            ? `<span class="pg-badge pg-badge-warn">Earlier source</span>`
            : `<span class="pg-badge pg-badge-info">Current source</span>`;

          const mainRow = `
            <tr class="portal-row-clickable" data-family-toggle="${escapeHtml(f.id)}">
              <td>
                <a class="portal-family-name" href="${escapeHtml(familyPageHref(f))}">${escapeHtml(f.label)}</a>
                <span class="portal-family-sub"><code>${escapeHtml(f.candidate_id || f.id)}</code></span>
                <button class="portal-row-details" type="button" aria-expanded="${expanded}"
                  aria-label="Details for ${escapeHtml(f.label)}">${expanded ? "Hide details" : "Details"}</button>
              </td>
              <td data-label="Suite passes">
                <strong>${escapeHtml(fs.pass ?? 0)} / ${escapeHtml(fs.total ?? 0)}</strong>
                ${renderStackBar(fs)}
              </td>
              <td>
                <span class="pg-badge ${(fs.fail || 0) > 0 ? "pg-badge-fail" : "pg-badge-muted"}">${escapeHtml(fs.fail ?? 0)} FAIL</span>
                <span class="portal-family-sub">${escapeHtml(measurementGaps(fs))}</span>
              </td>
              <td data-label="Tier 1">${escapeHtml(t1.pass ?? 0)}/${escapeHtml(t1.total ?? 0)}</td>
              <td data-label="Tier 2">${escapeHtml(t2.pass ?? 0)}/${escapeHtml(t2.total ?? 0)}</td>
              <td data-label="All views"><strong>${escapeHtml(tot.pass ?? 0)}/${escapeHtml(tot.total ?? 0)}</strong></td>
              <td data-label="Stretch">${escapeHtml(st.pass ?? 0)}/${escapeHtml(st.total ?? 0)}</td>
              <td data-label="r256 per step">${escapeHtml(speedText)}</td>
              <td>${statusBadge}</td>
            </tr>
          `;

          if (!expanded) return mainRow;
          return (
            mainRow +
            `
            <tr>
              <td colspan="9">
                <div class="portal-detail-box">
                  <div class="portal-detail-grid">
                    <div>
                      <strong>${escapeHtml(f.selected_recipe || f.label)}</strong> ${escapeHtml(f.backend || "")}
                      ${f.recipe_sha256 ? `<br>Recipe <code>${escapeHtml(shortHash(f.recipe_sha256, 12))}</code>` : ""}
                      ${f.source_origin_commit ? `<br>Source <code>${escapeHtml(shortHash(f.source_origin_commit, 12))}</code>` : ""}
                      ${f.stale ? "<br>Earlier measurements carry no current qualification." : ""}
                      ${f.qualification_note ? `<br>${escapeHtml(f.qualification_note)}` : ""}
                    </div>
                    <div>
                      ${fs.held ? `<strong>Outside required views</strong><br>
                        ${escapeHtml(fs.held.pass)} passed · ${escapeHtml(fs.held.fail)} failed · ${escapeHtml(measurementGaps(fs.held))}
                        (of ${escapeHtml(fs.held.total)})` : ""}
                    </div>
                    <div>
                      <a href="${escapeHtml(cohort)}">See the measured tests and thresholds</a><br>
                      <a href="${escapeHtml(siteRoot)}technique-inventory/#full-suite-results--failures-included">Compare tuning budgets and selection</a>
                      ${f.tuning_budget ? `<br>${escapeHtml(f.tuning_budget)}` : ""}
                      ${f.holdout_claim ? `<br>Holdout · ${escapeHtml(f.holdout_claim)}` : ""}
                    </div>
                  </div>
                  ${f.overview ? `<details><summary>Recipe overview</summary><p>${formatRecipeText(f.overview)}</p></details>` : ""}
                </div>
              </td>
            </tr>
          `
          );
        })
        .join("");

      return `
        <section class="portal-panel">
          <div class="portal-panel-head">
            <div>
              <h2 class="portal-panel-title">Screening results</h2>
              <p class="portal-panel-sub">Choose a column to sort. Open a family for individual tests or select Details for the source and tuning budget.
                <a href="#pg-mechanisms">Compare mechanisms by law ↓</a></p>
            </div>
            <div class="portal-controls">
              <div class="portal-btn-group" role="group" aria-label="Filter families by source">
                <button class="portal-btn ${state.filterMode === "all" ? "is-active" : ""}" data-filter="all">All (${allFamilies.length})</button>
                <button class="portal-btn ${state.filterMode === "active" ? "is-active" : ""}" data-filter="active">Current source</button>
                <button class="portal-btn ${state.filterMode === "stale" ? "is-active" : ""}" data-filter="stale">Earlier source</button>
              </div>
              <input class="portal-input" type="search" id="pg-lb-search" aria-label="Filter by family or candidate" placeholder="Filter family or candidate…" value="${escapeHtml(state.search)}" />
            </div>
          </div>
          <div class="portal-table-wrap" tabindex="0" role="region" aria-label="Screening results by family">
            <table class="portal-table portal-scores">
              <thead>
                <tr>${headers}<th scope="col">Evidence</th></tr>
              </thead>
              <tbody>
                ${rowsHtml || `<tr><td colspan="9" class="portal-muted">No families match the current filter.</td></tr>`}
              </tbody>
            </table>
          </div>
        </section>
      `;
    }

    function renderParetoPanel(data) {
      const benchmarks = data.energy_benchmarks || [];
      const xOptions = [
        { key: "r256_joules_per_step", label: "r256 J/step (NVML)", fmt: (v) => formatNumber(v, 2, " J/step") },
        { key: "r256_ms_per_step", label: "r256 ms/step", fmt: (v) => formatNumber(v, 2, " ms") },
        { key: "grid100_j_to_pass", label: "grid100 J-to-PASS", fmt: formatJoules },
        { key: "ring16_j_to_pass", label: "ring16 J-to-PASS", fmt: formatJoules },
      ];
      const activeOpt = xOptions.find((o) => o.key === state.paretoX) || xOptions[0];

      const deduped = new Map();
      benchmarks.forEach((row, idx) => {
        if (state.paretoIdleOnly && row.contended === true) return;
        const x = toNum(row[activeOpt.key]);
        const op = toNum(row.occam_pass);
        const oe = toNum(row.occam_executed);
        if (x === null || op === null || oe === null || oe <= 0) return;
        const y = (op / oe) * 100;
        const cat = cohortCategory(row);
        const dedupKey = `${row.candidate_id || ""}::${row.hardware_gpu || ""}::${String(row.contended)}`;
        const isStudy = String(row.evidence_scope || "").includes("study") ? 1 : 0;
        const filled =
          (toNum(row.r256_joules_per_step) !== null ? 1 : 0) +
          (toNum(row.r256_ms_per_step) !== null ? 1 : 0) +
          (toNum(row.grid100_j_to_pass) !== null ? 1 : 0) +
          (toNum(row.ring16_j_to_pass) !== null ? 1 : 0);
        const prio = isStudy * 100 + filled;
        const prev = deduped.get(dedupKey);
        if (!prev || prio > prev.prio) {
          deduped.set(dedupKey, { idx, row, x, y, cat, prio });
        }
      });
      const points = Array.from(deduped.values());

      const latestByCatFam = new Map();
      points.forEach((p) => {
        const fid = p.row.family_id || "";
        const m = /-v(\d+)$/i.exec(String(p.row.candidate_id || "").trim());
        if (!fid || !m) return;
        const ver = Number(m[1]);
        const k = `${p.cat}::${fid}`;
        const prev = latestByCatFam.get(k);
        if (!prev || ver > prev.ver) latestByCatFam.set(k, { ver, idx: p.idx });
      });
      const latestSet = new Set(Array.from(latestByCatFam.values()).map((v) => v.idx));

      const idlePoints = points.filter((p) => p.cat === "idle_a6000");
      const frontier = computeParetoFrontier(idlePoints.length ? idlePoints : points);
      const frontierSet = new Set(frontier.map((p) => p.idx));

      if (points.length && !points.some((p) => p.idx === state.selectedEnergyIdx)) {
        const bestFrontier = frontier.length ? frontier[frontier.length - 1] : points[0];
        state.selectedEnergyIdx = bestFrontier.idx;
      }
      const selectedPoint = points.find((p) => p.idx === state.selectedEnergyIdx) || points[0] || null;

      // SVG dimensions
      const W = 680;
      const H = 360;
      const pad = { l: 58, r: 26, t: 24, b: 48 };
      const plotW = W - pad.l - pad.r;
      const plotH = H - pad.t - pad.b;

      let svgBody = `<text x="${W / 2}" y="${H / 2}" text-anchor="middle" fill="currentColor" opacity="0.6" font-size="13">No matched benchmarks with both ${escapeHtml(activeOpt.label)} and Occam pass count.</text>`;

      if (points.length) {
        const xs = points.map((p) => p.x);
        const xMinRaw = Math.min(...xs);
        const xMaxRaw = Math.max(...xs);
        const xSpan = Math.max(1e-6, xMaxRaw - xMinRaw);
        const xMin = Math.max(0, xMinRaw - xSpan * 0.08);
        const xMax = xMaxRaw + xSpan * 0.1;
        const yMin = 0;
        const yMax = 105;

        const sx = (v) => pad.l + ((v - xMin) / Math.max(1e-6, xMax - xMin)) * plotW;
        const sy = (v) => pad.t + plotH - ((v - yMin) / (yMax - yMin)) * plotH;

        const yTicks = [0, 25, 50, 75, 100];
        const xTicks = [0, 0.25, 0.5, 0.75, 1].map((t) => xMin + t * (xMax - xMin));

        const gridLines = [
          ...yTicks.map(
            (yv) => `
              <line x1="${pad.l}" y1="${sy(yv).toFixed(1)}" x2="${W - pad.r}" y2="${sy(yv).toFixed(1)}" stroke="var(--pg-grid-line)" stroke-width="1" />
              <text x="${pad.l - 8}" y="${(sy(yv) + 4).toFixed(1)}" text-anchor="end" fill="var(--pg-text-muted)" font-size="11">${yv}%</text>
            `
          ),
          ...xTicks.map(
            (xv) => `
              <line x1="${sx(xv).toFixed(1)}" y1="${pad.t}" x2="${sx(xv).toFixed(1)}" y2="${H - pad.b}" stroke="var(--pg-grid-line)" stroke-width="1" />
              <text x="${sx(xv).toFixed(1)}" y="${H - pad.b + 18}" text-anchor="middle" fill="var(--pg-text-muted)" font-size="11">${xv >= 1000 ? Math.round(xv).toLocaleString("en-US") : xv.toFixed(1)}</text>
            `
          ),
        ].join("");

        const frontierLine =
          frontier.length > 1
            ? `<polyline fill="none" stroke="var(--pg-accent-2)" stroke-width="2.2" stroke-dasharray="6 4" points="${frontier
                .map((p) => `${sx(p.x).toFixed(1)},${sy(p.y).toFixed(1)}`)
                .join(" ")}" />`
            : "";

        const placedPortalLabels = [];
        const dots = points
          .map((p) => {
            const cxNum = sx(p.x);
            const cyNum = sy(p.y);
            const cx = cxNum.toFixed(1);
            const cy = cyNum.toFixed(1);
            const isSel = selectedPoint && p.idx === selectedPoint.idx;
            const isFront = frontierSet.has(p.idx);
            const isLatest = latestSet.has(p.idx);
            const col = cohortColor(p.cat);
            const label = isFront || isLatest || isSel ? p.row.candidate_id : "";
            let labelSvg = "";
            if (label) {
              const estW = Math.max(40, label.length * 6.0 + 6);
              const offsets = [
                [9, -6, "start"],
                [-9, -6, "end"],
                [9, 13, "start"],
                [-9, 13, "end"],
                [9, 4, "start"],
                [-9, 4, "end"],
              ];
              let pick = null;
              for (const [dx, dy, anchor] of offsets) {
                const lx = cxNum + dx;
                const ly = cyNum + dy;
                const x0 = anchor === "start" ? lx : lx - estW;
                const x1 = x0 + estW;
                const y0 = ly - 10;
                const y1 = ly + 2;
                if (x0 < pad.l + 2 || x1 > W - pad.r - 2 || y0 < pad.t || y1 > H - pad.b - 2) continue;
                const hit = placedPortalLabels.some((b) => !(x1 + 3 < b.x0 || x0 - 3 > b.x1 || y1 + 2 < b.y0 || y0 - 2 > b.y1));
                if (!hit) {
                  pick = { lx, ly, anchor, box: { x0, x1, y0, y1 } };
                  break;
                }
              }
              if (!pick) {
                const anchor = cxNum > W - pad.r - 120 ? "end" : "start";
                const lx = anchor === "end" ? cxNum - 9 : cxNum + 9;
                const ly = Math.max(pad.t + 10, Math.min(H - pad.b - 4, cyNum - 6));
                const x0 = anchor === "start" ? lx : lx - estW;
                pick = { lx, ly, anchor, box: { x0, x1: x0 + estW, y0: ly - 10, y1: ly + 2 } };
              }
              placedPortalLabels.push(pick.box);
              labelSvg = `<text x="${pick.lx.toFixed(1)}" y="${pick.ly.toFixed(1)}" text-anchor="${pick.anchor}" fill="var(--pg-text)" font-size="10" font-weight="600">${escapeHtml(label)}</text>`;
            }
            return `
              <g class="pg-pareto-pt" data-energy-idx="${p.idx}" style="cursor:pointer">
                ${isFront ? `<circle cx="${cx}" cy="${cy}" r="${isSel ? 11 : 9}" fill="none" stroke="var(--pg-accent-2)" stroke-width="1.8" opacity="0.85" />` : ""}
                <circle cx="${cx}" cy="${cy}" r="${isSel ? 6.5 : isLatest ? 5.8 : 5}" fill="${col}" stroke="var(--pg-surface)" stroke-width="1.5">
                  <title>${escapeHtml(p.row.candidate_id)}: ${escapeHtml(activeOpt.fmt(p.x))}, Occam ${escapeHtml(p.row.occam_pass)}/${escapeHtml(p.row.occam_executed)} (${p.y.toFixed(0)}%)</title>
                </circle>
                ${labelSvg}
              </g>
            `;
          })
          .join("");

        svgBody = `
          ${gridLines}
          <line x1="${pad.l}" y1="${pad.t}" x2="${pad.l}" y2="${H - pad.b}" stroke="var(--pg-border-strong)" stroke-width="1.2" />
          <line x1="${pad.l}" y1="${H - pad.b}" x2="${W - pad.r}" y2="${H - pad.b}" stroke="var(--pg-border-strong)" stroke-width="1.2" />
          ${frontierLine}
          ${dots}
          <text x="${pad.l + plotW / 2}" y="${H - 8}" text-anchor="middle" fill="var(--pg-text)" font-size="11.5" font-weight="600">${escapeHtml(activeOpt.label)} (lower is better ←)</text>
          <text x="16" y="${pad.t + plotH / 2}" text-anchor="middle" fill="var(--pg-text)" font-size="11.5" font-weight="600" transform="rotate(-90 16 ${pad.t + plotH / 2})">Occam Pass Rate (higher is better ↑)</text>
        `;
      }

      const sel = selectedPoint ? selectedPoint.row : null;
      const detailCard = sel
        ? `
          <div class="portal-pareto-card">
            <div style="display:flex;justify-content:space-between;align-items:center;gap:0.5rem;margin-bottom:0.5rem">
              <strong><code>${escapeHtml(sel.candidate_id)}</code></strong>
              <span class="pg-badge ${sel.contended ? "pg-badge-warn" : "pg-badge-pass"}">${sel.contended ? "Contended" : "Idle GPU"}</span>
            </div>
            <p class="portal-muted" style="margin:0 0 0.7rem">
              Optimizer: <code>${escapeHtml(sel.optimizer_family || "—")}</code> · GPU: ${escapeHtml(sel.hardware_gpu || "—")}
            </p>
            <table class="portal-table" style="font-size:0.76rem">
              <tbody>
                <tr><td>Occam Pass Rate</td><td><strong>${escapeHtml(sel.occam_pass ?? "—")}/${escapeHtml(sel.occam_executed ?? "—")}</strong></td></tr>
                <tr><td>r256 ms/step</td><td>${escapeHtml(formatNumber(sel.r256_ms_per_step, 2, " ms"))}</td></tr>
                <tr><td>r256 Power / Energy</td><td>${escapeHtml(formatNumber(sel.r256_watts, 1, " W"))} · ${escapeHtml(formatNumber(sel.r256_joules_per_step, 2, " J"))}</td></tr>
                <tr><td>Optimizer State</td><td>${escapeHtml(formatNumber(sel.state_bytes_per_param, 3, " B/param"))}</td></tr>
                <tr><td>ring16 J-to-PASS</td><td>${escapeHtml(formatJoules(sel.ring16_j_to_pass))}${sel.ring16_first_pass_step ? ` (step ${sel.ring16_first_pass_step})` : ""}</td></tr>
                <tr><td>grid100 J-to-PASS</td><td>${escapeHtml(formatJoules(sel.grid100_j_to_pass))}${sel.grid100_first_pass_step ? ` (step ${sel.grid100_first_pass_step})` : ""}</td></tr>
                <tr><td>Run source commit</td><td><code>${escapeHtml(shortHash(sel.source_commit, 10))}</code></td></tr>
              </tbody>
            </table>
            ${
              sel.source_file
                ? `<p style="margin:0.65rem 0 0;font-size:0.75rem"><a href="${escapeHtml(energyReportHref(data, sel))}" target="_blank" rel="noopener">Inspect published measurements on GitHub ↗</a></p>`
                : ""
            }
          </div>
        `
        : `<div class="portal-pareto-card"><p class="portal-muted">Click any point on the Pareto plot to inspect its NVML energy telemetry.</p></div>`;

      return `
        <section class="portal-panel" id="pg-energy">
          <div class="portal-panel-head">
            <div>
              <h2 class="portal-panel-title">GPU energy and time per step</h2>
              ${hasOnlyStudyRecords(benchmarks) ? `<p class="portal-panel-sub">
                This chart uses dedicated studies. The <a href="https://huggingface.co/spaces/HyperGAN/particlegan-leaderboard">Hugging Face Space</a>
                also includes receipt summaries. Select <strong>Study records</strong> there to compare the same sources.</p>` : ""}
              <p class="portal-panel-sub">The vertical axis shows the share of executed Occam tests that passed. Points near the top left used less energy or time for a higher pass rate. Select a point to check the recipe and GPU.</p>
            </div>
            <div class="portal-controls">
              <div class="portal-btn-group" role="group" aria-label="Pareto X-axis">
                ${xOptions
                  .map(
                    (o) =>
                      `<button class="portal-btn ${state.paretoX === o.key ? "is-active" : ""}" data-pareto-x="${escapeHtml(o.key)}">${escapeHtml(o.label)}</button>`
                  )
                  .join("")}
              </div>
              <button class="portal-btn ${state.paretoIdleOnly ? "is-active" : ""}" style="border:1px solid var(--pg-border);border-radius:8px" data-pareto-idle="toggle">
                ${state.paretoIdleOnly ? "Idle Cohorts Only" : "Showing Contended Too"}
              </button>
            </div>
          </div>
          <div class="portal-pareto-layout">
            <div>
              <div class="portal-svg-frame">
                <svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Pareto scatter plot of Occam pass rate versus GPU energy or latency">
                  ${svgBody}
                </svg>
              </div>
              <div class="portal-legend">
                <span class="portal-legend-item"><span class="portal-dot" style="background:${cohortColor("idle_a6000")}"></span>${cohortLabel("idle_a6000")}</span>
                <span class="portal-legend-item"><span class="portal-dot" style="background:${cohortColor("idle_other")}"></span>${cohortLabel("idle_other")}</span>
                <span class="portal-legend-item"><span class="portal-dot" style="background:${cohortColor("contended")}"></span>${cohortLabel("contended")}</span>
                <span class="portal-legend-item"><span class="portal-dot" style="background:transparent;border:2px solid var(--pg-accent-2)"></span>Pareto Frontier (${frontier.length} pts)</span>
              </div>
            </div>
            ${detailCard}
          </div>
        </section>
      `;
    }

    function renderLawDetail(data) {
      const family = data.families?.find((f) => f.id === state.selectedLawCell?.famId);
      const law = data.laws?.find((l) => l.id === state.selectedLawCell?.lawId);
      if (!family || !law) return "";

      const entry = family.law_mechanisms?.[law.id];
      const title = `${family.label} · ${law.short_label || law.id}`;
      const fields = [
        ["Proposed mechanism", entry?.mechanism],
        ["How it works", entry?.how_it_works],
        ["Known limits", entry?.known_limits],
      ].filter(([, value]) => value);

      return `
        <div class="portal-panel-head">
          <h3>${escapeHtml(title)} · ${escapeHtml(law.title)}</h3>
          <button type="button" class="portal-btn" data-back-to-laws>Back to mechanisms</button>
        </div>
        <code>${escapeHtml(family.candidate_id || family.id)}</code> · ${escapeHtml(mechanismLabel(entry))}
        ${family.stale ? '<span class="pg-badge pg-badge-warn">Earlier source</span>' : ""}
        ${renderLawEvidence(data, family, law, siteRoot)}
        ${fields.length ? `<details>
          <summary>Implementation and known limits</summary>
          ${fields.map(([label, value]) => `<h4>${label}</h4><p>${formatRecipeText(value)}</p>`).join("")}
        </details>` : ""}
        <a href="${escapeHtml(familyPageHref(family))}">${escapeHtml(family.label)} family report</a> ·
        <a href="${escapeHtml(lawDocHref(law.doc_anchor))}">Read the theory</a>
      `;
    }

    function renderLawsMatrixPanel(data) {
      const laws = data.laws || [];
      if (!laws.length) return "";

      const headerCols = laws.map((law) => `
        <th scope="col">
          <a href="${escapeHtml(lawDocHref(law.doc_anchor))}">${escapeHtml(law.short_label || law.id)}</a>
          <span class="portal-family-sub">${escapeHtml(law.title || "")}</span>
        </th>
      `).join("");

      const rows = (data.families || []).map((fam) => {
        const cells = laws.map((law) => {
          const entry = fam.law_mechanisms?.[law.id];
          const label = mechanismLabel(entry);
          const selected = fam.id === state.selectedLawCell?.famId && law.id === state.selectedLawCell.lawId;
          return `
            <td>
              <button type="button" class="portal-law-cell ${entry?.status === "addressed" ? "pg-badge-info" : "pg-badge-muted"}"
                data-law-fam="${escapeHtml(fam.id)}" data-law-id="${escapeHtml(law.id)}"
                aria-controls="pg-law-detail" aria-expanded="${selected}"
                aria-label="${escapeHtml(`${fam.label}, ${law.short_label || law.id}, ${label}. View capability results`)}">
                ${label}
              </button>
            </td>
          `;
        }).join("");
        return `<tr>
          <th scope="row"><a class="portal-family-name" href="${escapeHtml(familyPageHref(fam))}">${escapeHtml(fam.label)}</a></th>
          ${cells}
        </tr>`;
      }).join("");

      return `
        <section class="portal-panel" id="pg-mechanisms">
          <div class="portal-panel-head">
            <div>
              <h2 class="portal-panel-title">Recipe mechanisms and working theory</h2>
              <p class="portal-panel-sub">These labels describe what each recipe tries to do.
                Select a cell to see how its capabilities held up in experiments.<span class="portal-scroll-tip"> Scroll across for all laws.</span></p>
            </div>
            <a href="${escapeHtml(siteRoot)}capabilities/">Browse all capabilities →</a>
          </div>
          <div class="portal-table-wrap" tabindex="0" role="region" aria-label="Mechanisms by family and law">
            <table class="portal-table portal-laws">
              <thead><tr><th scope="col">Family</th>${headerCols}</tr></thead>
              <tbody>${rows}</tbody>
            </table>
          </div>
          <div class="portal-law-detail" id="pg-law-detail" tabindex="-1" ${state.selectedLawCell ? "" : "hidden"}>
            ${renderLawDetail(data)}
          </div>
          ${data.laws_meta?.epistemic_note ? `<details>
            <summary>How the working theory can change</summary>
            <p>${escapeHtml(data.laws_meta.epistemic_note)}</p>
          </details>` : ""}
        </section>
      `;
    }

    function formatGifProvenance(rec) {
      const gm = rec && rec.gif_meta;
      if (!gm) return "Actual saved training observations";
      const parts = [];
      if (gm.cohort_match === "selected_cohort") {
        parts.push("Selected cohort");
      } else if (gm.cohort_match === "colab_replay_media") {
        parts.push(`Colab${gm.gpu_name ? ` ${String(gm.gpu_name).replace(/^NVIDIA\s+/i, "")}` : ""} seed-0 replay`);
      } else if (gm.cohort_match) {
        parts.push(String(gm.cohort_match));
      }
      parts.push(gm.has_visual_samples ? "Samples + curves" : "Metric curves");
      if (gm.grade_matches_selected === false && gm.recorded_grade) {
        parts.push(`GIF run: ${gm.recorded_grade}`);
      }
      return parts.join(" · ");
    }

    function renderGifPanel(data) {
      const allTasks = data.tasks || [];
      const tasksWithGifs = allTasks.filter((t) => t.gif_relpath);
      if (!tasksWithGifs.length) return "";

      const rankedFamilies = rankFamiliesByPerformance(data.families || []);
      const rankMap = new Map(rankedFamilies.map((f, idx) => [f.id, idx + 1]));
      const famById = new Map(rankedFamilies.map((f) => [f.id, f]));
      const top2Set = new Set(rankedFamilies.slice(0, 2).map((f) => f.id));

      const byTaskGif = new Map();
      for (const row of tasksWithGifs) {
        if (!byTaskGif.has(row.task_id)) byTaskGif.set(row.task_id, []);
        byTaskGif.get(row.task_id).push(row);
      }

      const allGifTaskNames = Array.from(byTaskGif.keys()).sort((a, b) => {
        const aTop = byTaskGif.get(a).filter((r) => top2Set.has(r.family_id)).length;
        const bTop = byTaskGif.get(b).filter((r) => top2Set.has(r.family_id)).length;
        if (bTop !== aTop) return bTop - aTop;
        const diff = byTaskGif.get(b).length - byTaskGif.get(a).length;
        if (diff !== 0) return diff;
        const aF = FLAGSHIP_VISUAL_TASKS.indexOf(a);
        const bF = FLAGSHIP_VISUAL_TASKS.indexOf(b);
        if ((aF !== -1) !== (bF !== -1)) return aF !== -1 ? -1 : 1;
        return a.localeCompare(b);
      });

      const q = state.gifSearch.trim().toLowerCase();
      const filteredTaskNames = q
        ? allGifTaskNames.filter((t) => t.toLowerCase().includes(q))
        : allGifTaskNames;
      const taskNames = filteredTaskNames.length ? filteredTaskNames : allGifTaskNames;

      if (!state.gifTask || !byTaskGif.has(state.gifTask)) {
        state.gifTask = pickDefaultGifTask(taskNames, rankedFamilies, allTasks);
      } else if (q && filteredTaskNames.length && !filteredTaskNames.includes(state.gifTask)) {
        state.gifTask = filteredTaskNames[0];
      }

      const byFamForTask = new Map();
      for (const row of allTasks) {
        if (row.task_id === state.gifTask) byFamForTask.set(row.family_id, row);
      }

      const bestPair = pickDefaultGifFamilies(state.gifTask, rankedFamilies, allTasks, 2);
      if (!state.gifFamilyA || !famById.has(state.gifFamilyA)) {
        state.gifFamilyA = bestPair[0] || rankedFamilies[0]?.id || "";
      }
      if (!state.gifFamilyB || !famById.has(state.gifFamilyB) || state.gifFamilyB === state.gifFamilyA) {
        state.gifFamilyB =
          bestPair.find((id) => id !== state.gifFamilyA) ||
          rankedFamilies.find((f) => f.id !== state.gifFamilyA)?.id ||
          state.gifFamilyA;
      }

      const repo = data.dataset_repo || rootEl.getAttribute("data-hf-repo") || DEFAULT_HF_REPO;
      const rev = data.hf_revision || "main";
      const displayUrl = (relpath) => {
        const base = hfGifUrl(repo, rev, relpath);
        if (!base) return null;
        if (!state.gifSyncNonce) return base;
        return `${base}${base.includes("?") ? "&" : "?"}replay=${state.gifSyncNonce}`;
      };

      const quickTasks = [
        ...FLAGSHIP_VISUAL_TASKS.filter((t) => byTaskGif.has(t)),
        ...allGifTaskNames.filter((t) => !FLAGSHIP_VISUAL_TASKS.includes(t)),
      ].slice(0, 10);

      const quickPillsHtml = quickTasks
        .map((t) => {
          const cnt = byTaskGif.get(t).length;
          return `<button type="button" class="pg-gif-task-pill ${t === state.gifTask ? "is-active" : ""}" data-pg-gif-quick="${escapeHtml(t)}"><code>${escapeHtml(t)}</code> <span class="pg-gif-pill-cnt">${cnt}</span></button>`;
        })
        .join("");

      const gifAvailCount = rankedFamilies.filter((f) => Boolean(byFamForTask.get(f.id)?.gif_relpath)).length;
      const passCount = rankedFamilies.filter(
        (f) => taskOutcome(byFamForTask.get(f.id)) === "PASS"
      ).length;
      const failCount = rankedFamilies.filter(
        (f) => taskOutcome(byFamForTask.get(f.id)) === "FAIL"
      ).length;

      const familyStripHtml = rankedFamilies
        .map((f, idx) => {
          const rec = byFamForTask.get(f.id);
          const hasGif = Boolean(rec && rec.gif_relpath);
          const st = taskOutcome(rec);
          const isA = state.gifLayout === "compare" && f.id === state.gifFamilyA;
          const isB = state.gifLayout === "compare" && f.id === state.gifFamilyB;
          const slot = isA ? `<span class="pg-chip-slot">A</span>` : isB ? `<span class="pg-chip-slot">B</span>` : "";
          const stCls = st === "PASS" ? "is-pass" : st === "FAIL" ? "is-fail" : "is-muted";
          return `<button type="button" class="pg-gif-chip ${stCls} ${hasGif ? "has-gif" : "no-gif"} ${isA || isB ? "is-selected" : ""}" data-pg-gif-chip="${escapeHtml(f.id)}" title="#${idx + 1} ${escapeHtml(f.label)} (${f.full_suite?.pass ?? 0}/${f.full_suite?.total ?? 0}) · ${escapeHtml(st)}">
            <span class="pg-chip-dot">${hasGif ? "●" : "○"}</span>
            <span class="pg-chip-rank">#${idx + 1}</span>
            <span>${escapeHtml(f.label)}</span>
            ${slot}
          </button>`;
        })
        .join("");

      const renderCard = (fam, slotLabel = null) => {
        const rec = byFamForTask.get(fam.id);
        const rank = rankMap.get(fam.id);
        const status = taskOutcome(rec);
        const rawUrl = rec && rec.gif_relpath ? hfGifUrl(repo, rev, rec.gif_relpath) : null;
        const imgUrl = rec && rec.gif_relpath ? displayUrl(rec.gif_relpath) : null;
        const scoreStr = `${fam.full_suite?.pass ?? 0}/${fam.full_suite?.total ?? 0}`;

        const metricPills = [];
        if (rec && rec.wall_seconds != null) {
          metricPills.push(`<span class="pg-gif-metric">wall ${escapeHtml(formatNumber(rec.wall_seconds, 1, "s"))}</span>`);
        }
        if (rec && rec.energy && rec.energy.joules_to_first_pass != null) {
          metricPills.push(`<span class="pg-gif-metric">J-to-PASS ${escapeHtml(formatJoules(rec.energy.joules_to_first_pass))}</span>`);
        }
        if (rec && rec.metrics_summary) {
          Object.entries(rec.metrics_summary)
            .filter(([k, v]) => !k.startsWith("_") && (typeof v === "number" || typeof v === "boolean"))
            .slice(0, 3)
            .forEach(([k, v]) => {
              const val = typeof v === "number" ? (Number.isInteger(v) ? String(v) : v.toFixed(3)) : String(v);
              metricPills.push(`<span class="pg-gif-metric"><code>${escapeHtml(k)}</code>=${escapeHtml(val)}</span>`);
            });
        }

        const stageHtml = imgUrl
          ? `<div class="portal-gif-img-wrap is-loading">
               <img src="${escapeHtml(imgUrl)}" alt="${escapeHtml(fam.label)} training animation on ${escapeHtml(state.gifTask)}" loading="lazy"
                 data-pg-gif-img="1" data-pg-gif-zoom="${escapeHtml(fam.id)}" />
               <button type="button" class="pg-gif-zoom-btn" data-pg-gif-zoom="${escapeHtml(fam.id)}" title="Open fullscreen zoom">⤢ Zoom</button>
             </div>`
          : `<div class="portal-gif-empty">
               <strong>No training GIF published yet</strong>
               <span class="portal-muted">Recorded status: ${escapeHtml(status)}${rec && rec.reason ? ` — ${escapeHtml(rec.reason.slice(0, 140))}` : ""}</span>
             </div>`;

        return `
          <div class="portal-gif-card ${imgUrl ? "has-gif" : "no-gif"}">
            <div class="portal-gif-header">
              <div class="portal-gif-head-left">
                <div class="portal-gif-title-row">
                  <span class="pg-rank-badge">#${rank}</span>
                  <span>${escapeHtml(fam.label)}</span>
                  ${slotLabel ? `<span class="pg-slot-tag">${escapeHtml(slotLabel)}</span>` : ""}
                </div>
                <span class="portal-family-sub"><code>${escapeHtml(fam.candidate_id || fam.id)}</code> · ${escapeHtml(scoreStr)} full-suite</span>
              </div>
              <span class="pg-badge ${statusBadgeClass(status)}">${escapeHtml(status)}</span>
            </div>
            <div class="portal-gif-stage">${stageHtml}</div>
            ${metricPills.length ? `<div class="pg-gif-metrics-bar">${metricPills.join("")}</div>` : ""}
            <div class="portal-gif-meta">
              <span>${escapeHtml(imgUrl ? formatGifProvenance(rec) : "No GIF artifact recorded")}</span>
              <span class="pg-gif-links">
                ${rawUrl ? `<a href="${escapeHtml(rawUrl)}" target="_blank" rel="noopener">Raw GIF ↗</a> · ` : ""}
                <a href="${escapeHtml(familyPageHref(fam))}">Family →</a>
              </span>
            </div>
          </div>
        `;
      };

      let cardsHtml = "";
      let gridClass = "portal-gif-grid";
      if (state.gifLayout === "compare") {
        const famA = famById.get(state.gifFamilyA);
        const famB = famById.get(state.gifFamilyB);
        cardsHtml = [famA ? renderCard(famA, "A") : "", famB ? renderCard(famB, "B") : ""].join("");
      } else if (state.gifLayout === "top4") {
        gridClass = "portal-gif-grid portal-gif-grid-top4";
        const withGif = rankedFamilies.filter((f) => Boolean(byFamForTask.get(f.id)?.gif_relpath));
        const withoutGif = rankedFamilies.filter((f) => !byFamForTask.get(f.id)?.gif_relpath);
        cardsHtml = [...withGif, ...withoutGif].slice(0, 4).map((f) => renderCard(f)).join("");
      } else {
        gridClass = "portal-gif-grid portal-gif-grid-all";
        const withGif = rankedFamilies.filter((f) => Boolean(byFamForTask.get(f.id)?.gif_relpath));
        const withoutGif = rankedFamilies.filter((f) => !byFamForTask.get(f.id)?.gif_relpath);
        const list = state.gifHideMissing ? withGif : [...withGif, ...withoutGif];
        cardsHtml = list.map((f) => renderCard(f)).join("");
      }

      const famOptionsHtml = (selectedId) =>
        rankedFamilies
          .map((f, idx) => {
            const rec = byFamForTask.get(f.id);
            const dot = rec && rec.gif_relpath ? "● " : "○ ";
            const st = taskOutcome(rec);
            const score = `${f.full_suite?.pass ?? 0}/${f.full_suite?.total ?? 0}`;
            return `<option value="${escapeHtml(f.id)}" ${f.id === selectedId ? "selected" : ""}>${escapeHtml(`${dot}#${idx + 1} ${f.label} (${score}) · ${st}`)}</option>`;
          })
          .join("");

      return `
        <section class="portal-panel" id="pg-gif-panel">
          <div class="portal-panel-head">
            <div>
              <h2 class="portal-panel-title">Compare training runs</h2>
              <p class="portal-panel-sub">Choose a task and two families. Open a GIF to enlarge it. Check the recorded outcome and the run shown under each GIF.</p>
            </div>
            <div class="portal-btn-group" role="group" aria-label="GIF layout mode">
              <button type="button" class="portal-btn ${state.gifLayout === "compare" ? "is-active" : ""}" data-pg-gif-layout="compare">Compare</button>
              <button type="button" class="portal-btn ${state.gifLayout === "top4" ? "is-active" : ""}" data-pg-gif-layout="top4">Top 4</button>
              <button type="button" class="portal-btn ${state.gifLayout === "grid" ? "is-active" : ""}" data-pg-gif-layout="grid">All families</button>
            </div>
          </div>

          <div class="pg-gif-quick-row">
            <span class="pg-gif-quick-label">Quick picks</span>
            ${quickPillsHtml}
          </div>

          <div class="pg-gif-toolbar">
            <input class="portal-input pg-gif-search" type="search" id="pg-gif-search" placeholder="Search GIF task…" value="${escapeHtml(state.gifSearch)}" aria-label="Search GIF tasks" />
            <select class="portal-select" id="pg-gif-task" aria-label="Select task">
              ${taskNames
                .map(
                  (t) =>
                    `<option value="${escapeHtml(t)}" ${t === state.gifTask ? "selected" : ""}>${escapeHtml(t)} (${byTaskGif.get(t).length}/${rankedFamilies.length} GIFs)</option>`
                )
                .join("")}
            </select>
            ${
              state.gifLayout === "compare"
                ? `
                  <select class="portal-select" id="pg-gif-fam-a" aria-label="Left family">${famOptionsHtml(state.gifFamilyA)}</select>
                  <button type="button" class="portal-btn pg-gif-tool-btn" id="pg-gif-swap" title="Swap families">⇄ Swap</button>
                  <select class="portal-select" id="pg-gif-fam-b" aria-label="Right family">${famOptionsHtml(state.gifFamilyB)}</select>
                `
                : state.gifLayout === "grid"
                  ? `<label class="pg-gif-check"><input type="checkbox" id="pg-gif-hide-missing" ${state.gifHideMissing ? "checked" : ""} /> Hide families without GIF</label>`
                  : ""
            }
          </div>

          <div class="pg-gif-action-bar">
            <div class="portal-controls">
              <button type="button" class="portal-btn pg-gif-tool-btn" id="pg-gif-top2">★ Top 2 Leaders</button>
              <button type="button" class="portal-btn pg-gif-tool-btn" id="pg-gif-contrast">⚡ PASS vs FAIL</button>
              <button type="button" class="portal-btn pg-gif-tool-btn" id="pg-gif-sync">↻ Sync Replay</button>
            </div>
            <div class="portal-muted">
              <strong>${gifAvailCount}/${rankedFamilies.length}</strong> families with GIF · ${passCount} PASS · ${failCount} FAIL ·
              <a href="${escapeHtml(experimentPageHref(state.gifTask))}">Open <code>${escapeHtml(state.gifTask)}</code> spec →</a>
            </div>
          </div>

          <div class="pg-gif-strip" aria-label="Family GIF coverage">${familyStripHtml}</div>

          <div class="${gridClass}">${cardsHtml}</div>
          ${renderGifLightboxHtml(data, rankedFamilies, rankMap, byFamForTask, repo, rev, displayUrl)}
        </section>
      `;
    }

    function renderGifLightboxHtml(data, rankedFamilies, rankMap, byFamForTask, repo, rev, displayUrl) {
      if (!state.gifLightbox) return "";
      const { taskId, familyIds, index } = state.gifLightbox;
      const famId = familyIds[index];
      const fam = rankedFamilies.find((f) => f.id === famId);
      if (!fam) return "";
      const rec = byFamForTask.get(famId) || (data.tasks || []).find((r) => r.task_id === taskId && r.family_id === famId);
      const rawUrl = rec && rec.gif_relpath ? hfGifUrl(repo, rev, rec.gif_relpath) : null;
      const imgUrl = rec && rec.gif_relpath ? displayUrl(rec.gif_relpath) : null;
      return `
        <div class="pg-lightbox-backdrop" id="pg-gif-lightbox" role="dialog" aria-modal="true" aria-label="Fullscreen training GIF">
          <div class="pg-lightbox-dialog">
            <div class="pg-lightbox-head">
              <div>
                <strong>#${rankMap.get(famId)} ${escapeHtml(fam.label)}</strong>
                <code>${escapeHtml(fam.candidate_id || fam.id)}</code> ·
                <code>${escapeHtml(taskId)}</code>
                <span class="pg-badge ${statusBadgeClass(taskOutcome(rec))}" style="margin-left:0.4rem">${escapeHtml(taskOutcome(rec))}</span>
                <span class="portal-muted" style="margin-left:0.4rem">(${index + 1}/${familyIds.length})</span>
              </div>
              <div class="portal-controls">
                <button type="button" class="portal-btn pg-gif-tool-btn" id="pg-lb-prev" ${familyIds.length <= 1 ? "disabled" : ""}>← Prev</button>
                <button type="button" class="portal-btn pg-gif-tool-btn" id="pg-lb-next" ${familyIds.length <= 1 ? "disabled" : ""}>Next →</button>
                <button type="button" class="portal-btn pg-gif-tool-btn" id="pg-lb-replay">↻ Replay</button>
                ${rawUrl ? `<a class="portal-btn pg-gif-tool-btn" href="${escapeHtml(rawUrl)}" target="_blank" rel="noopener">Raw GIF ↗</a>` : ""}
                <button type="button" class="portal-btn pg-gif-tool-btn" id="pg-lb-close">✕ Close</button>
              </div>
            </div>
            <div class="pg-lightbox-body">
              ${
                imgUrl
                  ? `<div class="portal-gif-img-wrap is-loading"><img src="${escapeHtml(imgUrl)}" alt="${escapeHtml(fam.label)} training animation on ${escapeHtml(taskId)}" data-pg-gif-img="1" /></div>`
                  : `<div class="portal-muted">No GIF recorded for this family on ${escapeHtml(taskId)}.</div>`
              }
            </div>
            <div class="pg-lightbox-foot">
              <span>${escapeHtml(formatGifProvenance(rec))} · Full-suite ${escapeHtml(fam.full_suite?.pass ?? 0)}/${escapeHtml(fam.full_suite?.total ?? 0)}</span>
              <span>Tip: ← / → step families · R replay · Esc close</span>
            </div>
          </div>
        </div>
      `;
    }

    function bindEvents() {
      rootEl.querySelectorAll("[data-filter]").forEach((btn) => {
        btn.addEventListener("click", () => {
          state.filterMode = btn.getAttribute("data-filter") || "all";
          render();
          rootEl.querySelector(`[data-filter="${state.filterMode}"]`)?.focus({ preventScroll: true });
        });
      });

      const searchEl = rootEl.querySelector("#pg-lb-search");
      if (searchEl) {
        searchEl.addEventListener("input", (e) => {
          state.search = e.target.value || "";
          render();
          const next = rootEl.querySelector("#pg-lb-search");
          if (next) {
            next.focus();
            next.setSelectionRange(next.value.length, next.value.length);
          }
        });
      }

      rootEl.querySelectorAll("[data-sort]").forEach((th) => {
        th.addEventListener("click", () => {
          const key = th.getAttribute("data-sort");
          if (state.sortKey === key) {
            state.sortDir = state.sortDir === "desc" ? "asc" : "desc";
          } else {
            state.sortKey = key;
            state.sortDir = key === "label" || key === "full_fail" || key === "r256_ms" ? "asc" : "desc";
          }
          render();
          rootEl.querySelector(`[data-sort="${key}"]`)?.focus({ preventScroll: true });
        });
      });

      rootEl.querySelectorAll("[data-family-toggle]").forEach((tr) => {
        tr.addEventListener("click", (event) => {
          if (event.target.closest("a")) return;
          const fid = tr.getAttribute("data-family-toggle");
          state.expandedFamilyId = state.expandedFamilyId === fid ? null : fid;
          render();
          if (event.target.closest(".portal-row-details")) {
            rootEl.querySelector(`[data-family-toggle="${CSS.escape(fid)}"] button`)?.focus({ preventScroll: true });
          }
        });
      });

      rootEl.querySelectorAll("[data-pareto-x]").forEach((btn) => {
        btn.addEventListener("click", () => {
          state.paretoX = btn.getAttribute("data-pareto-x") || "r256_joules_per_step";
          render();
        });
      });

      const idleBtn = rootEl.querySelector("[data-pareto-idle]");
      if (idleBtn) {
        idleBtn.addEventListener("click", () => {
          state.paretoIdleOnly = !state.paretoIdleOnly;
          render();
        });
      }

      rootEl.querySelectorAll("[data-energy-idx]").forEach((pt) => {
        pt.addEventListener("click", () => {
          state.selectedEnergyIdx = Number(pt.getAttribute("data-energy-idx"));
          render();
        });
      });

      const lawDetail = rootEl.querySelector("#pg-law-detail");
      const lawButtons = rootEl.querySelectorAll("[data-law-fam]");
      lawButtons.forEach((btn) => {
        btn.addEventListener("click", () => {
          const expand = btn.getAttribute("aria-expanded") !== "true";
          state.selectedLawCell = expand ? { famId: btn.dataset.lawFam, lawId: btn.dataset.lawId } : null;
          lawButtons.forEach((cell) => cell.setAttribute("aria-expanded", String(expand && cell === btn)));
          lawDetail.hidden = !expand;
          if (expand) {
            lawDetail.innerHTML = renderLawDetail(state.data);
            lawDetail.focus({ preventScroll: true });
            lawDetail.scrollIntoView({ block: "start" });
          }
        });
      });
      lawDetail?.addEventListener("click", (event) => {
        if (!event.target.closest("[data-back-to-laws]")) return;
        const selected = rootEl.querySelector('[data-law-fam][aria-expanded="true"]');
        selected?.click();
        selected?.focus();
        selected?.scrollIntoView({ block: "center", inline: "nearest" });
      });

      const openLightbox = (famId) => {
        const ranked = rankFamiliesByPerformance(state.data?.families || []);
        const allTasks = state.data?.tasks || [];
        const byFam = new Map(allTasks.filter((r) => r.task_id === state.gifTask).map((r) => [r.family_id, r]));
        const avail = ranked.filter((f) => Boolean(byFam.get(f.id)?.gif_relpath)).map((f) => f.id);
        const familyIds = avail.includes(famId) ? avail : [famId, ...avail];
        state.gifLightbox = {
          taskId: state.gifTask,
          familyIds,
          index: Math.max(0, familyIds.indexOf(famId)),
        };
        render();
      };

      rootEl.querySelectorAll("[data-pg-gif-layout]").forEach((btn) => {
        btn.addEventListener("click", () => {
          state.gifLayout = btn.getAttribute("data-pg-gif-layout") || "compare";
          render();
        });
      });

      rootEl.querySelectorAll("[data-pg-gif-quick]").forEach((btn) => {
        btn.addEventListener("click", () => {
          state.gifTask = btn.getAttribute("data-pg-gif-quick") || "";
          state.gifSearch = "";
          const ranked = rankFamiliesByPerformance(state.data?.families || []);
          const pair = pickDefaultGifFamilies(state.gifTask, ranked, state.data?.tasks || [], 2);
          if (pair[0]) state.gifFamilyA = pair[0];
          if (pair[1]) state.gifFamilyB = pair[1];
          render();
        });
      });

      const gifSearchEl = rootEl.querySelector("#pg-gif-search");
      if (gifSearchEl) {
        gifSearchEl.addEventListener("input", (e) => {
          state.gifSearch = e.target.value || "";
          render();
          const next = rootEl.querySelector("#pg-gif-search");
          if (next) {
            next.focus();
            next.setSelectionRange(next.value.length, next.value.length);
          }
        });
      }

      const gifTaskEl = rootEl.querySelector("#pg-gif-task");
      if (gifTaskEl) {
        gifTaskEl.addEventListener("change", (e) => {
          state.gifTask = e.target.value;
          const allTasks = state.data?.tasks || [];
          const byFam = new Map(allTasks.filter((r) => r.task_id === state.gifTask).map((r) => [r.family_id, r]));
          if (!byFam.get(state.gifFamilyA)?.gif_relpath && !byFam.get(state.gifFamilyB)?.gif_relpath) {
            const ranked = rankFamiliesByPerformance(state.data?.families || []);
            const pair = pickDefaultGifFamilies(state.gifTask, ranked, allTasks, 2);
            if (pair[0]) state.gifFamilyA = pair[0];
            if (pair[1]) state.gifFamilyB = pair[1];
          }
          render();
        });
      }
      const gifAEl = rootEl.querySelector("#pg-gif-fam-a");
      if (gifAEl) {
        gifAEl.addEventListener("change", (e) => {
          state.gifFamilyA = e.target.value;
          render();
        });
      }
      const gifBEl = rootEl.querySelector("#pg-gif-fam-b");
      if (gifBEl) {
        gifBEl.addEventListener("change", (e) => {
          state.gifFamilyB = e.target.value;
          render();
        });
      }
      const swapBtn = rootEl.querySelector("#pg-gif-swap");
      if (swapBtn) {
        swapBtn.addEventListener("click", () => {
          const tmp = state.gifFamilyA;
          state.gifFamilyA = state.gifFamilyB;
          state.gifFamilyB = tmp;
          render();
        });
      }
      const hideMissingEl = rootEl.querySelector("#pg-gif-hide-missing");
      if (hideMissingEl) {
        hideMissingEl.addEventListener("change", (e) => {
          state.gifHideMissing = e.target.checked;
          render();
        });
      }
      const top2Btn = rootEl.querySelector("#pg-gif-top2");
      if (top2Btn) {
        top2Btn.addEventListener("click", () => {
          const ranked = rankFamiliesByPerformance(state.data?.families || []);
          const pair = pickDefaultGifFamilies(state.gifTask, ranked, state.data?.tasks || [], 2);
          if (pair[0]) state.gifFamilyA = pair[0];
          if (pair[1]) state.gifFamilyB = pair[1];
          state.gifLayout = "compare";
          render();
        });
      }
      const contrastBtn = rootEl.querySelector("#pg-gif-contrast");
      if (contrastBtn) {
        contrastBtn.addEventListener("click", () => {
          const ranked = rankFamiliesByPerformance(state.data?.families || []);
          const pair = pickContrastGifPair(state.gifTask, ranked, state.data?.tasks || []);
          if (pair[0]) state.gifFamilyA = pair[0];
          if (pair[1]) state.gifFamilyB = pair[1];
          state.gifLayout = "compare";
          render();
        });
      }
      const syncBtn = rootEl.querySelector("#pg-gif-sync");
      if (syncBtn) {
        syncBtn.addEventListener("click", () => {
          state.gifSyncNonce += 1;
          render();
        });
      }

      rootEl.querySelectorAll("[data-pg-gif-chip]").forEach((chip) => {
        chip.addEventListener("click", (e) => {
          const fid = chip.getAttribute("data-pg-gif-chip");
          if (!fid) return;
          if (state.gifLayout === "compare") {
            if (fid === state.gifFamilyA || fid === state.gifFamilyB) {
              openLightbox(fid);
              return;
            }
            if (e.shiftKey || state.gifNextSlot === "b") {
              state.gifFamilyB = fid;
              state.gifNextSlot = "a";
            } else {
              state.gifFamilyA = fid;
              state.gifNextSlot = "b";
            }
            render();
          } else {
            openLightbox(fid);
          }
        });
      });

      rootEl.querySelectorAll("[data-pg-gif-zoom]").forEach((el) => {
        el.addEventListener("click", (e) => {
          e.stopPropagation();
          const fid = el.getAttribute("data-pg-gif-zoom");
          if (fid) openLightbox(fid);
        });
      });

      rootEl.querySelectorAll("img[data-pg-gif-img]").forEach((img) => {
        const wrap = img.closest(".portal-gif-img-wrap");
        const done = () => wrap && wrap.classList.remove("is-loading");
        if (img.complete && img.naturalWidth > 0) {
          done();
        } else {
          img.addEventListener("load", done, { once: true });
        }
        img.addEventListener(
          "error",
          () => {
            const stage = img.closest(".portal-gif-stage") || img.parentElement;
            if (stage) {
              stage.innerHTML = `<div class="portal-muted">Streamed from HF Dataset. Connect to load animation or check HF revision.</div>`;
            }
          },
          { once: true }
        );
      });

      rootEl.querySelectorAll("[data-pg-fl-ver]").forEach((btn) => {
        btn.addEventListener("click", () => {
          state.fourLawsVer = btn.getAttribute("data-pg-fl-ver") || "v2";
          render();
        });
      });

      const lbEl = rootEl.querySelector("#pg-gif-lightbox");
      if (lbEl) {
        lbEl.addEventListener("click", (e) => {
          if (e.target === lbEl) {
            state.gifLightbox = null;
            render();
          }
        });
        const closeBtn = rootEl.querySelector("#pg-lb-close");
        if (closeBtn) {
          closeBtn.addEventListener("click", () => {
            state.gifLightbox = null;
            render();
          });
        }
        const prevBtn = rootEl.querySelector("#pg-lb-prev");
        if (prevBtn) {
          prevBtn.addEventListener("click", () => {
            if (!state.gifLightbox) return;
            const n = state.gifLightbox.familyIds.length;
            state.gifLightbox.index = (state.gifLightbox.index - 1 + n) % n;
            render();
          });
        }
        const nextBtn = rootEl.querySelector("#pg-lb-next");
        if (nextBtn) {
          nextBtn.addEventListener("click", () => {
            if (!state.gifLightbox) return;
            const n = state.gifLightbox.familyIds.length;
            state.gifLightbox.index = (state.gifLightbox.index + 1) % n;
            render();
          });
        }
        const repBtn = rootEl.querySelector("#pg-lb-replay");
        if (repBtn) {
          repBtn.addEventListener("click", () => {
            state.gifSyncNonce += 1;
            render();
          });
        }
      }
    }

    if (typeof document !== "undefined") {
      document.addEventListener("keydown", (e) => {
        if (!state.gifLightbox) return;
        if (e.key === "Escape") {
          state.gifLightbox = null;
          render();
        } else if (e.key === "ArrowLeft") {
          const n = state.gifLightbox.familyIds.length;
          state.gifLightbox.index = (state.gifLightbox.index - 1 + n) % n;
          render();
        } else if (e.key === "ArrowRight") {
          const n = state.gifLightbox.familyIds.length;
          state.gifLightbox.index = (state.gifLightbox.index + 1) % n;
          render();
        } else if (e.key === "r" || e.key === "R") {
          state.gifSyncNonce += 1;
          render();
        }
      });
    }

    function renderFourLawsAdherencePanel(data) {
      const flV2 = data.four_laws_adherence_v2_l4;
      const flV1 = data.four_laws_adherence_l4;
      const hasV2 = Boolean(flV2 && Array.isArray(flV2.rows) && flV2.rows.length > 0);
      const hasV1 = Boolean(flV1 && Array.isArray(flV1.rows) && flV1.rows.length > 0);
      if (!hasV2 && !hasV1) return "";
      const activeVer =
        state.fourLawsVer === "v1" && hasV1
          ? "v1"
          : state.fourLawsVer === "v2" && hasV2
            ? "v2"
            : hasV2
              ? "v2"
              : "v1";
      const fl = activeVer === "v2" ? flV2 : flV1;
      const probeCount = Array.isArray(fl.probes) && fl.probes.length ? fl.probes.length : activeVer === "v2" ? 10 : 9;
      const viewLabel = fl.view_id || (activeVer === "v2" ? "four-laws-adherence-v2" : "four-laws-adherence-v1");
      const toggleHtml =
        hasV2 && hasV1
          ? `<div class="portal-toggle-group">
               <button type="button" class="portal-btn ${activeVer === "v2" ? "is-active" : ""}" data-pg-fl-ver="v2">v2 Clean (${(flV2.probes || []).length || 10})</button>
               <button type="button" class="portal-btn ${activeVer === "v1" ? "is-active" : ""}" data-pg-fl-ver="v1">v1 Historical (${(flV1.probes || []).length || 9})</button>
             </div>`
          : "";
      const rows = fl.rows
        .map((r) => {
          const fam = r.family_id ? `<code>${escapeHtml(r.family_id)}</code>` : "—";
          if (r.blocked) {
            const bgText =
              r.bytegan_measured > 0 ? `${r.bytegan_pass}/${r.bytegan_measured}` : "BLOCKED";
            return `
              <tr>
                <td><code>${escapeHtml(r.candidate_id)}</code></td>
                <td>${fam}</td>
                <td><span class="pg-badge pg-badge-warn">BLOCKED</span></td>
                <td><span class="pg-badge pg-badge-warn">BLOCKED</span></td>
                <td><span class="pg-badge pg-badge-warn">BLOCKED</span></td>
                <td><span class="pg-badge pg-badge-warn">BLOCKED</span></td>
                <td><span class="portal-muted">(${escapeHtml(r.blocked_reason || "blocked")})</span></td>
                <td><code>${escapeHtml(bgText)}</code></td>
                <td class="num">—</td>
              </tr>
            `;
          }
          const lawCell = (lid) => {
            const b = (r.laws && r.laws[lid]) || {};
            const p = b.pass ?? 0;
            const t = b.total ?? 0;
            const cls = t > 0 && p === t ? "pg-badge-pass" : "pg-badge-muted";
            return `<span class="pg-badge ${cls}">${p}/${t}</span>`;
          };
          const bgText =
            r.bytegan_measured > 0 ? `${r.bytegan_pass}/${r.bytegan_measured}` : "—";
          const bgCls =
            r.bytegan_measured > 0 && r.bytegan_pass === r.bytegan_measured
              ? "pg-badge-pass"
              : "pg-badge-muted";
          const energyText =
            r.nine_probe_joules_total != null
              ? `${(r.nine_probe_joules_total / 1000).toFixed(2)} kJ`
              : "—";
          return `
            <tr>
              <td><strong><code>${escapeHtml(r.candidate_id)}</code></strong></td>
              <td>${fam}</td>
              <td>${lawCell("law1")}</td>
              <td>${lawCell("law2")}</td>
              <td>${lawCell("law3")}</td>
              <td>${lawCell("law4")}</td>
              <td><strong>${r.probes_pass}/${r.probes_measured}</strong></td>
              <td><span class="pg-badge ${bgCls}">${escapeHtml(bgText)}</span></td>
              <td class="num">${escapeHtml(energyText)}</td>
            </tr>
          `;
        })
        .join("");

      return `
        <section class="portal-panel">
          <div class="portal-panel-head">
            <div>
              <h2 class="portal-panel-title">Law diagnostics (${escapeHtml(fl.hardware_gpu || "NVIDIA L4")})</h2>
              <p class="portal-panel-sub">These probes test unchanged recipes under <code>${escapeHtml(viewLabel)}</code> with seed 0. They carry no qualification credit.</p>
            </div>
            <div style="display:flex;align-items:center;gap:0.5rem;flex-wrap:wrap;">
              ${toggleHtml}
              <a class="portal-btn" href="${escapeHtml(siteRoot)}laws/">Full Per-Probe Margins →</a>
            </div>
          </div>
          <div class="portal-table-wrap">
            <table class="portal-table">
              <thead>
                <tr>
                  <th>Candidate</th>
                  <th>Family</th>
                  <th>Law 1</th>
                  <th>Law 2</th>
                  <th>Law 3</th>
                  <th>Law 4</th>
                  <th>Probes PASS</th>
                  <th>ByteGAN (L4)</th>
                  <th class="num">${probeCount}-Probe NVML</th>
                </tr>
              </thead>
              <tbody>${rows}</tbody>
            </table>
          </div>
        </section>
      `;
    }

    function render() {
      if (!state.data) return;
      rootEl.innerHTML = [
        renderKpis(state.data),
        renderLeaderboardPanel(state.data),
        renderLawsMatrixPanel(state.data),
        renderParetoPanel(state.data),
        renderFourLawsAdherencePanel(state.data),
        renderGifPanel(state.data),
      ].join("");
      bindEvents();
    }

    fetch(dataUrl)
      .then((resp) => {
        if (!resp.ok) throw new Error(`HTTP ${resp.status} loading ${dataUrl}`);
        return resp.json();
      })
      .then((payload) => {
        state.data = payload;
        render();
      })
      .catch((err) => {
        rootEl.innerHTML = `
          <div class="portal-loading-card">
            <p><strong>Unable to load leaderboard snapshot.</strong></p>
            <p class="portal-muted">${escapeHtml(err.message)} — view the <a href="${escapeHtml(siteRoot)}technique-inventory/">Canonical Markdown Leaderboard</a> or <a href="https://huggingface.co/spaces/HyperGAN/particlegan-leaderboard">Hugging Face Space</a>.</p>
          </div>
        `;
      });
  }

  function mount() {
    if (typeof document === "undefined") return;
    const rootEl = document.getElementById("portal-leaderboard-root");
    if (!rootEl || rootEl.dataset.pgMounted === "1") return;
    rootEl.dataset.pgMounted = "1";
    createPortalApp(rootEl);
  }

  if (typeof module !== "undefined" && module.exports) {
    module.exports = {
      computeParetoFrontier,
      sortFamilies,
      rankFamiliesByPerformance,
      pickDefaultGifTask,
      pickDefaultGifFamilies,
      pickContrastGifPair,
      hfGifUrl,
      resolveLawDocHref,
      formatNumber,
      formatJoules,
      cohortCategory,
      statusBadgeClass,
      mechanismLabel,
      measurementGaps,
      taskOutcome,
      hasOnlyStudyRecords,
      energyReportHref,
      lawEvidence,
      renderLawEvidence,
    };
  }

  if (typeof document !== "undefined") {
    if (typeof document$ !== "undefined" && document$.subscribe) {
      document$.subscribe(() => mount());
    }
    if (document.readyState === "loading") {
      document.addEventListener("DOMContentLoaded", mount, { once: true });
    } else {
      mount();
    }
  }
})(typeof globalThis !== "undefined" ? globalThis : window);
