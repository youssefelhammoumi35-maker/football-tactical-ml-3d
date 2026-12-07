/* ============================================================================
   TactiScope 3D — Frontend Application (Three.js + Plotly + FastAPI REST)
   ============================================================================ */

const STATE = {
  theme: localStorage.getItem("tactiscope_theme") || "ucl",
  overview: null,
  metrics: null,
  galaxyPlayers: [],
  teamsAll: [],
  cmpIdxA: null,
  cmpIdxB: null,
  fitResponse: null,
  fitSelectedIdx: 0,
  simTimer: null,
  threeInitialized: false,
  threeRefs: null,
  galaxyLoaded: false,
  teamsLoaded: false,
  scoutingLoaded: false,
  benchmarksLoaded: false,
  compareLoaded: false,
};

const THEME_CONFIGS = {
  ucl: {
    label: "UCL Night",
    isLight: false,
    fontColor: "#f1f5f9",
    plotBg: "rgba(6, 15, 36, 0.72)",
    sceneBg: "rgba(4, 10, 26, 0.94)",
    gridColor: "#1b315e",
    zeroColor: "#3b82f6",
    polarBg: "rgba(8, 18, 42, 0.78)",
    grassA: "#0c4a34",
    grassB: "#0f5c41",
    lineColor: 0xffffff,
    gridHelperA: 0x3b82f6,
    gridHelperB: 0x0f2554,
    particleColor: 0xfbbf24,
  },
  pitch: {
    label: "Pitch Pro",
    isLight: false,
    fontColor: "#f0fdf4",
    plotBg: "rgba(10, 18, 14, 0.76)",
    sceneBg: "rgba(7, 12, 10, 0.94)",
    gridColor: "#1a3326",
    zeroColor: "#22c55e",
    polarBg: "rgba(12, 22, 17, 0.8)",
    grassA: "#115e32",
    grassB: "#15733d",
    lineColor: 0xeaff00,
    gridHelperA: 0x22c55e,
    gridHelperB: 0x10281b,
    particleColor: 0xeaff00,
  },
  light: {
    label: "Clair",
    isLight: true,
    fontColor: "#0f172a",
    plotBg: "rgba(248, 250, 252, 0.95)",
    sceneBg: "rgba(241, 245, 249, 0.98)",
    gridColor: "#cbd5e1",
    zeroColor: "#64748b",
    polarBg: "rgba(248, 250, 252, 0.95)",
    grassA: "#15803d",
    grassB: "#16a34a",
    lineColor: 0xffffff,
    gridHelperA: 0x94a3b8,
    gridHelperB: 0xdbeafe,
    particleColor: 0x0284c7,
  },
  gold: {
    label: "Obsidian",
    isLight: false,
    fontColor: "#f5f2eb",
    plotBg: "rgba(15, 15, 19, 0.82)",
    sceneBg: "rgba(10, 10, 13, 0.96)",
    gridColor: "#2a2720",
    zeroColor: "#d4af37",
    polarBg: "rgba(18, 17, 15, 0.85)",
    grassA: "#141418",
    grassB: "#1d1c22",
    lineColor: 0xd4af37,
    gridHelperA: 0xd4af37,
    gridHelperB: 0x24211b,
    particleColor: 0xd4af37,
  },
};

function getThemeCfg() {
  return THEME_CONFIGS[STATE.theme] || THEME_CONFIGS.ucl;
}

function getPlotLayout(extra = {}) {
  const t = getThemeCfg();
  return {
    paper_bgcolor: "rgba(0,0,0,0)",
    plot_bgcolor: t.plotBg,
    font: { color: t.fontColor, family: "Inter, Segoe UI, sans-serif", size: 12 },
    margin: { l: 48, r: 22, t: 32, b: 44 },
    ...extra,
  };
}

function makeGrassTexture(colorA, colorB) {
  const c = document.createElement("canvas");
  c.width = 512;
  c.height = 512;
  const ctx = c.getContext("2d");
  const stripes = 12;
  const sw = c.width / stripes;
  for (let i = 0; i < stripes; i++) {
    ctx.fillStyle = i % 2 === 0 ? colorA : colorB;
    ctx.fillRect(i * sw, 0, sw + 1, c.height);
  }
  const tex = new THREE.CanvasTexture(c);
  tex.needsUpdate = true;
  return tex;
}

function applyTheme(themeId, rerender = true) {
  if (!THEME_CONFIGS[themeId]) themeId = "ucl";
  STATE.theme = themeId;
  localStorage.setItem("tactiscope_theme", themeId);
  document.documentElement.setAttribute("data-theme", themeId);

  const tag = document.getElementById("active-theme-tag");
  if (tag) tag.textContent = THEME_CONFIGS[themeId].label;

  document.querySelectorAll(".theme-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.themeId === themeId);
  });

  // Mettre à jour le terrain 3D Three.js en direct
  if (STATE.threeRefs) {
    const t = getThemeCfg();
    STATE.threeRefs.pitchMat.map = makeGrassTexture(t.grassA, t.grassB);
    STATE.threeRefs.pitchMat.needsUpdate = true;
    STATE.threeRefs.lineMat.color.setHex(t.lineColor);
    STATE.threeRefs.partMat.color.setHex(t.particleColor);
  }

  // Re-rendre les graphiques Plotly actifs aux couleurs du thème
  if (rerender && STATE.overview) {
    triggerSimulation();
    if (STATE.galaxyLoaded) renderGalaxyPlot();
    if (STATE.compareLoaded && STATE.cmpIdxA !== null && STATE.cmpIdxB !== null) renderComparison();
    if (STATE.teamsLoaded) {
      loadTeamsCube();
      loadTrajectories();
    }
    if (STATE.scoutingLoaded && STATE.fitResponse) renderFitRecDetail(STATE.fitSelectedIdx || 0);
    if (STATE.benchmarksLoaded) loadBenchmarks();
  }
}

const PLOTLY_CONFIG = { responsive: true, displaylogo: false };

async function apiGet(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`API error ${res.status}: ${url}`);
  return res.json();
}

async function apiPost(url, body) {
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) throw new Error(`API POST error ${res.status}`);
  return res.json();
}

/* ============================================================================
   NAVIGATION & INITIALIZATION
   ============================================================================ */
document.querySelectorAll(".nav-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    const viewId = btn.dataset.view;
    document.querySelectorAll(".nav-btn").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".view-section").forEach((v) => v.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(viewId).classList.add("active");
    onViewActivated(viewId);
  });
});

async function onViewActivated(viewId) {
  if (viewId === "view-galaxy" && !STATE.galaxyLoaded) {
    STATE.galaxyLoaded = true;
    await loadGalaxy();
  } else if (viewId === "view-compare" && !STATE.compareLoaded) {
    STATE.compareLoaded = true;
    await initCompareDefaults();
  } else if (viewId === "view-teams" && !STATE.teamsLoaded) {
    STATE.teamsLoaded = true;
    await loadTeamsCube();
    await loadTrajectories();
  } else if (viewId === "view-scouting" && !STATE.scoutingLoaded) {
    STATE.scoutingLoaded = true;
    await runScouting();
  } else if (viewId === "view-benchmarks" && !STATE.benchmarksLoaded) {
    STATE.benchmarksLoaded = true;
    await loadBenchmarks();
  }
}

async function bootApp() {
  applyTheme(STATE.theme, false);
  document.querySelectorAll(".theme-btn").forEach((btn) => {
    btn.addEventListener("click", () => applyTheme(btn.dataset.themeId, true));
  });
  STATE.overview = await apiGet("/api/overview");
  renderKPIs();
  renderRoleInspectorGrid();
  initThreePitch();
  initFilterSelects();
  initSimulatorUI();
  setupCompareSearch();
  setupEventListeners();
}

/* ============================================================================
   1. COMMAND CENTER — KPIs + THREE.JS 3D HOLOGRAPHIC PITCH
   ============================================================================ */
function renderKPIs() {
  const k = STATE.overview.kpis;
  const items = [
    { label: "Joueurs-Saisons", value: k.n_players.toLocaleString("fr-FR"), sub: `${k.n_seasons} saisons (2017–2025)` },
    { label: "Équipes-Saisons", value: k.n_teams, sub: `${k.n_team_styles} philosophies K-Means` },
    { label: "Rôles Tactiques", value: k.n_roles, sub: `GMM Full • PCA ${k.pca_components}D (${k.pca_variance_pct}%)` },
    { label: "Profils Hybrides", value: k.n_hybrids.toLocaleString("fr-FR"), sub: `${k.hybrid_pct}% du Top 5 Européen` },
    { label: "Validation 5-fold CV", value: `${k.cv_accuracy_pct}%`, sub: `${k.cv_pure_accuracy_pct}% sur profils purs` },
    { label: "Variables Tactiques", value: k.n_tactical_features, sub: "5 piliers • 0 doublon • Per 90" },
  ];
  document.getElementById("kpi-grid").innerHTML = items
    .map(
      (i) => `
    <div class="kpi-card">
      <div class="kpi-label">${i.label}</div>
      <div class="kpi-value">${i.value}</div>
      <div class="kpi-sub">${i.sub}</div>
    </div>`
    )
    .join("");
}

function renderRoleInspectorGrid() {
  const roles = STATE.overview.roles;
  const grid = document.getElementById("pitch-role-grid");
  grid.innerHTML = roles
    .map(
      (r, idx) => `
    <div class="role-mini ${idx === 0 ? "active" : ""}" data-cid="${r.cluster_id}">
      <div style="display:flex; align-items:center; gap:6px; font-weight:700; font-size:12px;">
        <span style="width:9px; height:9px; border-radius:50%; background:${r.color}; display:inline-block;"></span>
        <span>${r.short}</span>
      </div>
      <div style="font-size:11px; color:var(--text-muted); margin-top:3px;">${r.count} joueurs • ${r.hybrid_pct}% hyb.</div>
    </div>`
    )
    .join("");

  grid.querySelectorAll(".role-mini").forEach((el) => {
    el.addEventListener("click", () => selectPitchRole(Number(el.dataset.cid)));
  });

  if (roles.length > 0) selectPitchRole(roles[0].cluster_id);
}

function selectPitchRole(cid) {
  const role = STATE.overview.roles.find((r) => r.cluster_id === cid);
  if (!role) return;
  document.querySelectorAll(".role-mini").forEach((el) => {
    el.classList.toggle("active", Number(el.dataset.cid) === cid);
  });
  document.getElementById("pitch-role-badge").textContent = `${role.line} • ${role.share_pct}%`;
  document.getElementById("pitch-role-badge").style.borderColor = role.color;

  const strengths = Object.entries(role.top_strengths_z)
    .slice(0, 4)
    .map(([k, v]) => `<span class="rec-pill">${k.replace("_p90", "").replace("__", "")}: +${v}σ</span>`)
    .join("");

  document.getElementById("pitch-role-detail").innerHTML = `
    <div style="font-size:16px; font-weight:800; color:${role.color}; margin-bottom:6px;">${role.name}</div>
    <p style="margin-bottom:10px; color:#cbd5e1;">${role.description}</p>
    <div style="display:flex; gap:14px; font-size:12px; margin-bottom:10px;">
      <span><strong>Effectif :</strong> ${role.count.toLocaleString("fr-FR")}</span>
      <span><strong>Pureté moy. :</strong> ${role.mean_purity_pct}%</span>
      <span><strong>Taux hybride :</strong> ${role.hybrid_pct}%</span>
    </div>
    <div class="rec-pills">${strengths}</div>
  `;
}

function initThreePitch() {
  if (STATE.threeInitialized || typeof THREE === "undefined") return;
  STATE.threeInitialized = true;

  const container = document.getElementById("three-pitch-container");
  const w = container.clientWidth || 720;
  const h = container.clientHeight || 440;

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(42, w / h, 0.1, 100);
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  renderer.setSize(w, h);
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  container.insertBefore(renderer.domElement, container.firstChild);

  // Lumières (projecteurs de stade + ambiance)
  const tCfg = getThemeCfg();
  scene.add(new THREE.AmbientLight(0xdbeafe, 0.95));
  const flood1 = new THREE.DirectionalLight(0xffffff, 1.15);
  flood1.position.set(10, 16, 8);
  scene.add(flood1);
  const flood2 = new THREE.DirectionalLight(0xfbbf24, 0.45);
  flood2.position.set(-10, 12, -8);
  scene.add(flood2);

  // Pelouse 3D réaliste à bandes tondues (CanvasTexture)
  const pitchW = 12, pitchH = 7.6;
  const planeGeo = new THREE.PlaneGeometry(pitchW, pitchH, 24, 16);
  const planeMat = new THREE.MeshStandardMaterial({
    map: makeGrassTexture(tCfg.grassA, tCfg.grassB),
    roughness: 0.78,
    metalness: 0.12,
  });
  const pitchMesh = new THREE.Mesh(planeGeo, planeMat);
  pitchMesh.rotation.x = -Math.PI / 2;
  scene.add(pitchMesh);

  // Socle de stade 3D élégant
  const baseMesh = new THREE.Mesh(
    new THREE.BoxGeometry(pitchW + 0.55, 0.22, pitchH + 0.55),
    new THREE.MeshStandardMaterial({ color: 0x0b162c, roughness: 0.6, metalness: 0.45 })
  );
  baseMesh.position.y = -0.12;
  scene.add(baseMesh);

  // Lignes blanches / dorées du terrain
  const lineMat = new THREE.LineBasicMaterial({ color: tCfg.lineColor, transparent: true, opacity: 0.92 });
  function addRect(x1, z1, x2, z2, y = 0.02) {
    const pts = [
      new THREE.Vector3(x1, y, z1),
      new THREE.Vector3(x2, y, z1),
      new THREE.Vector3(x2, y, z2),
      new THREE.Vector3(x1, y, z2),
      new THREE.Vector3(x1, y, z1),
    ];
    scene.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), lineMat));
  }
  addRect(-pitchW / 2, -pitchH / 2, pitchW / 2, pitchH / 2);
  // Ligne médiane
  scene.add(
    new THREE.Line(
      new THREE.BufferGeometry().setFromPoints([
        new THREE.Vector3(0, 0.02, -pitchH / 2),
        new THREE.Vector3(0, 0.02, pitchH / 2),
      ]),
      lineMat
    )
  );
  // Surfaces de réparation
  addRect(-pitchW / 2, -2.2, -pitchW / 2 + 2.0, 2.2);
  addRect(pitchW / 2 - 2.0, -2.2, pitchW / 2, 2.2);
  // Rond central
  const circlePts = [];
  for (let i = 0; i <= 48; i++) {
    const a = (i / 48) * Math.PI * 2;
    circlePts.push(new THREE.Vector3(Math.cos(a) * 1.2, 0.02, Math.sin(a) * 1.2));
  }
  scene.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(circlePts), lineMat));

  // 9 sphères lumineuses représentant les rôles GMM
  const roleMeshes = [];
  STATE.overview.roles.forEach((role) => {
    const px = (role.pitch_pos?.x || 0) * (pitchW * 0.44);
    const pz = (role.pitch_pos?.z || 0) * (pitchH * 0.42);
    const radius = 0.24 + (role.share_pct / 100) * 0.9;
    const col = new THREE.Color(role.color);

    const sphere = new THREE.Mesh(
      new THREE.SphereGeometry(radius, 24, 24),
      new THREE.MeshStandardMaterial({
        color: col,
        emissive: col,
        emissiveIntensity: 0.55,
        roughness: 0.25,
        metalness: 0.35,
      })
    );
    sphere.position.set(px, 0.65, pz);
    sphere.userData = { clusterId: role.cluster_id, baseY: 0.65, phase: Math.random() * Math.PI * 2 };
    scene.add(sphere);
    roleMeshes.push(sphere);

    // Pilier vertical holographique
    const beam = new THREE.Line(
      new THREE.BufferGeometry().setFromPoints([
        new THREE.Vector3(px, 0.02, pz),
        new THREE.Vector3(px, 0.65, pz),
      ]),
      new THREE.LineBasicMaterial({ color: col, transparent: true, opacity: 0.6 })
    );
    scene.add(beam);

    // Anneau au sol
    const ring = new THREE.Mesh(
      new THREE.RingGeometry(radius * 0.9, radius * 1.25, 32),
      new THREE.MeshBasicMaterial({ color: col, side: THREE.DoubleSide, transparent: true, opacity: 0.5 })
    );
    ring.rotation.x = -Math.PI / 2;
    ring.position.set(px, 0.03, pz);
    scene.add(ring);
  });

  // Particules flottantes ambiantes
  const partCount = 160;
  const partPos = new Float32Array(partCount * 3);
  for (let i = 0; i < partCount; i++) {
    partPos[i * 3] = (Math.random() - 0.5) * 16;
    partPos[i * 3 + 1] = Math.random() * 5 + 0.2;
    partPos[i * 3 + 2] = (Math.random() - 0.5) * 11;
  }
  const partGeo = new THREE.BufferGeometry();
  partGeo.setAttribute("position", new THREE.BufferAttribute(partPos, 3));
  const partMat = new THREE.PointsMaterial({ color: tCfg.particleColor, size: 0.065, transparent: true, opacity: 0.5 });
  const particles = new THREE.Points(partGeo, partMat);
  scene.add(particles);

  STATE.threeRefs = { pitchMat: planeMat, lineMat, partMat };

  // Contrôle orbite souris + raycaster au clic
  let theta = 0.32, phi = 0.72, dist = 13.8;
  let dragging = false, prevX = 0, prevY = 0, dragMoved = false;

  container.addEventListener("mousedown", (e) => {
    dragging = true;
    dragMoved = false;
    prevX = e.clientX;
    prevY = e.clientY;
  });
  window.addEventListener("mouseup", () => { dragging = false; });
  container.addEventListener("mousemove", (e) => {
    if (!dragging) return;
    const dx = e.clientX - prevX;
    const dy = e.clientY - prevY;
    if (Math.abs(dx) + Math.abs(dy) > 3) dragMoved = true;
    theta -= dx * 0.008;
    phi = Math.max(0.28, Math.min(1.38, phi + dy * 0.006));
    prevX = e.clientX;
    prevY = e.clientY;
  });
  container.addEventListener("wheel", (e) => {
    e.preventDefault();
    dist = Math.max(8, Math.min(20, dist + e.deltaY * 0.008));
  }, { passive: false });

  const raycaster = new THREE.Raycaster();
  const mouse = new THREE.Vector2();
  container.addEventListener("click", (e) => {
    if (dragMoved) return;
    const rect = renderer.domElement.getBoundingClientRect();
    mouse.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
    mouse.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
    raycaster.setFromCamera(mouse, camera);
    const hits = raycaster.intersectObjects(roleMeshes);
    if (hits.length > 0) {
      selectPitchRole(hits[0].object.userData.clusterId);
    }
  });

  function animate(t) {
    requestAnimationFrame(animate);
    if (!dragging) theta += 0.0018;
    camera.position.set(
      dist * Math.sin(phi) * Math.sin(theta),
      dist * Math.cos(phi),
      dist * Math.sin(phi) * Math.cos(theta)
    );
    camera.lookAt(0, 0.3, 0);
    roleMeshes.forEach((m) => {
      m.position.y = m.userData.baseY + Math.sin(t * 0.002 + m.userData.phase) * 0.1;
    });
    particles.rotation.y = t * 0.00012;
    renderer.render(scene, camera);
  }
  animate(0);

  window.addEventListener("resize", () => {
    const nw = container.clientWidth;
    const nh = container.clientHeight;
    if (nw > 0 && nh > 0) {
      camera.aspect = nw / nh;
      camera.updateProjectionMatrix();
      renderer.setSize(nw, nh);
    }
  });
}

/* ============================================================================
   POPULATE SHARED FILTER SELECTS
   ============================================================================ */
function initFilterSelects() {
  const { comps, seasons, roles, styles, squads } = STATE.overview;

  const compOpts = `<option value="ALL">Toutes les ligues (Top 5)</option>` +
    comps.map((c) => `<option value="${c}">${c}</option>`).join("");
  const seasonOptsAll = `<option value="0">Toutes les saisons (2017–2025)</option>` +
    seasons.map((s) => `<option value="${s.Season}">${s.Season_Label}</option>`).join("");
  const seasonOptsExact = seasons.map((s) => `<option value="${s.Season}">${s.Season_Label}</option>`).join("");
  const roleOpts = `<option value="-1">Tous les 9 rôles</option>` +
    roles.map((r) => `<option value="${r.cluster_id}">${r.name}</option>`).join("");
  const styleOpts = `<option value="-1">Toutes les 5 philosophies</option>` +
    styles.map((s) => `<option value="${s.style_id}">${s.name}</option>`).join("");
  const squadOpts = squads.map((sq) => `<option value="${sq}">${sq}</option>`).join("");

  document.getElementById("gal-comp").innerHTML = compOpts;
  document.getElementById("gal-season").innerHTML = seasonOptsAll;
  document.getElementById("gal-season").value = "2425"; // défaut fluide : saison 2024-25
  document.getElementById("gal-role").innerHTML = roleOpts;

  document.getElementById("team-comp").innerHTML = compOpts;
  document.getElementById("team-season").innerHTML = seasonOptsAll;
  document.getElementById("team-style").innerHTML = styleOpts;

  ["traj-club-1", "traj-club-2", "traj-club-3"].forEach((id, idx) => {
    const sel = document.getElementById(id);
    sel.innerHTML = squadOpts;
    sel.value = ["Arsenal", "Leverkusen", "Paris S-G"][idx];
    sel.addEventListener("change", loadTrajectories);
  });

  document.getElementById("fit-squad").innerHTML = squadOpts;
  document.getElementById("fit-squad").value = "Arsenal";
  document.getElementById("fit-season").innerHTML = seasonOptsExact;
  document.getElementById("fit-season").value = "2425";
  document.getElementById("fit-role").innerHTML = roleOpts;
  document.getElementById("fit-role").value = "5"; // Métronome / Regista par défaut
  document.getElementById("fit-comp").innerHTML = compOpts;
}

function setupEventListeners() {
  document.getElementById("gal-apply-btn").addEventListener("click", loadGalaxy);
  document.getElementById("gal-color-mode").addEventListener("change", renderGalaxyPlot);
  document.getElementById("team-apply-btn").addEventListener("click", loadTeamsCube);
  document.getElementById("fit-run-btn").addEventListener("click", runScouting);
}

/* ============================================================================
   2. GALAXIE PCA 3D
   ============================================================================ */
async function loadGalaxy() {
  const params = new URLSearchParams();
  const comp = document.getElementById("gal-comp").value;
  const season = document.getElementById("gal-season").value;
  const role = document.getElementById("gal-role").value;
  const hyb = document.getElementById("gal-hybrids").checked;
  const q = document.getElementById("gal-search").value.trim();

  if (comp && comp !== "ALL") params.set("comp", comp);
  if (season && season !== "0") params.set("season", season);
  if (role && role !== "-1") params.set("role_id", role);
  if (hyb) params.set("only_hybrids", "true");
  if (q) params.set("search", q);
  params.set("limit", "4500");

  const data = await apiGet(`/api/players?${params.toString()}`);
  STATE.galaxyPlayers = data.players;
  document.getElementById("galaxy-count-badge").textContent =
    `${data.returned.toLocaleString("fr-FR")} / ${data.total_matched.toLocaleString("fr-FR")} joueurs affichés`;
  renderGalaxyPlot();
}

function renderGalaxyPlot() {
  const players = STATE.galaxyPlayers;
  const mode = document.getElementById("gal-color-mode").value;
  const traces = [];

  if (mode === "entropy") {
    traces.push({
      type: "scatter3d",
      mode: "markers",
      name: "Entropie Hybride",
      x: players.map((p) => p.pc1),
      y: players.map((p) => p.pc2),
      z: players.map((p) => p.pc3),
      customdata: players.map((p) => p.idx),
      text: players.map(
        (p) =>
          `<b>${p.player}</b> (${p.squad}, ${p.season_label})<br>${p.role_short} (${p.prob_principal}%) • 2e: ${p.role_secondaire} (${p.prob_secondaire}%)<br>Entropie: ${p.entropy} ${p.is_hybrid ? "[HYBRIDE]" : ""}`
      ),
      hoverinfo: "text",
      marker: {
        size: 3.6,
        color: players.map((p) => p.entropy),
        colorscale: "Inferno",
        cmin: 0,
        cmax: 0.65,
        opacity: 0.85,
        colorbar: { title: "Entropie", thickness: 14 },
      },
    });
  } else {
    STATE.overview.roles.forEach((role) => {
      const sub = players.filter((p) => p.cluster_id === role.cluster_id);
      if (!sub.length) return;
      traces.push({
        type: "scatter3d",
        mode: "markers",
        name: `${role.short} (${sub.length})`,
        x: sub.map((p) => p.pc1),
        y: sub.map((p) => p.pc2),
        z: sub.map((p) => p.pc3),
        customdata: sub.map((p) => p.idx),
        text: sub.map(
          (p) =>
            `<b>${p.player}</b> (${p.squad}, ${p.season_label})<br>${p.role_name} (${p.prob_principal}%)<br>2e: ${p.role_secondaire} (${p.prob_secondaire}%) ${p.is_hybrid ? "⚡ HYBRIDE" : ""}`
        ),
        hoverinfo: "text",
        marker: { size: 3.6, color: role.color, opacity: 0.82 },
      });
    });
  }

  const t = getThemeCfg();
  const layout = getPlotLayout({
    margin: { l: 0, r: 0, t: 10, b: 0 },
    legend: { orientation: "h", y: -0.02, font: { size: 10.5 } },
    scene: {
      bgcolor: t.sceneBg,
      xaxis: { title: "PC1 (Hauteur terrain)", gridcolor: t.gridColor, zerolinecolor: t.zeroColor },
      yaxis: { title: "PC2 (Construction)", gridcolor: t.gridColor, zerolinecolor: t.zeroColor },
      zaxis: { title: "PC3 (Couloir ↔ Axe)", gridcolor: t.gridColor, zerolinecolor: t.zeroColor },
    },
  });

  const el = document.getElementById("galaxy-plot");
  Plotly.newPlot(el, traces, layout, PLOTLY_CONFIG);
  el.on("plotly_click", (evt) => {
    if (evt.points && evt.points.length > 0) {
      inspectPlayer(evt.points[0].customdata);
    }
  });
}

async function inspectPlayer(idx) {
  const p = await apiGet(`/api/players/${idx}`);
  const badge = document.getElementById("insp-badge");
  badge.className = p.is_hybrid ? "badge badge-hybrid" : "badge badge-pure";
  badge.textContent = p.is_hybrid ? `⚡ HYBRIDE (H=${p.entropy})` : `✓ RÔLE PUR (H=${p.entropy})`;

  const probHtml = p.probabilities
    .slice(0, 5)
    .map(
      (pr) => `
    <div class="prob-row">
      <span>${pr.role_short}</span>
      <div class="prob-track"><div class="prob-fill" style="width:${pr.prob_pct}%; background:${pr.color};"></div></div>
      <span style="text-align:right; font-weight:700;">${pr.prob_pct}%</span>
    </div>`
    )
    .join("");

  const simHtml = p.similar_players
    .map(
      (s) =>
        `<span class="btn-chip" onclick="inspectPlayer(${s.player_idx})">${s.player} (${s.season_label}) • ${s.similarity_pct}%</span>`
    )
    .join("");

  document.getElementById("player-inspector").innerHTML = `
    <div style="font-size:18px; font-weight:800; color:#fff;">${p.player}</div>
    <div style="font-size:12.5px; color:var(--accent-cyan); margin-bottom:10px;">
      ${p.squad} • ${p.comp} • ${p.season_label} • ${p.age} ans • ${p.pos} • ${p.min} min
    </div>
    <div style="background:rgba(11,20,38,0.8); padding:10px 12px; border-radius:10px; border:1px solid ${p.role_color}; margin-bottom:12px;">
      <div style="font-size:13.5px; font-weight:800; color:${p.role_color};">${p.role_name} (${p.prob_principal}%)</div>
      <div style="font-size:11.8px; color:var(--text-muted); margin-top:3px;">Secondaire : ${p.role_secondaire} (${p.prob_secondaire}%) • Buts: ${p.gls} | Passes D.: ${p.ast}</div>
    </div>
    <div style="font-size:11.5px; text-transform:uppercase; color:var(--text-muted); font-weight:700; margin-bottom:6px;">Top 5 Probabilités GMM</div>
    <div class="prob-list" style="margin-bottom:14px;">${probHtml}</div>
    <div style="font-size:11.5px; text-transform:uppercase; color:var(--text-muted); font-weight:700; margin-bottom:6px;">5 Sosies Statistiques (PCA 7D)</div>
    <div style="display:flex; flex-wrap:wrap; gap:6px;">${simHtml}</div>
  `;
}

/* ============================================================================
   3. SIMULATEUR TEMPS RÉEL GMM
   ============================================================================ */
function initSimulatorUI() {
  const sliders = STATE.overview.simulator_sliders;
  const presets = STATE.overview.simulator_presets;

  // Boutons Presets
  const pBar = document.getElementById("sim-preset-bar");
  pBar.innerHTML = Object.keys(presets)
    .map((name) => `<button class="btn-chip sim-preset-btn" data-preset="${name}">${name}</button>`)
    .join("");
  pBar.querySelectorAll(".sim-preset-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const vals = presets[btn.dataset.preset];
      Object.entries(vals).forEach(([k, v]) => {
        const inp = document.getElementById(`slider-${k}`);
        if (inp) {
          inp.value = v;
          document.getElementById(`sval-${k}`).textContent = Number(v).toFixed(2);
        }
      });
      triggerSimulation();
    });
  });

  // Grille des 12 curseurs
  const container = document.getElementById("sim-sliders");
  container.innerHTML = sliders
    .map(
      (s) => `
    <div class="slider-item">
      <div class="slider-head">
        <span>${s.label}</span>
        <span class="slider-val" id="sval-${s.key}">${s.median.toFixed(2)}</span>
      </div>
      <input type="range" id="slider-${s.key}" data-key="${s.key}"
        min="${s.min}" max="${s.max}" step="${s.step}" value="${s.median}" />
    </div>`
    )
    .join("");

  container.querySelectorAll('input[type="range"]').forEach((inp) => {
    inp.addEventListener("input", () => {
      document.getElementById(`sval-${inp.dataset.key}`).textContent = Number(inp.value).toFixed(2);
      clearTimeout(STATE.simTimer);
      STATE.simTimer = setTimeout(triggerSimulation, 110);
    });
  });

  document.getElementById("sim-reset-btn").addEventListener("click", () => {
    sliders.forEach((s) => {
      const inp = document.getElementById(`slider-${s.key}`);
      inp.value = s.median;
      document.getElementById(`sval-${s.key}`).textContent = s.median.toFixed(2);
    });
    triggerSimulation();
  });

  triggerSimulation();
}

async function triggerSimulation() {
  const features = {};
  STATE.overview.simulator_sliders.forEach((s) => {
    features[s.key] = Number(document.getElementById(`slider-${s.key}`).value);
  });

  const res = await apiPost("/api/predict/player-role", { features });

  const badge = document.getElementById("sim-hybrid-badge");
  badge.className = res.is_hybrid ? "badge badge-hybrid" : "badge badge-pure";
  badge.textContent = res.is_hybrid ? `⚡ PROFIL HYBRIDE (H=${res.entropy})` : `✓ PROFIL PUR (H=${res.entropy})`;

  document.getElementById("sim-result-header").innerHTML = `
    <div style="font-size:20px; font-weight:800; color:${res.role_color};">${res.role_name} (${res.prob_principal}%)</div>
    <div style="font-size:12.5px; color:var(--text-muted); margin-top:3px;">
      Rôle secondaire : <strong>${res.role_secondaire_short} (${res.prob_secondaire}%)</strong> • Coordonnées PCA : (${res.pc1}, ${res.pc2}, ${res.pc3})
    </div>
  `;

  document.getElementById("sim-prob-bars").innerHTML = res.probabilities
    .slice(0, 6)
    .map(
      (pr) => `
    <div class="prob-row">
      <span>${pr.role_short}</span>
      <div class="prob-track"><div class="prob-fill" style="width:${pr.prob_pct}%; background:${pr.color};"></div></div>
      <span style="text-align:right; font-weight:700;">${pr.prob_pct}%</span>
    </div>`
    )
    .join("");

  const rVals = [...res.radar.z_values, res.radar.z_values[0]];
  const rLbls = [...res.radar.labels, res.radar.labels[0]];
  const t = getThemeCfg();
  Plotly.newPlot(
    "sim-radar-plot",
    [
      {
        type: "scatterpolar",
        r: rVals,
        theta: rLbls,
        fill: "toself",
        fillcolor: "rgba(59,130,246,0.22)",
        line: { color: res.role_color, width: 2.5 },
        name: "Profil Simulé",
      },
    ],
    getPlotLayout({
      margin: { l: 40, r: 40, t: 24, b: 24 },
      polar: {
        bgcolor: t.polarBg,
        radialaxis: { visible: true, range: [-2, 2.8], gridcolor: t.gridColor, color: t.fontColor },
        angularaxis: { gridcolor: t.gridColor, color: t.fontColor },
      },
      showlegend: false,
    }),
    PLOTLY_CONFIG
  );

  document.getElementById("sim-similar-box").innerHTML = `
    <div style="font-size:11.5px; text-transform:uppercase; color:var(--text-muted); font-weight:700; margin-bottom:6px;">
      Top 5 Sosies Réels dans le Dataset
    </div>
    <div style="display:flex; flex-wrap:wrap; gap:6px;">
      ${res.similar_players
        .map((s) => `<span class="rec-pill">${s.player} (${s.squad} ${s.season_label}) — ${s.similarity_pct}%</span>`)
        .join("")}
    </div>
  `;
}

/* ============================================================================
   4. COMPARATEUR RADAR
   ============================================================================ */
function setupCompareSearch() {
  function bindSearch(inputId, resultsId, slot) {
    const inp = document.getElementById(inputId);
    const box = document.getElementById(resultsId);
    let timer = null;
    inp.addEventListener("input", () => {
      clearTimeout(timer);
      const q = inp.value.trim();
      if (q.length < 2) {
        box.classList.remove("open");
        return;
      }
      timer = setTimeout(async () => {
        const res = await apiGet(`/api/players?search=${encodeURIComponent(q)}&limit=12`);
        box.innerHTML = res.players
          .map(
            (p) =>
              `<div class="search-item" data-idx="${p.idx}" data-label="${p.player} (${p.squad} ${p.season_label})">
                 <strong>${p.player}</strong> — ${p.squad} (${p.season_label}) • <span style="color:${p.role_color}">${p.role_short}</span>
               </div>`
          )
          .join("");
        box.classList.add("open");
        box.querySelectorAll(".search-item").forEach((item) => {
          item.addEventListener("click", () => {
            inp.value = item.dataset.label;
            box.classList.remove("open");
            if (slot === "A") STATE.cmpIdxA = Number(item.dataset.idx);
            else STATE.cmpIdxB = Number(item.dataset.idx);
            if (STATE.cmpIdxA !== null && STATE.cmpIdxB !== null) renderComparison();
          });
        });
      }, 180);
    });
    document.addEventListener("click", (e) => {
      if (!box.contains(e.target) && e.target !== inp) box.classList.remove("open");
    });
  }

  bindSearch("cmp-search-a", "cmp-results-a", "A");
  bindSearch("cmp-search-b", "cmp-results-b", "B");

  document.querySelectorAll(".cmp-preset").forEach((btn) => {
    btn.addEventListener("click", () => loadComparePreset(btn.dataset.a, btn.dataset.b));
  });
}

async function initCompareDefaults() {
  await loadComparePreset("Kylian Mbappé", "Lionel Messi");
}

async function loadComparePreset(nameA, nameB) {
  const [ra, rb] = await Promise.all([
    apiGet(`/api/players?search=${encodeURIComponent(nameA)}&limit=5`),
    apiGet(`/api/players?search=${encodeURIComponent(nameB)}&limit=5`),
  ]);
  if (ra.players.length && rb.players.length) {
    const pa = ra.players[0];
    const pb = rb.players[0];
    STATE.cmpIdxA = pa.idx;
    STATE.cmpIdxB = pb.idx;
    document.getElementById("cmp-search-a").value = `${pa.player} (${pa.squad} ${pa.season_label})`;
    document.getElementById("cmp-search-b").value = `${pb.player} (${pb.squad} ${pb.season_label})`;
    await renderComparison();
  }
}

async function renderComparison() {
  const data = await apiGet(`/api/compare?idx_a=${STATE.cmpIdxA}&idx_b=${STATE.cmpIdxB}`);
  const a = data.player_a;
  const b = data.player_b;
  const lbls = [...a.radar.labels, a.radar.labels[0]];

  const t = getThemeCfg();
  Plotly.newPlot(
    "compare-radar-plot",
    [
      {
        type: "scatterpolar",
        r: [...a.radar.z_values, a.radar.z_values[0]],
        theta: lbls,
        fill: "toself",
        fillcolor: "rgba(37,99,235,0.22)",
        line: { color: "#3b82f6", width: 2.6 },
        name: `${a.player} (${a.season_label})`,
      },
      {
        type: "scatterpolar",
        r: [...b.radar.z_values, b.radar.z_values[0]],
        theta: lbls,
        fill: "toself",
        fillcolor: "rgba(245,158,11,0.22)",
        line: { color: "#f59e0b", width: 2.6 },
        name: `${b.player} (${b.season_label})`,
      },
    ],
    getPlotLayout({
      margin: { l: 42, r: 42, t: 28, b: 32 },
      legend: { orientation: "h", y: -0.08 },
      polar: {
        bgcolor: t.polarBg,
        radialaxis: { visible: true, range: [-2, 3.2], gridcolor: t.gridColor, color: t.fontColor },
        angularaxis: { gridcolor: t.gridColor, color: t.fontColor },
      },
    }),
    PLOTLY_CONFIG
  );

  document.getElementById("compare-summary-badges").innerHTML = [
    { p: a, col: "#38bdf8" },
    { p: b, col: "#f97316" },
  ]
    .map(
      ({ p, col }) => `
    <div style="background:rgba(11,20,38,0.85); border:1px solid ${col}; border-radius:10px; padding:10px;">
      <div style="font-weight:800; color:${col}; font-size:13.5px;">${p.player} (${p.season_label})</div>
      <div style="font-size:11.5px; color:var(--text-muted);">${p.squad} • ${p.role_short} (${p.prob_principal}%)</div>
      <div style="margin-top:4px;">
        <span class="badge ${p.is_hybrid ? "badge-hybrid" : "badge-pure"}">${p.is_hybrid ? "HYBRIDE" : "PUR"} • H=${p.entropy}</span>
      </div>
    </div>`
    )
    .join("");

  document.getElementById("compare-table-wrap").innerHTML = `
    <table class="data-table">
      <thead><tr><th>Axe Tactique</th><th>${a.player}</th><th>${b.player}</th><th>Δ (Z-score)</th></tr></thead>
      <tbody>
        ${data.deltas
          .map(
            (d) => `
          <tr>
            <td>${d.label}</td>
            <td style="color:#7dd3fc; font-weight:700;">${d.a_raw}</td>
            <td style="color:#fdba74; font-weight:700;">${d.b_raw}</td>
            <td style="font-weight:700; color:${d.diff_z >= 0 ? "#34d399" : "#fda4af"}">${d.diff_z >= 0 ? "+" : ""}${d.diff_z}σ</td>
          </tr>`
          )
          .join("")}
      </tbody>
    </table>
  `;
}

/* ============================================================================
   5. CUBE TACTIQUE 3D DES ÉQUIPES & TRAJECTOIRES 2017–2025
   ============================================================================ */
async function loadTeamsCube() {
  const params = new URLSearchParams();
  const comp = document.getElementById("team-comp").value;
  const season = document.getElementById("team-season").value;
  const style = document.getElementById("team-style").value;
  if (comp && comp !== "ALL") params.set("comp", comp);
  if (season && season !== "0") params.set("season", season);
  if (style && style !== "-1") params.set("style_id", style);

  const data = await apiGet(`/api/teams?${params.toString()}`);
  const teams = data.teams;
  const traces = [];

  STATE.overview.styles.forEach((st) => {
    const sub = teams.filter((t) => t.style_id === st.style_id);
    if (!sub.length) return;
    traces.push({
      type: "scatter3d",
      mode: "markers",
      name: `${st.short} (${sub.length})`,
      x: sub.map((t) => t.possession),
      y: sub.map((t) => t.pressing_haut),
      z: sub.map((t) => t.verticalite),
      text: sub.map(
        (t) =>
          `<b>${t.squad} (${t.season_label})</b><br>${t.comp}<br>Style: ${t.style_name}<br>Poss: ${t.possession} | Press: ${t.pressing_haut} | Vert: ${t.verticalite}`
      ),
      hoverinfo: "text",
      marker: { size: 5.5, color: st.color, opacity: 0.85, line: { color: "#050912", width: 0.5 } },
    });
  });

  const t = getThemeCfg();
  Plotly.newPlot(
    "teams-cube-plot",
    traces,
    getPlotLayout({
      margin: { l: 0, r: 0, t: 10, b: 0 },
      legend: { orientation: "h", y: -0.02, font: { size: 10.5 } },
      scene: {
        bgcolor: t.sceneBg,
        xaxis: { title: "Possession (Z)", gridcolor: t.gridColor },
        yaxis: { title: "Pressing Haut (Z)", gridcolor: t.gridColor },
        zaxis: { title: "Verticalité (Z)", gridcolor: t.gridColor },
      },
    }),
    PLOTLY_CONFIG
  );
}

async function loadTrajectories() {
  const clubs = [
    document.getElementById("traj-club-1").value,
    document.getElementById("traj-club-2").value,
    document.getElementById("traj-club-3").value,
  ];
  const colors = ["#ef4444", "#10b981", "#38bdf8"];
  const responses = await Promise.all(clubs.map((c) => apiGet(`/api/teams/trajectory/${encodeURIComponent(c)}`)));

  const traces = responses.map((res, idx) => ({
    type: "scatter",
    mode: "lines+markers+text",
    name: res.squad,
    x: res.seasons.map((s) => s.possession),
    y: res.seasons.map((s) => s.pressing_haut),
    text: res.seasons.map((s, i) => (i === 0 || i === res.seasons.length - 1 ? s.season_label.slice(2) : "")),
    textposition: "top center",
    hovertext: res.seasons.map(
      (s) =>
        `<b>${res.squad} (${s.season_label})</b><br>Style: ${s.style_short}<br>Poss: ${s.possession} | Press: ${s.pressing_haut} | Vert: ${s.verticalite}`
    ),
    hoverinfo: "text",
    line: { color: colors[idx], width: 2.8 },
    marker: { size: 8, color: colors[idx] },
  }));

  const t = getThemeCfg();
  Plotly.newPlot(
    "teams-traj-plot",
    traces,
    getPlotLayout({
      xaxis: { title: "Indice de Possession (Z-score)", gridcolor: t.gridColor, zerolinecolor: t.zeroColor },
      yaxis: { title: "Indice de Pressing Haut (Z-score)", gridcolor: t.gridColor, zerolinecolor: t.zeroColor },
      legend: { orientation: "h", y: 1.08 },
    }),
    PLOTLY_CONFIG
  );
}

/* ============================================================================
   6. SCOUTING & TACTICAL FIT ENGINE
   ============================================================================ */
async function runScouting() {
  const squad = document.getElementById("fit-squad").value;
  const season = document.getElementById("fit-season").value;
  const roleId = document.getElementById("fit-role").value;
  const maxAge = document.getElementById("fit-max-age").value;
  const comp = document.getElementById("fit-comp").value;
  const minMin = document.getElementById("fit-min-min").value;

  const params = new URLSearchParams({
    squad,
    season,
    role_id: roleId,
    candidate_season: season,
    comp_filter: comp,
    min_minutes: minMin,
    exclude_current_squad: "true",
    top_n: "12",
  });
  if (maxAge) params.set("max_age", maxAge);

  const res = await apiGet(`/api/recommend/players-for-team?${params.toString()}`);
  STATE.fitResponse = res;

  const t = res.team;
  document.getElementById("fit-team-banner").innerHTML = `
    <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:14px;">
      <div>
        <div style="font-size:19px; font-weight:800; color:#fff;">${t.squad} <span style="color:var(--accent-cyan);">(${t.season_label})</span></div>
        <div style="font-size:12.5px; color:var(--text-muted); margin-top:2px;">
          ${t.comp} • Philosophie K-Means : <strong style="color:#34d399;">${t.style_name}</strong> • Cible : <strong>${res.target_role}</strong>
        </div>
      </div>
      <div style="display:flex; gap:14px; font-size:12.5px;">
        <div class="kpi-card" style="padding:8px 14px; min-width:115px;">
          <div class="kpi-label">Possession</div>
          <div style="font-size:18px; font-weight:800; color:#38bdf8;">${t.possession_100}/100</div>
        </div>
        <div class="kpi-card" style="padding:8px 14px; min-width:115px;">
          <div class="kpi-label">Pressing Haut</div>
          <div style="font-size:18px; font-weight:800; color:#10b981;">${t.pressing_haut_100}/100</div>
        </div>
        <div class="kpi-card" style="padding:8px 14px; min-width:115px;">
          <div class="kpi-label">Verticalité</div>
          <div style="font-size:18px; font-weight:800; color:#f97316;">${t.verticalite_100}/100</div>
        </div>
      </div>
    </div>
  `;

  document.getElementById("fit-cand-count").textContent = `${res.candidates_evaluated} candidats évalués`;

  const listEl = document.getElementById("fit-rec-list");
  if (!res.recommendations.length) {
    listEl.innerHTML = `<p style="color:var(--text-muted); font-size:13px;">Aucun candidat ne correspond à ces filtres. Élargis l'âge max ou réduis le seuil de minutes.</p>`;
    return;
  }

  listEl.innerHTML = res.recommendations
    .map(
      (rec, i) => `
    <div class="rec-card ${i === 0 ? "selected" : ""}" data-ridx="${i}">
      <div class="rec-top">
        <div>
          <span style="color:var(--accent-cyan); font-weight:800; margin-right:6px;">#${rec.rank}</span>
          <strong style="font-size:14.5px; color:#fff;">${rec.player}</strong>
          ${rec.is_hybrid ? `<span class="badge badge-hybrid" style="margin-left:6px;">HYBRIDE</span>` : ""}
        </div>
        <div class="rec-score">${rec.tactical_fit_score}%</div>
      </div>
      <div class="rec-meta">
        ${rec.squad} (${rec.comp.split("-")[1] || rec.comp}) • ${rec.age} ans • ${rec.minutes} min • ${rec.role_short}
      </div>
      <div class="rec-meta" style="color:#94a3b8; font-size:11.5px;">
        Style: <strong>${rec.style_fit_score}%</strong> · Rôle GMM: <strong>${rec.role_fit_score}%</strong> · ADN Club: <strong>${rec.dna_fit_score}%</strong>
      </div>
      <div class="rec-pills">
        ${rec.top_strengths.slice(0, 2).map((s) => `<span class="rec-pill">✓ ${s.label_fr.replace(" / 90", "")}</span>`).join("")}
      </div>
    </div>`
    )
    .join("");

  listEl.querySelectorAll(".rec-card").forEach((card) => {
    card.addEventListener("click", () => {
      listEl.querySelectorAll(".rec-card").forEach((c) => c.classList.remove("selected"));
      card.classList.add("selected");
      renderFitRecDetail(Number(card.dataset.ridx));
    });
  });

  renderFitRecDetail(0);
}

function renderFitRecDetail(ridx) {
  STATE.fitSelectedIdx = ridx;
  const res = STATE.fitResponse;
  const rec = res.recommendations[ridx];
  if (!rec) return;

  const t = getThemeCfg();
  const lbls = [...rec.radar.labels, rec.radar.labels[0]];
  const traces = [
    {
      type: "scatterpolar",
      r: [...rec.radar.z_values, rec.radar.z_values[0]],
      theta: lbls,
      fill: "toself",
      fillcolor: "rgba(16,185,129,0.25)",
      line: { color: "#10b981", width: 2.6 },
      name: `${rec.player} (${rec.squad})`,
    },
  ];

  if (res.prototype_radar_z) {
    const pVals = rec.radar.keys.map((k) => res.prototype_radar_z[k]);
    traces.push({
      type: "scatterpolar",
      r: [...pVals, pVals[0]],
      theta: lbls,
      fill: "toself",
      fillcolor: "rgba(59,130,246,0.16)",
      line: { color: "#3b82f6", width: 2.2, dash: "dash" },
      name: `Prototype idéal ${res.team.squad}`,
    });
  }

  Plotly.newPlot(
    "fit-radar-plot",
    traces,
    getPlotLayout({
      margin: { l: 44, r: 44, t: 24, b: 30 },
      legend: { orientation: "h", y: -0.08 },
      polar: {
        bgcolor: t.polarBg,
        radialaxis: { visible: true, range: [-2, 3.0], gridcolor: t.gridColor, color: t.fontColor },
        angularaxis: { gridcolor: t.gridColor, color: t.fontColor },
      },
    }),
    PLOTLY_CONFIG
  );

  const sHtml = rec.top_strengths
    .map((s) => `<span class="rec-pill">✓ ${s.label_fr} (Joueur ${s.player_z >= 0 ? "+" : ""}${s.player_z}σ vs Cible ${s.club_target_z >= 0 ? "+" : ""}${s.club_target_z}σ)</span>`)
    .join("");
  const wHtml = rec.watchouts.length
    ? rec.watchouts
        .map((w) => `<span class="rec-pill warn">⚠ ${w.label_fr} (Écart ${w.gap_z}σ)</span>`)
        .join("")
    : `<span class="rec-pill">Aucun point de vigilance majeur face au prototype du club</span>`;

  document.getElementById("fit-selected-explain").innerHTML = `
    <div style="font-weight:800; font-size:15px; color:#fff; margin-bottom:6px;">
      ${rec.player} → ${res.team.squad} (${res.team.season_label}) — Compatibilité : <span style="color:#34d399;">${rec.tactical_fit_score}%</span>
    </div>
    <div style="font-size:12px; color:var(--text-muted); margin-bottom:8px;">
      Rôle principal : <strong>${rec.role_principal}</strong> · Secondaire : ${rec.role_secondaire} · Probabilité rôle cible : <strong>${rec.prob_target_role_pct}%</strong>
    </div>
    <div style="font-size:11.5px; color:var(--text-muted); font-weight:700; margin-bottom:4px;">POINTS FORTS D'ADÉQUATION</div>
    <div class="rec-pills" style="margin-bottom:10px;">${sHtml}</div>
    <div style="font-size:11.5px; color:var(--text-muted); font-weight:700; margin-bottom:4px;">POINTS DE VIGILANCE</div>
    <div class="rec-pills">${wHtml}</div>
  `;
}

/* ============================================================================
   7. BENCHMARKS & MÉTRIQUES ML
   ============================================================================ */
async function loadBenchmarks() {
  const m = await apiGet("/api/metrics");
  STATE.metrics = m;

  const t = getThemeCfg();
  // 1) PCA Scree + Horn + CumVar
  const sp = m.pca.spectrum_top15;
  Plotly.newPlot(
    "bench-pca-plot",
    [
      { type: "bar", name: "Valeur propre λ", x: sp.map((d) => d.pc), y: sp.map((d) => d.eigenvalue), marker: { color: sp.map((_, i) => (i < 7 ? "#3b82f6" : "#64748b")) } },
      { type: "scatter", mode: "lines+markers", name: "Seuil Horn (95%)", x: sp.map((d) => d.pc), y: sp.map((d) => d.horn_95pct), line: { color: "#f43f5e", width: 2.2 } },
      { type: "scatter", mode: "lines+markers", name: "Variance cumulée (%)", x: sp.map((d) => d.pc), y: sp.map((d) => d.cum_variance_pct), yaxis: "y2", line: { color: "#10b981", width: 2.4 } },
    ],
    getPlotLayout({
      yaxis: { title: "Valeur propre (λ)", gridcolor: t.gridColor },
      yaxis2: { title: "Cumul (%)", overlaying: "y", side: "right", range: [0, 102], showgrid: false },
      legend: { orientation: "h", y: 1.12 },
    }),
    PLOTLY_CONFIG
  );

  // 2) GMM BIC Grid
  const grid = m.clustering.gmm_grid;
  const bicTraces = [
    { cov: "full", name: "GMM Full", col: "#3b82f6" },
    { cov: "diag", name: "GMM Diag", col: "#f59e0b" },
    { cov: "tied", name: "GMM Tied", col: "#8b5cf6" },
  ].map(({ cov, name, col }) => {
    const sub = grid.filter((g) => g.covariance_type === cov);
    return {
      type: "scatter",
      mode: "lines+markers",
      name,
      x: sub.map((g) => g.k),
      y: sub.map((g) => g.bic / 1000),
      line: { color: col, width: 2.5 },
    };
  });
  Plotly.newPlot(
    "bench-bic-plot",
    bicTraces,
    getPlotLayout({
      xaxis: { title: "Nombre de rôles (K)", dtick: 1, gridcolor: t.gridColor },
      yaxis: { title: "BIC (milliers — ↓ meilleur)", gridcolor: t.gridColor },
      legend: { orientation: "h", y: 1.12 },
    }),
    PLOTLY_CONFIG
  );

  // 3) 5-fold CV Benchmark
  const cv = m.validation.cv_benchmark;
  Plotly.newPlot(
    "bench-cv-plot",
    [
      { type: "bar", name: "Accuracy Globale (%)", x: cv.map((c) => c.model), y: cv.map((c) => c.accuracy_mean * 100), marker: { color: "#3b82f6" } },
      { type: "bar", name: "Accuracy Profils Purs (%)", x: cv.map((c) => c.model), y: cv.map((c) => c.accuracy_pure_players * 100), marker: { color: "#10b981" } },
      { type: "bar", name: "Accuracy Profils Hybrides (%)", x: cv.map((c) => c.model), y: cv.map((c) => c.accuracy_hybrid_players * 100), marker: { color: "#fbbf24" } },
    ],
    getPlotLayout({
      barmode: "group",
      yaxis: { title: "Score (%)", range: [55, 102], gridcolor: t.gridColor },
      legend: { orientation: "h", y: 1.12 },
    }),
    PLOTLY_CONFIG
  );

  // 4) Confusion Matrix Heatmap
  const cmLabels = m.validation.confusion_matrix_ordered_labels;
  Plotly.newPlot(
    "bench-cm-plot",
    [
      {
        type: "heatmap",
        z: m.validation.confusion_matrix_norm_pct,
        x: cmLabels,
        y: cmLabels,
        colorscale: "Blues",
        texttemplate: "%{z:.1f}%",
        textfont: { size: 9.5 },
      },
    ],
    getPlotLayout({
      margin: { l: 110, r: 20, t: 20, b: 95 },
      yaxis: { autorange: "reversed" },
    }),
    PLOTLY_CONFIG
  );

  // 5) Feature Importance (Top 15 Permutation)
  const top15 = m.validation.feature_importance.slice(0, 15).reverse();
  Plotly.newPlot(
    "bench-imp-plot",
    [
      {
        type: "bar",
        orientation: "h",
        x: top15.map((f) => f.perm_importance * 100),
        y: top15.map((f) => f.label_fr),
        marker: { color: "#3b82f6" },
      },
    ],
    getPlotLayout({
      margin: { l: 195, r: 20, t: 18, b: 42 },
      xaxis: { title: "Baisse d'Accuracy si permutée (pts %)", gridcolor: t.gridColor },
    }),
    PLOTLY_CONFIG
  );

  // 6) Micro <-> Macro Lift Heatmap
  const liftObj = m.team_styles.role_lift_by_style;
  const styleKeys = Object.keys(liftObj);
  const roleKeys = Object.keys(liftObj[styleKeys[0]]);
  const zMat = styleKeys.map((sk) => roleKeys.map((rk) => liftObj[sk][rk]));
  Plotly.newPlot(
    "bench-lift-plot",
    [
      {
        type: "heatmap",
        z: zMat,
        x: roleKeys,
        y: styleKeys,
        colorscale: "RdBu",
        reversescale: true,
        zmid: 1.0,
        texttemplate: "×%{z:.2f}",
        textfont: { size: 10 },
      },
    ],
    getPlotLayout({
      margin: { l: 135, r: 20, t: 18, b: 90 },
      yaxis: { autorange: "reversed" },
    }),
    PLOTLY_CONFIG
  );
}

bootApp().catch((err) => {
  console.error("Erreur initialisation TactiScope 3D:", err);
});
