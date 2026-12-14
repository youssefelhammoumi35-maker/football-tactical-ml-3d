import { useEffect, useState, type ReactNode } from "react";
import { NavLink, useLocation, useNavigate } from "react-router-dom";
import { useQuery } from "@tanstack/react-query";
import { api } from "@/api/client";
import { useTheme } from "@/context/ThemeContext";
import { BrandLogo } from "@/components/BrandLogo";
import {
  IconChart,
  IconCube,
  IconDatabase,
  IconGrid,
  IconMoon,
  IconSearch,
  IconSidebar,
  IconSun,
  IconTarget,
  IconUser,
} from "@/components/Icons";

const ROUTE_TITLES: Record<string, string> = {
  "/": "Synthèse",
  "/donnees": "Données & Préparation",
  "/axe-1-joueurs": "Profilage Joueurs",
  "/axe-2-equipes": "Styles d'Équipes",
  "/axe-3-recrutement": "Recrutement & Tactical Fit",
  "/validation": "Benchmarks & Validation",
};

export function Layout({ children }: { children: ReactNode }) {
  const [collapsed, setCollapsed] = useState(false);
  const [cmdOpen, setCmdOpen] = useState(false);
  const [query, setQuery] = useState("");
  const { theme, toggleTheme } = useTheme();
  const location = useLocation();
  const navigate = useNavigate();

  const { data: overview } = useQuery({
    queryKey: ["overview"],
    queryFn: api.overview,
    staleTime: Infinity,
  });

  const { data: searchRes } = useQuery({
    queryKey: ["global-search", query],
    queryFn: () => api.globalSearch(query),
    enabled: cmdOpen && query.trim().length >= 2,
  });

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        setCmdOpen(true);
      } else if (e.key === "Escape") {
        setCmdOpen(false);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  const k = overview?.kpis;
  const pageTitle = ROUTE_TITLES[location.pathname] ?? "YYI-Tactical Fit";

  return (
    <div className={`shell ${collapsed ? "collapsed" : ""}`}>
      <aside className="sidebar">
        <div className="brand-bar">
          <div className="brand-id">
            <BrandLogo size={38} />
            <div className="brand-text">
              <div className="brand-name">YYI-Tactical Fit</div>
              <div className="brand-sub">Football Analytics ML</div>
            </div>
          </div>
          <button
            className="icon-btn"
            onClick={() => setCollapsed((c) => !c)}
            title="Réduire la navigation"
            aria-label="Toggle sidebar"
          >
            <IconSidebar />
          </button>
        </div>

        <nav aria-label="Navigation principale">
          <div className="nav-section">Général</div>
          <NavLink to="/" end className={({ isActive }) => `nav-link ${isActive ? "active" : ""}`}>
            <IconGrid />
            <span className="nav-label">Synthèse</span>
          </NavLink>
          <NavLink to="/donnees" className={({ isActive }) => `nav-link ${isActive ? "active" : ""}`}>
            <IconDatabase />
            <span className="nav-label">Données & Préparation</span>
          </NavLink>

          <div className="nav-section">Analyses ML</div>
          <NavLink to="/axe-1-joueurs" className={({ isActive }) => `nav-link ${isActive ? "active" : ""}`}>
            <IconUser />
            <span className="nav-label">Axe 1 • Joueurs</span>
          </NavLink>
          <NavLink to="/axe-2-equipes" className={({ isActive }) => `nav-link ${isActive ? "active" : ""}`}>
            <IconCube />
            <span className="nav-label">Axe 2 • Équipes</span>
          </NavLink>
          <NavLink to="/axe-3-recrutement" className={({ isActive }) => `nav-link ${isActive ? "active" : ""}`}>
            <IconTarget />
            <span className="nav-label">Axe 3 • Recrutement</span>
          </NavLink>

          <div className="nav-section">Évaluation</div>
          <NavLink to="/validation" className={({ isActive }) => `nav-link ${isActive ? "active" : ""}`}>
            <IconChart />
            <span className="nav-label">Benchmarks</span>
          </NavLink>
        </nav>

        <div className="sidebar-card">
          <div style={{ fontWeight: 600, color: "var(--ink-primary)", marginBottom: 4 }}>
            Top 5 Européen • 2017–2026
          </div>
          <div style={{ fontSize: 11.5, color: "var(--ink-muted)" }} className="mono">
            {k ? `${k.n_players.toLocaleString("fr-FR")} joueurs · ${k.n_teams} équipes` : "13 114 joueurs · 876 équipes"}
          </div>
        </div>
      </aside>

      <div className="stage">
        <header className="topbar">
          <div className="crumb">
            <span>YYI-Tactical Fit</span>
            <span>/</span>
            <strong>{pageTitle}</strong>
          </div>

          <div className="topbar-right">
            <button className="search-btn" type="button" onClick={() => setCmdOpen(true)}>
              <IconSearch />
              <span>Rechercher un joueur ou un club…</span>
              <kbd>Ctrl K</kbd>
            </button>

            <button
              className="icon-btn"
              type="button"
              onClick={toggleTheme}
              title={theme === "light" ? "Mode sombre" : "Mode clair"}
              aria-label="Changer le thème"
            >
              {theme === "light" ? <IconMoon /> : <IconSun />}
            </button>
          </div>
        </header>

        <main className="workspace">{children}</main>
      </div>

      {cmdOpen && (
        <div className="modal-bg" onClick={() => setCmdOpen(false)}>
          <div className="cmd-box" onClick={(e) => e.stopPropagation()}>
            <div style={{ display: "flex", alignItems: "center", gap: 10, padding: "12px 14px", borderBottom: "1px solid var(--border)" }}>
              <IconSearch />
              <input
                autoFocus
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="Ex : Yamal, Mbappé, Rodri, Arsenal, Paris S-G…"
                style={{ flex: 1, border: "none", outline: "none", background: "transparent", color: "var(--ink-primary)", fontSize: 14 }}
              />
              <kbd className="mono" style={{ fontSize: 11, color: "var(--ink-muted)" }}>ESC</kbd>
            </div>
            <div style={{ maxHeight: 360, overflowY: "auto", padding: 8 }}>
              {query.trim().length < 2 ? (
                <div style={{ padding: 18, textAlign: "center", color: "var(--ink-muted)", fontSize: 12.5 }}>
                  Saisis au moins 2 caractères pour rechercher.
                </div>
              ) : (
                <>
                  {searchRes?.players && searchRes.players.length > 0 && (
                    <>
                      <div style={{ fontSize: 10.5, fontWeight: 700, textTransform: "uppercase", color: "var(--ink-muted)", padding: "6px 10px" }}>
                        Joueurs
                      </div>
                      {searchRes.players.map((p) => (
                        <div
                          key={p.idx}
                          className="cmd-item"
                          onClick={() => {
                            setCmdOpen(false);
                            setQuery("");
                            navigate(`/axe-1-joueurs?tab=galaxy&player=${p.idx}`);
                          }}
                        >
                          <div>
                            <div style={{ fontWeight: 600 }}>{p.player}</div>
                            <div style={{ fontSize: 11.5, color: "var(--ink-muted)" }}>
                              {p.squad} • {p.season_label} • {p.role_short}
                            </div>
                          </div>
                          <span className="badge badge-neutral mono">
                            {p.market_value_m !== null ? `${p.market_value_m} M€` : p.season_label}
                          </span>
                        </div>
                      ))}
                    </>
                  )}
                  {searchRes?.teams && searchRes.teams.length > 0 && (
                    <>
                      <div style={{ fontSize: 10.5, fontWeight: 700, textTransform: "uppercase", color: "var(--ink-muted)", padding: "8px 10px 6px" }}>
                        Clubs
                      </div>
                      {searchRes.teams.map((t) => (
                        <div
                          key={`${t.squad}-${t.season}`}
                          className="cmd-item"
                          onClick={() => {
                            setCmdOpen(false);
                            setQuery("");
                            navigate(`/axe-3-recrutement?squad=${encodeURIComponent(t.squad)}&season=${t.season}`);
                          }}
                        >
                          <div>
                            <div style={{ fontWeight: 600 }}>{t.squad}</div>
                            <div style={{ fontSize: 11.5, color: "var(--ink-muted)" }}>
                              {t.comp} • {t.season_label}
                            </div>
                          </div>
                          <span className="badge badge-emerald">{t.style_short}</span>
                        </div>
                      ))}
                    </>
                  )}
                  {searchRes && searchRes.players.length === 0 && searchRes.teams.length === 0 && (
                    <div style={{ padding: 18, textAlign: "center", color: "var(--ink-muted)", fontSize: 12.5 }}>
                      Aucun résultat pour « {query} ».
                    </div>
                  )}
                </>
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
