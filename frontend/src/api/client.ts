import type {
  CompareResponse,
  GlobalSearchResponse,
  MethodologyResponse,
  MetricsResponse,
  OverviewResponse,
  PlayerDetailResponse,
  PlayersListResponse,
  PredictRoleResponse,
  ScoutingResponse,
  TeamDetailResponse,
  TeamRecord,
  TeamTrajectoryResponse,
} from "@/types/api";

async function request<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    headers: { Accept: "application/json", ...(init?.headers ?? {}) },
    ...init,
  });
  if (!res.ok) {
    const body = await res.text().catch(() => res.statusText);
    throw new Error(`API ${res.status} — ${body}`);
  }
  return res.json() as Promise<T>;
}

export const api = {
  overview: () => request<OverviewResponse>("/api/overview"),
  methodology: () => request<MethodologyResponse>("/api/methodology"),
  metrics: () => request<MetricsResponse>("/api/metrics"),
  globalSearch: (q: string) =>
    request<GlobalSearchResponse>(`/api/search/global?q=${encodeURIComponent(q)}`),
  players: (params: Record<string, string | number | boolean>) => {
    const sp = new URLSearchParams();
    Object.entries(params).forEach(([k, v]) => {
      if (v !== undefined && v !== "" && v !== null) sp.set(k, String(v));
    });
    return request<PlayersListResponse>(`/api/players?${sp.toString()}`);
  },
  playerDetail: (idx: number) => request<PlayerDetailResponse>(`/api/players/${idx}`),
  predictRole: (features: Record<string, number>) =>
    request<PredictRoleResponse>("/api/predict/player-role", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ features }),
    }),
  compare: (idxA: number, idxB: number) =>
    request<CompareResponse>(`/api/compare?idx_a=${idxA}&idx_b=${idxB}`),
  teams: (params: Record<string, string | number>) => {
    const sp = new URLSearchParams();
    Object.entries(params).forEach(([k, v]) => {
      if (v !== undefined && v !== "") sp.set(k, String(v));
    });
    return request<{ total: number; teams: TeamRecord[] }>(`/api/teams?${sp.toString()}`);
  },
  teamTrajectory: (squad: string) =>
    request<TeamTrajectoryResponse>(`/api/teams/trajectory/${encodeURIComponent(squad)}`),
  teamDetail: (squad: string, season?: number | string) => {
    const sp = new URLSearchParams({ squad });
    if (season && Number(season) > 0) sp.set("season", String(season));
    return request<TeamDetailResponse>(`/api/teams/detail?${sp.toString()}`);
  },
  recommend: (params: Record<string, string | number | undefined>) => {
    const sp = new URLSearchParams();
    Object.entries(params).forEach(([k, v]) => {
      if (v !== undefined && v !== "") sp.set(k, String(v));
    });
    return request<ScoutingResponse>(`/api/recommend/players-for-team?${sp.toString()}`);
  },
};
