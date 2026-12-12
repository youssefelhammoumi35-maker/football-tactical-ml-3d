/**
 * app/static/js/api.js
 * Client HTTP centralisé avec cache léger et gestion propre des erreurs.
 */

const cache = new Map();

export async function apiGet(url, { useCache = false } = {}) {
  if (useCache && cache.has(url)) {
    return cache.get(url);
  }
  const res = await fetch(url, { headers: { Accept: "application/json" } });
  if (!res.ok) {
    const text = await res.text().catch(() => res.statusText);
    throw new Error(`HTTP ${res.status}: ${text}`);
  }
  const data = await res.json();
  if (useCache) cache.set(url, data);
  return data;
}

export async function apiPost(url, body) {
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json", Accept: "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) {
    const text = await res.text().catch(() => res.statusText);
    throw new Error(`HTTP ${res.status}: ${text}`);
  }
  return res.json();
}
