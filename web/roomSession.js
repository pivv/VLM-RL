// Keep the game's share path, never the seat credential or an old query string.
export function inviteUrl(code) {
  const url = new URL(location.pathname, location.origin);
  url.searchParams.set("room", code);
  return url.href;
}

// Privacy settings can throw on the window property itself. Quota errors
// can also surface later, after a seat has already been allocated.
function browserStore(name) {
  const memory = new Map();
  let temporary = false;
  function access(method, key, value) {
    if (!temporary) {
      try {
        return window[name][method](key, value);
      } catch {
        temporary = true;
      }
    }
    if (method === "getItem") return memory.get(key) ?? null;
    if (method === "setItem") memory.set(key, String(value));
    else memory.delete(key);
  }
  return {
    getItem: (key) => access("getItem", key),
    setItem: (key, value) => access("setItem", key, value),
    removeItem: (key) => access("removeItem", key),
    get temporary() { return temporary; },
  };
}

export const preferences = browserStore("localStorage");
export const tab = browserStore("sessionStorage");
export const storageWarning = "사이트 저장이 제한돼 있어요. 새로고침하거나 탭을 닫으면 자리를 잃을 수 있어요.";

// One private seat credential per friend room.
export function roomSession(key) {
  const last = key + "-last-room";
  const prefix = key + "-room-";
  function current() {
    const data = tab.getItem(key);
    if (data == null) return null;
    try {
      const { code, token } = JSON.parse(data);
      if (typeof code === "string" && typeof token === "string")
        return { code, token };
    } catch {
      // Ignore a corrupt tab entry without discarding saved friend seats.
    }
    tab.removeItem(key);
    return null;
  }
  function tokenFor(code) {
    return preferences.getItem(prefix + code);
  }
  function load(invite) {
    const here = current();
    if (here && (!invite || here.code === invite)) return here;
    const code = invite || preferences.getItem(last);
    const token = code && tokenFor(code);
    return token ? { code, token } : null;
  }
  function remember({ mode, code, token }) {
    tab.setItem(key, JSON.stringify({ code, token }));
    if (mode === "friends") {
      preferences.setItem(prefix + code, token);
      preferences.setItem(last, code);
    }
  }
  function forget({ code, token }) {
    const here = current();
    if (here?.token === token) tab.removeItem(key);
    if (tokenFor(code) !== token) return;
    preferences.removeItem(prefix + code);
    if (preferences.getItem(last) === code) preferences.removeItem(last);
  }
  return { load, remember, forget, tokenFor };
}
