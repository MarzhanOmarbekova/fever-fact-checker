const DEFAULT_API = "https://marzhani-fever-fact-checker.hf.space";

const $ = (id) => document.getElementById(id);

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

async function selectedTextOnPage() {
  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  if (!tab || !tab.id || !/^https?:/.test(tab.url || "")) return "";
  try {
    const [res] = await chrome.scripting.executeScript({ target: { tabId: tab.id }, func: () => String(getSelection()) });
    return (res && res.result) || "";
  } catch (e) {
    return "";
  }
}

function render(results) {
  $("results").innerHTML = results.map((r) => {
    const cls = r.label === "NOT ENOUGH INFO" ? "NEI" : r.label;
    const evidence = (r.evidence || []).slice(0, 3).map((e) =>
      `<li><a href="https://en.wikipedia.org/wiki/${encodeURIComponent(e.title.replace(/ /g, "_"))}" target="_blank">` +
      `${escapeHtml(e.title)}</a>: ${escapeHtml(e.sentence)}</li>`).join("");
    return `<div class="card ${cls}"><div class="claim">${escapeHtml(r.claim)}</div>` +
      `<div class="verdict">${r.label} (${Math.round(r.confidence * 100)}%)</div>` +
      `<div class="muted">Evidence from Wikipedia:</div><ul>${evidence || "<li>none found</li>"}</ul>` +
      `${r.note ? `<div class="muted">${escapeHtml(r.note)}</div>` : ""}</div>`;
  }).join("");
}

// Gradio REST API of the Space: POST starts a job, GET streams its result (server-sent events).
async function callSpace(base, text) {
  base = base.replace(/\/api\/verify\/?$/, "").replace(/\/+$/, "");   // accept old-style addresses too
  const start = await fetch(`${base}/gradio_api/call/verify`, {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ data: [text] }),
  });
  if (!start.ok) throw new Error(`server answered ${start.status}`);
  const { event_id } = await start.json();
  const stream = await (await fetch(`${base}/gradio_api/call/verify/${event_id}`)).text();
  const done = stream.match(/event: complete\s*\ndata: (.*)/);
  if (!done) {
    const err = stream.match(/event: error\s*\ndata: (.*)/);
    throw new Error(err ? `checker error ${err[1]}` : "unexpected answer from the Space");
  }
  return JSON.parse(done[1])[0];
}

async function check() {
  const text = $("text").value.trim();
  if (!text) { $("status").textContent = "Select or type a claim first."; return; }
  $("status").textContent = "Checking against Wikipedia… (the first request can take up to a minute while the Space wakes up)";
  $("results").innerHTML = "";
  try {
    const data = await callSpace($("api").value.trim() || DEFAULT_API, text);
    render(data.results || []);
    $("status").textContent = "";
  } catch (e) {
    $("status").textContent = `Could not reach the checker: ${e.message}`;
  }
}

document.addEventListener("DOMContentLoaded", async () => {
  chrome.action.setBadgeText({ text: "" });
  const { api } = await chrome.storage.sync.get("api");
  $("api").value = api || DEFAULT_API;
  $("api").addEventListener("change", () => chrome.storage.sync.set({ api: $("api").value.trim() }));
  $("check").addEventListener("click", check);

  const { pendingText } = await chrome.storage.session.get("pendingText");
  if (pendingText) {
    await chrome.storage.session.remove("pendingText");
    $("text").value = pendingText;
    check();
  } else {
    $("text").value = await selectedTextOnPage();
  }
});
