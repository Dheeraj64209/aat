/**
 * Dashboard client — connects to the backend WebSocket for the live
 * annotated feed and polls the REST API for violation stats + log.
 */

const POLL_INTERVAL_MS = 3000;

// ── DOM refs ──────────────────────────────────────
const videoFeed = document.getElementById("video-feed");
const statusEl  = document.getElementById("status");
const tableBody = document.querySelector("#violations-table tbody");
const statTotal  = document.getElementById("stat-total");
const statHelmet = document.getElementById("stat-helmet");
const statSignal = document.getElementById("stat-signal");
const statSpeed  = document.getElementById("stat-speed");
let lastFrameUrl = null;

// ── WebSocket (live annotated frames) ─────────────
function connectWS() {
    const proto = location.protocol === "https:" ? "wss" : "ws";
    const ws = new WebSocket(`${proto}://${location.host}/ws/dashboard`);

    ws.binaryType = "arraybuffer";

    ws.onopen = () => {
        statusEl.textContent = "Connected";
        statusEl.className = "status online";
    };

    ws.onmessage = (event) => {
        const blob = new Blob([event.data], { type: "image/jpeg" });
        if (lastFrameUrl) {
            URL.revokeObjectURL(lastFrameUrl);
        }
        lastFrameUrl = URL.createObjectURL(blob);
        videoFeed.src = lastFrameUrl;
    };

    ws.onclose = () => {
        statusEl.textContent = "Disconnected";
        statusEl.className = "status offline";
        setTimeout(connectWS, 2000);
    };

    ws.onerror = () => ws.close();
}

// ── REST polling (stats + log) ────────────────────
async function fetchStats() {
    try {
        const res = await fetch("/api/stats");
        const data = await res.json();
        statTotal.textContent  = data.total  ?? 0;
        statHelmet.textContent = data.helmet ?? 0;
        statSignal.textContent = data.signal ?? data.line_crossing ?? 0;
        statSpeed.textContent  = data.speed  ?? 0;
    } catch { /* server not ready yet */ }
}

async function fetchViolations() {
    try {
        const res = await fetch("/api/violations?limit=20");
        const rows = await res.json();

        tableBody.innerHTML = "";
        for (const v of rows) {
            const tr = document.createElement("tr");
            tr.innerHTML = `
                <td>${v.id}</td>
                <td>${v.type}</td>
                <td>${v.track_id}</td>
                <td>${v.plate_text ?? "—"}</td>
                <td>${(v.confidence * 100).toFixed(0)}%</td>
                <td>${v.speed_kmh ? v.speed_kmh + " km/h" : "—"}</td>
                <td>${new Date(v.created_at).toLocaleTimeString()}</td>
            `;
            tableBody.appendChild(tr);
        }
    } catch { /* server not ready yet */ }
}

// ── Boot ──────────────────────────────────────────
connectWS();
fetchStats();
fetchViolations();
setInterval(() => { fetchStats(); fetchViolations(); }, POLL_INTERVAL_MS);
