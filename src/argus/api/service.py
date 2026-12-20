"""Argus REST monitoring service, FastAPI adapter, and minimal HTML dashboard (PSD §27).

Designed to run in two interchangeable modes:
1. **Zero-extra-dependency WSGI / stdlib HTTP mode (`MonitoringApp`)**: testable and
   runnable immediately inside the locked `.venv-recovery` Python 3.12 environment
   without modifying pinned `requirements-lock.txt` packages.
2. **Native FastAPI mode (`create_fastapi_app(storage)`)**: automatically mounts the
   exact same routes and OpenAPI schemas onto `fastapi.FastAPI` whenever `fastapi`
   is installed in the backend runtime overlay.
"""

from __future__ import annotations

import html
import json
from typing import Any, Mapping
from urllib.parse import parse_qs

from argus.api.storage import MonitoringStorage, PERMITTED_RECOMMENDATION


def render_dashboard_html(summary: Mapping[str, Any]) -> str:
    """Render a clean, lightweight, non-diagnostic operator dashboard (PSD §27.3)."""
    devices = summary.get("devices", [])
    models = summary.get("model_versions", [])
    scores = summary.get("recent_scores", [])
    events = summary.get("recent_events", [])
    health_list = {h["device_id"]: h for h in summary.get("latest_health", [])}

    device_rows = "".join(
        f"<tr>"
        f"<td><strong>{html.escape(str(d['display_name']))}</strong><br><small>{html.escape(str(d['device_id']))}</small></td>"
        f"<td>{html.escape(str(d['machine_type']))} (Sec {html.escape(str(d['section']))})</td>"
        f"<td>{html.escape(str(d['location_label']))}</td>"
        f"<td>{html.escape(str(d['hardware']))} / {html.escape(str(d['microphone']))}</td>"
        f"<td>{float(d['last_seen_utc']):.1f}</td>"
        f"<td>{html.escape(str(health_list.get(d['device_id'], {}).get('connectivity_status', 'unknown')))} "
        f"(CPU {float(health_list.get(d['device_id'], {}).get('cpu_percent', 0.0)):.1f}%, "
        f"RAM {float(health_list.get(d['device_id'], {}).get('ram_mb', 0.0)):.1f} MB, "
        f"Drops {int(health_list.get(d['device_id'], {}).get('dropped_windows', 0))})</td>"
        f"</tr>"
        for d in devices
    ) or "<tr><td colspan='6'>No edge devices registered yet.</td></tr>"

    model_rows = "".join(
        f"<tr>"
        f"<td><code>{html.escape(str(m['model_version_id']))}</code></td>"
        f"<td>{html.escape(str(m['scorer_type']))}</td>"
        f"<td>{html.escape(str(m['quantization_type']))}</td>"
        f"<td>{float(m['threshold']):.4f}</td>"
        f"<td><code>{html.escape(str(m['model_sha256'])[:16])}...</code></td>"
        f"<td>{html.escape(str(m['preprocessing_version']))}</td>"
        f"</tr>"
        for m in models
    ) or "<tr><td colspan='6'>No frozen model versions registered yet.</td></tr>"

    event_rows = "".join(
        f"<tr class='alert-row'>"
        f"<td><code>{html.escape(str(e['event_uuid'])[:12])}</code></td>"
        f"<td>{html.escape(str(e['device_id']))}</td>"
        f"<td>{float(e['start_timestamp_utc']):.1f} &rarr; {float(e['end_timestamp_utc']):.1f}</td>"
        f"<td><strong>{float(e['peak_score']):.4f}</strong> (&tau;={float(e['threshold']):.4f})</td>"
        f"<td>{html.escape(str(e['status']))}</td>"
        f"<td>{html.escape(str(e['recommendation']))}</td>"
        f"</tr>"
        for e in events
    ) or "<tr><td colspan='6'>No unusual acoustic episodes recorded.</td></tr>"

    # Build inline SVG anomaly score timeline for most recent 40 scores
    ordered_scores = list(reversed(scores[:40]))
    svg_chart = "<p><em>No score timeline data yet.</em></p>"
    if ordered_scores:
        width, height, pad = 760, 180, 28
        vals = [float(s["score"]) for s in ordered_scores]
        tau = float(ordered_scores[-1]["threshold"])
        ymax = max(max(vals), tau * 1.25, 1.0e-6)
        ymin = min(min(vals), 0.0)
        span = max(ymax - ymin, 1.0e-6)

        def _xy(idx: int, val: float) -> tuple[float, float]:
            x = pad + (idx / max(len(ordered_scores) - 1, 1)) * (width - 2 * pad)
            y = height - pad - ((val - ymin) / span) * (height - 2 * pad)
            return x, y

        pts = " ".join(f"{_xy(i, v)[0]:.1f},{_xy(i, v)[1]:.1f}" for i, v in enumerate(vals))
        _, ty = _xy(0, tau)
        svg_chart = (
            f"<svg viewBox='0 0 {width} {height}' width='100%' height='{height}' "
            f"role='img' aria-label='Anomaly score timeline'>"
            f"<rect x='0' y='0' width='{width}' height='{height}' fill='#f8fafc' stroke='#cbd5e1'/>"
            f"<line x1='{pad}' y1='{ty:.1f}' x2='{width - pad}' y2='{ty:.1f}' "
            f"stroke='#dc2626' stroke-dasharray='5,4' stroke-width='1.5'/>"
            f"<text x='{pad + 4}' y='{max(ty - 5, 12):.1f}' fill='#dc2626' font-size='11'>"
            f"Frozen Threshold ({tau:.4f})</text>"
            f"<polyline fill='none' stroke='#0f172a' stroke-width='2' points='{pts}'/>"
            f"</svg>"
        )

    latest = scores[0] if scores else None
    if latest is None:
        status_cls = "status-idle"
        status_label = "WAITING FOR AUDIO"
        live_score_str = "—"
        live_tau_str = "—"
        live_latency_str = "—"
        live_signal_str = "—"
        live_signal_note = "No mic telemetry"
        live_device_str = "No active stream"
    else:
        is_unusual = bool(float(latest["score"]) >= float(latest["threshold"])) and not bool(
            latest.get("silence_detected", 0)
        )
        status_cls = "status-alert" if is_unusual else "status-normal"
        status_label = "UNUSUAL SOUND — INSPECT" if is_unusual else "NORMAL OPERATION"
        live_score_str = f"{float(latest['score']):.4f}"
        live_tau_str = f"{float(latest['threshold']):.4f}"
        total_ms = float(latest["preprocessing_ms"]) + float(latest["inference_ms"])
        live_latency_str = f"{total_ms:.1f} ms"
        rms_val = float(latest.get("rms_amplitude", 0.0))
        peak_val = float(latest.get("peak_amplitude", 0.0))
        live_signal_str = f"RMS {rms_val:.4f}"
        if bool(latest.get("clipping_detected", 0)):
            live_signal_note = f"Peak {peak_val:.3f} — CLIPPING"
        elif bool(latest.get("silence_detected", 0)):
            live_signal_note = f"Peak {peak_val:.3f} — SILENT"
        else:
            live_signal_note = f"Peak {peak_val:.3f} — OK"
        live_device_str = html.escape(str(latest["device_id"]))

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Argus Edge Acoustic Anomaly Monitor</title>
  <style>
    body {{ font-family: system-ui, -apple-system, sans-serif; margin: 24px; color: #0f172a; background: #f8fafc; }}
    .topbar {{ display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px; margin-bottom: 16px; }}
    .live-pill {{ font-size: 12px; font-weight: 600; padding: 4px 10px; border-radius: 999px; background: #e2e8f0; color: #334155; }}
    .live-pill.connected {{ background: #dcfce7; color: #166534; }}
    .hero {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 12px; margin-bottom: 18px; }}
    .card {{ background: #ffffff; border: 1px solid #e2e8f0; border-radius: 8px; padding: 14px 16px; }}
    .card-label {{ font-size: 12px; text-transform: uppercase; letter-spacing: 0.04em; color: #64748b; margin-bottom: 6px; }}
    .card-value {{ font-size: 24px; font-weight: 700; }}
    .status-normal {{ border-left: 6px solid #16a34a; background: #f0fdf4; color: #14532d; }}
    .status-alert {{ border-left: 6px solid #dc2626; background: #fef2f2; color: #7f1d1d; }}
    .status-idle {{ border-left: 6px solid #64748b; background: #f1f5f9; color: #334155; }}
    .banner {{ background: #eff6ff; border-left: 4px solid #2563eb; padding: 12px 16px; margin-bottom: 18px; border-radius: 4px; }}
    .panel {{ background: #ffffff; border: 1px solid #e2e8f0; border-radius: 8px; padding: 16px; margin-bottom: 20px; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 14px; background: #ffffff; }}
    th, td {{ border: 1px solid #e2e8f0; padding: 8px 10px; text-align: left; }}
    th {{ background: #f1f5f9; }}
    .alert-row {{ background: #fef2f2; }}
    .actions {{ margin-bottom: 16px; display: flex; gap: 8px; flex-wrap: wrap; }}
    a.btn {{ display: inline-block; padding: 6px 12px; background: #0f172a; color: #fff; text-decoration: none; border-radius: 4px; font-size: 13px; }}
  </style>
</head>
<body>
  <div class="topbar">
    <h1 style="margin:0;">Argus — Live Edge Machine Acoustic Monitor</h1>
    <span id="live-pill" class="live-pill">LIVE POLLING (2s)</span>
  </div>
  <div class="hero">
    <div id="status-card" class="card {status_cls}">
      <div class="card-label">Live Machine State</div>
      <div id="status-label" class="card-value">{status_label}</div>
      <div id="status-device" style="font-size:12px;margin-top:4px;">{live_device_str}</div>
    </div>
    <div class="card">
      <div class="card-label">Current Anomaly Score</div>
      <div id="live-score" class="card-value">{live_score_str}</div>
    </div>
    <div class="card">
      <div class="card-label">Calibrated Threshold (&tau;)</div>
      <div id="live-tau" class="card-value">{live_tau_str}</div>
    </div>
    <div class="card">
      <div class="card-label">Edge Processing Time</div>
      <div id="live-latency" class="card-value">{live_latency_str}</div>
    </div>
    <div class="card">
      <div class="card-label">Audio Signal Level</div>
      <div id="live-signal" class="card-value">{live_signal_str}</div>
      <div id="live-signal-note" style="font-size:12px;margin-top:4px;color:#475569;">{live_signal_note}</div>
    </div>
  </div>
  <div class="banner">
    <strong>Permitted Advisory Boundary:</strong> {html.escape(PERMITTED_RECOMMENDATION)}
    <br><small>Non-diagnostic acoustic anomaly indicator — does not identify specific mechanical faults or remaining useful life.</small>
  </div>
  <div class="actions">
    <a class="btn" href="/api/v1/export/scores.csv">Download Scores CSV</a>
    <a class="btn" href="/api/v1/summary">Live Summary JSON</a>
    <a class="btn" href="/api/v1/healthz">API Health JSON</a>
  </div>
  <div class="panel">
    <h2 style="margin-top:0;">Live Anomaly Score Timeline (Recent Windows)</h2>
    <div id="score-chart">{svg_chart}</div>
  </div>
  <div class="panel">
    <h2 style="margin-top:0;">Registered Edge Devices &amp; System Health</h2>
    <table>
      <thead><tr><th>Device</th><th>Machine / Profile</th><th>Location</th><th>Hardware / Mic</th><th>Last Seen (UTC s)</th><th>Connectivity &amp; Resources</th></tr></thead>
      <tbody id="devices-tbody">{device_rows}</tbody>
    </table>
  </div>
  <div class="panel">
    <h2 style="margin-top:0;">Inspection Recommendation Events</h2>
    <table>
      <thead><tr><th>Event ID</th><th>Device</th><th>Episode Window (UTC s)</th><th>Peak Score</th><th>Status</th><th>Advisory</th></tr></thead>
      <tbody id="events-tbody">{event_rows}</tbody>
    </table>
  </div>
  <div class="panel">
    <h2 style="margin-top:0;">Frozen Model &amp; Calibration Profiles</h2>
    <table>
      <thead><tr><th>Model Version</th><th>Scorer</th><th>Precision</th><th>Threshold (&tau;)</th><th>Model SHA-256</th><th>Frontend</th></tr></thead>
      <tbody id="models-tbody">{model_rows}</tbody>
    </table>
  </div>
  <script>
    (function() {{
      function esc(v) {{
        return String(v == null ? "" : v)
          .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
          .replace(/"/g, "&quot;").replace(/'/g, "&#39;");
      }}
      function renderSvg(scores) {{
        if (!scores || !scores.length) return "<p><em>No score timeline data yet.</em></p>";
        const ordered = scores.slice(0, 60).reverse();
        const w = 760, h = 190, pad = 28;
        const vals = ordered.map(s => Number(s.score));
        const tau = Number(ordered[ordered.length - 1].threshold);
        const ymax = Math.max(Math.max(...vals), tau * 1.25, 1e-6);
        const ymin = Math.min(Math.min(...vals), 0.0);
        const span = Math.max(ymax - ymin, 1e-6);
        const xy = (i, v) => [
          pad + (i / Math.max(ordered.length - 1, 1)) * (w - 2 * pad),
          h - pad - ((v - ymin) / span) * (h - 2 * pad)
        ];
        const pts = vals.map((v, i) => xy(i, v).map(n => n.toFixed(1)).join(",")).join(" ");
        const dots = vals.map((v, i) => {{
          const [cx, cy] = xy(i, v);
          const color = v >= tau ? "#dc2626" : "#0f172a";
          return `<circle cx="${{cx.toFixed(1)}}" cy="${{cy.toFixed(1)}}" r="3" fill="${{color}}"/>`;
        }}).join("");
        const ty = xy(0, tau)[1];
        return `<svg viewBox="0 0 ${{w}} ${{h}}" width="100%" height="${{h}}" role="img" aria-label="Anomaly score timeline">`
          + `<rect x="0" y="0" width="${{w}}" height="${{h}}" fill="#f8fafc" stroke="#cbd5e1"/>`
          + `<line x1="${{pad}}" y1="${{ty.toFixed(1)}}" x2="${{w - pad}}" y2="${{ty.toFixed(1)}}" stroke="#dc2626" stroke-dasharray="5,4" stroke-width="1.5"/>`
          + `<text x="${{pad + 4}}" y="${{Math.max(ty - 5, 12).toFixed(1)}}" fill="#dc2626" font-size="11">Threshold (${{tau.toFixed(4)}})</text>`
          + `<polyline fill="none" stroke="#0f172a" stroke-width="2" points="${{pts}}"/>`
          + dots + `</svg>`;
      }}
      async function refresh() {{
        const pill = document.getElementById("live-pill");
        try {{
          const resp = await fetch("/api/v1/summary", {{ cache: "no-store" }});
          if (!resp.ok) throw new Error("HTTP " + resp.status);
          const data = await resp.json();
          pill.textContent = "LIVE · " + new Date().toLocaleTimeString();
          pill.className = "live-pill connected";
          const scores = data.recent_scores || [];
          const card = document.getElementById("status-card");
          const label = document.getElementById("status-label");
          const devEl = document.getElementById("status-device");
          if (scores.length) {{
            const s = scores[0];
            const unusual = Number(s.score) >= Number(s.threshold) && !s.silence_detected;
            card.className = "card " + (unusual ? "status-alert" : "status-normal");
            label.textContent = unusual ? "UNUSUAL SOUND — INSPECT" : "NORMAL OPERATION";
            devEl.textContent = s.device_id;
            document.getElementById("live-score").textContent = Number(s.score).toFixed(4);
            document.getElementById("live-tau").textContent = Number(s.threshold).toFixed(4);
            document.getElementById("live-latency").textContent =
              (Number(s.preprocessing_ms) + Number(s.inference_ms)).toFixed(1) + " ms";
            const rmsVal = Number(s.rms_amplitude || 0);
            const pkVal = Number(s.peak_amplitude || 0);
            document.getElementById("live-signal").textContent = "RMS " + rmsVal.toFixed(4);
            document.getElementById("live-signal-note").textContent = s.clipping_detected
              ? "Peak " + pkVal.toFixed(3) + " — CLIPPING"
              : (s.silence_detected ? "Peak " + pkVal.toFixed(3) + " — SILENT" : "Peak " + pkVal.toFixed(3) + " — OK");
          }}
          document.getElementById("score-chart").innerHTML = renderSvg(scores);
          const healthMap = Object.fromEntries((data.latest_health || []).map(h => [h.device_id, h]));
          const devices = data.devices || [];
          document.getElementById("devices-tbody").innerHTML = devices.length ? devices.map(d => {{
            const h = healthMap[d.device_id] || {{}};
            return `<tr><td><strong>${{esc(d.display_name)}}</strong><br><small>${{esc(d.device_id)}}</small></td>`
              + `<td>${{esc(d.machine_type)}} (${{esc(d.section)}})</td>`
              + `<td>${{esc(d.location_label)}}</td>`
              + `<td>${{esc(d.hardware)}} / ${{esc(d.microphone)}}</td>`
              + `<td>${{Number(d.last_seen_utc).toFixed(1)}}</td>`
              + `<td>${{esc(h.connectivity_status || "unknown")}} (CPU ${{Number(h.cpu_percent || 0).toFixed(1)}}%, RAM ${{Number(h.ram_mb || 0).toFixed(1)}} MB, Drops ${{Number(h.dropped_windows || 0)}})</td></tr>`;
          }}).join("") : "<tr><td colspan='6'>No edge devices registered yet.</td></tr>";
          const events = data.recent_events || [];
          document.getElementById("events-tbody").innerHTML = events.length ? events.map(e =>
            `<tr class="alert-row"><td><code>${{esc(String(e.event_uuid).slice(0, 12))}}</code></td>`
            + `<td>${{esc(e.device_id)}}</td>`
            + `<td>${{Number(e.start_timestamp_utc).toFixed(1)}} &rarr; ${{Number(e.end_timestamp_utc).toFixed(1)}}</td>`
            + `<td><strong>${{Number(e.peak_score).toFixed(4)}}</strong> (&tau;=${{Number(e.threshold).toFixed(4)}})</td>`
            + `<td>${{esc(e.status)}}</td><td>${{esc(e.recommendation)}}</td></tr>`
          ).join("") : "<tr><td colspan='6'>No unusual acoustic episodes recorded.</td></tr>";
          const models = data.model_versions || [];
          document.getElementById("models-tbody").innerHTML = models.length ? models.map(m =>
            `<tr><td><code>${{esc(m.model_version_id)}}</code></td><td>${{esc(m.scorer_type)}}</td>`
            + `<td>${{esc(m.quantization_type)}}</td><td>${{Number(m.threshold).toFixed(4)}}</td>`
            + `<td><code>${{esc(String(m.model_sha256).slice(0, 16))}}...</code></td>`
            + `<td>${{esc(m.preprocessing_version)}}</td></tr>`
          ).join("") : "<tr><td colspan='6'>No frozen model versions registered yet.</td></tr>";
        }} catch (_err) {{
          pill.textContent = "RECONNECTING...";
          pill.className = "live-pill";
        }}
      }}
      setInterval(refresh, 2000);
    }})();
  </script>
</body>
</html>
"""


class MonitoringApp:
    """Transport-agnostic router implementing all PSD §27.1 contracts + dashboard."""

    def __init__(self, storage: MonitoringStorage) -> None:
        self.storage = storage

    def handle(
        self,
        method: str,
        path: str,
        *,
        query_string: str = "",
        json_body: Mapping[str, Any] | None = None,
    ) -> tuple[int, str, str | bytes]:
        """Dispatch an HTTP request and return `(status_code, content_type, body)`."""
        verb = method.upper()
        clean_path = path.rstrip("/") or "/"
        params = parse_qs(query_string)

        try:
            if verb == "GET" and clean_path == "/api/v1/healthz":
                return (
                    200,
                    "application/json",
                    json.dumps({"status": "ok", "service": "argus-monitoring-v1"}),
                )

            if verb == "GET" and clean_path == "/":
                html_doc = render_dashboard_html(self.storage.dashboard_summary())
                return (200, "text/html; charset=utf-8", html_doc)

            if verb == "GET" and clean_path == "/api/v1/summary":
                return (
                    200,
                    "application/json",
                    json.dumps(self.storage.dashboard_summary(), sort_keys=True),
                )

            if verb == "GET" and clean_path == "/api/v1/export/scores.csv":
                dev_list = params.get("device_id")
                device_id = dev_list[0] if dev_list else None
                csv_text = self.storage.export_scores_csv(device_id=device_id)
                return (200, "text/csv; charset=utf-8", csv_text)

            if verb == "POST":
                payload = dict(json_body or {})
                if clean_path == "/api/v1/devices":
                    res = self.storage.register_device(payload)
                    return (201, "application/json", json.dumps(res, sort_keys=True))
                if clean_path == "/api/v1/models":
                    res = self.storage.register_model_version(payload)
                    return (201, "application/json", json.dumps(res, sort_keys=True))
                if clean_path == "/api/v1/scores":
                    res = self.storage.ingest_score(payload)
                    code = 200 if res["deduplicated"] else 201
                    return (code, "application/json", json.dumps(res, sort_keys=True))
                if clean_path == "/api/v1/events":
                    res = self.storage.ingest_event(payload)
                    return (201, "application/json", json.dumps(res, sort_keys=True))
                if clean_path == "/api/v1/health":
                    res = self.storage.ingest_health(payload)
                    code = 200 if res["deduplicated"] else 201
                    return (code, "application/json", json.dumps(res, sort_keys=True))

            return (
                404,
                "application/json",
                json.dumps({"error": f"Route not found: {verb} {clean_path}"}),
            )
        except ValueError as exc:
            return (
                422,
                "application/json",
                json.dumps({"error": str(exc)}),
            )


def create_fastapi_app(storage: MonitoringStorage) -> Any:
    """Mount `MonitoringApp` onto a native `fastapi.FastAPI` instance when installed."""
    from fastapi import FastAPI, Request, Response

    core = MonitoringApp(storage)
    app = FastAPI(
        title="Argus Edge Acoustic Anomaly Monitoring API",
        version="0.1.0",
        description=PERMITTED_RECOMMENDATION,
    )

    @app.get("/")
    async def dashboard() -> Response:
        code, ctype, body = core.handle("GET", "/")
        return Response(content=body, status_code=code, media_type=ctype)

    @app.get("/api/v1/healthz")
    async def healthz() -> Response:
        code, ctype, body = core.handle("GET", "/api/v1/healthz")
        return Response(content=body, status_code=code, media_type=ctype)

    @app.get("/api/v1/summary")
    async def summary() -> Response:
        code, ctype, body = core.handle("GET", "/api/v1/summary")
        return Response(content=body, status_code=code, media_type=ctype)

    @app.get("/api/v1/export/scores.csv")
    async def export_csv(request: Request) -> Response:
        code, ctype, body = core.handle(
            "GET", "/api/v1/export/scores.csv", query_string=request.url.query
        )
        return Response(content=body, status_code=code, media_type=ctype)

    @app.post("/api/v1/{resource}")
    async def ingest(resource: str, request: Request) -> Response:
        payload = await request.json()
        code, ctype, body = core.handle(
            "POST", f"/api/v1/{resource}", json_body=payload
        )
        return Response(content=body, status_code=code, media_type=ctype)

    return app
