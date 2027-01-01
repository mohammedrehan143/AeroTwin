import { useEffect, useState } from "react";
import { Activity, AlertTriangle, Box, CheckCircle2, Layers, RotateCcw, Zap } from "lucide-react";
import { API_BASE, api } from "../services/api";
import { StructuralMeshScene } from "../visualizations/StructuralMeshScene";
import type {
  BladeRow,
  RoadmapStatusResponse,
  Stage4SummaryResponse,
  Stage5FieldSurfaceResponse,
  Stage5SummaryResponse,
  Stage7PerformanceResponse,
  StructuralLoadCase,
} from "../types/aerotwin";

const ROWS: BladeRow[] = ["Stator_1", "Rotor_1", "Stator_2", "Rotor_2"];
const LOAD_CASES: { key: StructuralLoadCase; label: string }[] = [
  { key: "thermal_only", label: "Thermal Only" },
  { key: "centrifugal_only", label: "Centrifugal Only" },
  { key: "pressure_only", label: "Pressure Only" },
  { key: "combined_thermal_mechanical", label: "Combined" },
];

type SubTab = "stage5" | "stage4" | "stage7" | "roadmap";

function statusColor(status: string): string {
  if (status === "complete" || status.startsWith("complete_")) return "#34d399";
  if (status.includes("blocked") || status.includes("no_hpt")) return "#f59e0b";
  return "#94a3b8";
}

function buildWsUrl(): string {
  if (API_BASE) {
    return API_BASE.replace(/^http/i, "ws") + "/ws/predict";
  }
  const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
  return `${proto}//${window.location.host}/ws/predict`;
}

export function StagesWorkspaceView() {
  const [tab, setTab] = useState<SubTab>("stage5");
  const [stage4, setStage4] = useState<Stage4SummaryResponse | null>(null);
  const [stage5, setStage5] = useState<Stage5SummaryResponse | null>(null);
  const [stage7, setStage7] = useState<Stage7PerformanceResponse | null>(null);
  const [roadmap, setRoadmap] = useState<RoadmapStatusResponse | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);

  // Stage 5 3D viewer state
  const [bladeRow, setBladeRow] = useState<BladeRow>("Rotor_1");
  const [loadCase, setLoadCase] = useState<StructuralLoadCase>("combined_thermal_mechanical");
  const [colorField, setColorField] = useState<"von_mises" | "displacement">("von_mises");
  const [deformScale, setDeformScale] = useState<number>(5);
  const [showWireframe, setShowWireframe] = useState<boolean>(true);
  const [showHubClamp, setShowHubClamp] = useState<boolean>(true);
  const [resetSignal, setResetSignal] = useState<number>(0);
  const [field, setField] = useState<Stage5FieldSurfaceResponse | null>(null);
  const [fieldError, setFieldError] = useState<string | null>(null);

  // Stage 7 live WebSocket streaming tester
  const [wsRunning, setWsRunning] = useState(false);
  const [wsSamples, setWsSamples] = useState<{ row: BladeRow; tempK: number; model: string; rttMs: number }[]>([]);
  const [wsError, setWsError] = useState<string | null>(null);

  useEffect(() => {
    setLoadError(null);
    Promise.all([
      api.stage4Summary().then(setStage4),
      api.stage5Summary().then(setStage5),
      api.performanceBenchmark().then(setStage7),
      api.roadmapStatus().then(setRoadmap),
    ]).catch((e: Error) => setLoadError(e.message));
  }, []);

  useEffect(() => {
    setFieldError(null);
    api
      .stage5Field(bladeRow, loadCase)
      .then(setField)
      .catch((e: Error) => {
        setField(null);
        setFieldError(e.message);
      });
  }, [bladeRow, loadCase]);

  const runLiveWsTest = async () => {
    setWsError(null);
    setWsSamples([]);
    setWsRunning(true);
    try {
      const queries: { row: BladeRow; x: number; y: number; z: number }[] = [
        { row: "Stator_1", x: 6.325, y: -0.025, z: 0.345 },
        { row: "Rotor_1", x: 6.362, y: -0.005, z: 0.344 },
        { row: "Stator_2", x: 6.425, y: -0.020, z: 0.344 },
        { row: "Rotor_2", x: 6.478, y: -0.003, z: 0.346 },
      ];
      const ws = new WebSocket(buildWsUrl());
      await new Promise<void>((resolve, reject) => {
        ws.onopen = () => resolve();
        ws.onerror = () => reject(new Error("WebSocket connection failed (check backend CORS/WS)."));
      });
      const collected: { row: BladeRow; tempK: number; model: string; rttMs: number }[] = [];
      for (let i = 0; i < 8; i++) {
        const q = queries[i % queries.length];
        const t0 = performance.now();
        ws.send(JSON.stringify({ blade_row: q.row, task: "interpolation", x_m: q.x, y_m: q.y, z_m: q.z }));
        const msg = await new Promise<any>((resolve, reject) => {
          ws.onmessage = (ev) => resolve(JSON.parse(ev.data));
          ws.onerror = () => reject(new Error("WebSocket frame error."));
        });
        const rttMs = performance.now() - t0;
        if (!msg.ok) throw new Error(msg.error || "WebSocket prediction error.");
        collected.push({ row: q.row, tempK: msg.temperature_K, model: msg.selected_model, rttMs });
        setWsSamples([...collected]);
      }
      ws.close();
    } catch (e: any) {
      setWsError(e.message || "WebSocket streaming test failed.");
    } finally {
      setWsRunning(false);
    }
  };

  const wsMean = wsSamples.length
    ? wsSamples.reduce((s, x) => s + x.rttMs, 0) / wsSamples.length
    : null;
  const activeBladeSummary = stage5?.blades[bladeRow];

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
      <div className="card" style={{ padding: "12px 16px" }}>
        <div style={{ display: "flex", flexWrap: "wrap", gap: 8, alignItems: "center", justifyContent: "space-between" }}>
          <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
            <button className={`pill ${tab === "stage5" ? "active" : ""}`} onClick={() => setTab("stage5")}>
              <Box size={14} style={{ verticalAlign: -2, marginRight: 5 }} />
              Stage 5–5.3 Structural FEM (3D)
            </button>
            <button className={`pill ${tab === "stage4" ? "active" : ""}`} onClick={() => setTab("stage4")}>
              <Layers size={14} style={{ verticalAlign: -2, marginRight: 5 }} />
              Stage 4 Conformal Meshes &amp; CHT
            </button>
            <button className={`pill ${tab === "stage7" ? "active" : ""}`} onClick={() => setTab("stage7")}>
              <Zap size={14} style={{ verticalAlign: -2, marginRight: 5 }} />
              Stage 7 Streaming &amp; Latency
            </button>
            <button className={`pill ${tab === "roadmap" ? "active" : ""}`} onClick={() => setTab("roadmap")}>
              <Activity size={14} style={{ verticalAlign: -2, marginRight: 5 }} />
              Stages 1–8 Roadmap Status
            </button>
          </div>
          <span style={{ fontSize: 11, color: "#94a3b8" }}>
            Verified read-only artifacts · zero fabricated NASA data
          </span>
        </div>
        {loadError && <div className="err-box" style={{ marginTop: 10 }}>{loadError}</div>}
      </div>

      {tab === "stage5" && (
        <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
          <div className="card">
            <h2 style={{ marginBottom: 8 }}>Stage 5.2 / 5.3 — 3D Conformal Blade Structural FEM Verification</h2>
            <div className="warn-box" style={{ marginTop: 0, marginBottom: 12 }}>
              <AlertTriangle size={14} style={{ verticalAlign: -2, marginRight: 6 }} />
              <strong>Synthetic Verification Scope:</strong> Uses synthetic isotropic test inputs (
              <code>E=200 GPa, ν=0.30, α=12e-6/K, ρ=8000 kg/m³</code>, rotor <code>ω=500 rad/s</code>, stator{" "}
              <code>ω=0</code>, inward pressure <code>100 kPa</code>, bottom-5% hub clamp, illustrative radial{" "}
              <code>870.15 → 1490 K</code>). <strong>NOT</strong> validated <code>MA754</code>/<code>René 150</code>{" "}
              turbine blade stress.
            </div>
            <div style={{ display: "flex", gap: 12, flexWrap: "wrap", alignItems: "flex-end", marginBottom: 12 }}>
              <div className="field" style={{ minWidth: 130 }}>
                <label>Blade Row</label>
                <select value={bladeRow} onChange={(e) => setBladeRow(e.target.value as BladeRow)}>
                  {ROWS.map((r) => <option key={r} value={r}>{r}</option>)}
                </select>
              </div>
              <div className="field" style={{ minWidth: 170 }}>
                <label>Load Case</label>
                <select value={loadCase} onChange={(e) => setLoadCase(e.target.value as StructuralLoadCase)}>
                  {LOAD_CASES.map((c) => <option key={c.key} value={c.key}>{c.label}</option>)}
                </select>
              </div>
              <div className="field" style={{ minWidth: 160 }}>
                <label>Color Field</label>
                <select value={colorField} onChange={(e) => setColorField(e.target.value as "von_mises" | "displacement")}>
                  <option value="von_mises">von Mises Stress [MPa]</option>
                  <option value="displacement">Displacement [mm]</option>
                </select>
              </div>
              <div className="field" style={{ minWidth: 140 }}>
                <label>Deform ×{deformScale}</label>
                <input type="range" min={0} max={20} step={1} value={deformScale} onChange={(e) => setDeformScale(Number(e.target.value))} />
              </div>
              <label style={{ fontSize: 12, color: "#cbd5e1", display: "flex", alignItems: "center", gap: 6 }}>
                <input type="checkbox" checked={showWireframe} onChange={(e) => setShowWireframe(e.target.checked)} /> Wireframe
              </label>
              <label style={{ fontSize: 12, color: "#cbd5e1", display: "flex", alignItems: "center", gap: 6 }}>
                <input type="checkbox" checked={showHubClamp} onChange={(e) => setShowHubClamp(e.target.checked)} /> Hub Clamp
              </label>
              <button className="btn-primary" style={{ padding: "7px 12px", fontSize: 12 }} onClick={() => setResetSignal((s) => s + 1)}>
                <RotateCcw size={13} style={{ verticalAlign: -2, marginRight: 4 }} /> Reset
              </button>
            </div>
            {fieldError ? (
              <div className="err-box">{fieldError}</div>
            ) : (
              <StructuralMeshScene
                field={field}
                colorField={colorField}
                deformScale={deformScale}
                showWireframe={showWireframe}
                showHubClamp={showHubClamp}
                resetSignal={resetSignal}
              />
            )}
            {field && (
              <div className="grid-4" style={{ marginTop: 12 }}>
                <div className="stat-box"><div className="stat-lbl">Max Displacement</div><div className="stat-val" style={{ fontSize: 18 }}>{field.stats.max_displacement_mm.toFixed(4)} mm</div></div>
                <div className="stat-box"><div className="stat-lbl">Avg Displacement</div><div className="stat-val" style={{ fontSize: 18 }}>{field.stats.avg_displacement_mm.toFixed(4)} mm</div></div>
                <div className="stat-box"><div className="stat-lbl">Max Elem von Mises</div><div className="stat-val" style={{ fontSize: 18 }}>{field.stats.max_element_von_mises_mpa.toFixed(2)} MPa</div></div>
                <div className="stat-box"><div className="stat-lbl">Avg Elem von Mises</div><div className="stat-val" style={{ fontSize: 18 }}>{field.stats.avg_element_von_mises_mpa.toFixed(2)} MPa</div></div>
              </div>
            )}
          </div>

          {activeBladeSummary && (
            <div className="card">
              <h2>{bladeRow} — Load-Case Summary &amp; Superposition Verification</h2>
              <table>
                <thead>
                  <tr>
                    <th>Load Case</th><th>Max ‖u‖ [mm]</th><th>Max von Mises [MPa]</th>
                    <th>Avg von Mises [MPa]</th><th>Rel. Eq. Residual</th>
                  </tr>
                </thead>
                <tbody>
                  {LOAD_CASES.map((c) => {
                    const s = activeBladeSummary.load_cases[c.key]?.summary;
                    return s ? (
                      <tr key={c.key}>
                        <td>{c.label}</td>
                        <td>{(s.max_displacement_m * 1e3).toFixed(5)}</td>
                        <td>{(s.max_von_mises_pa * 1e-6).toFixed(3)}</td>
                        <td>{(s.avg_von_mises_pa * 1e-6).toFixed(3)}</td>
                        <td>{Number(s.relative_equilibrium_residual).toExponential(3)}</td>
                      </tr>
                    ) : null;
                  })}
                </tbody>
              </table>
              <p style={{ fontSize: 12.5, color: "#94a3b8", marginTop: 10 }}>
                Linear superposition rel. diff: <strong>u = {activeBladeSummary.linear_superposition_check.displacement_relative_l2_diff.toExponential(3)}</strong>,{" "}
                <strong>σ = {activeBladeSummary.linear_superposition_check.stress_relative_l2_diff.toExponential(3)}</strong> ·
                Hydrostatic closed-surface force balance: <strong>{activeBladeSummary.closed_surface_hydrostatic_check.relative_force_balance.toExponential(2)}</strong> ·
                NASA-CR-167955 alloy: <strong>{activeBladeSummary.nasa_cr167955_alloy_status.documented_alloy}</strong> (isotropic valid: {activeBladeSummary.nasa_cr167955_alloy_status.is_isotropic_valid}).
              </p>
            </div>
          )}
        </div>
      )}

      {tab === "stage4" && stage4 && (
        <div className="card">
          <h2>Stage 4 — Conformal Gmsh Tetrahedral Meshes &amp; CHT Status</h2>
          <p style={{ fontSize: 12.5, color: "#cbd5e1", marginTop: 4 }}>{stage4.scientific_scope}</p>
          <div style={{ display: "flex", gap: 12, flexWrap: "wrap", margin: "10px 0 14px" }}>
            <span className="pill active">Implementation: {stage4.implementation_verdict}</span>
            <span className="pill">Real Turbine CHT: {stage4.scientific_real_turbine_cht_verdict}</span>
            <span className="pill">Overall: {stage4.overall_verdict}</span>
          </div>
          <table>
            <thead>
              <tr>
                <th>Blade Row</th><th>Nodes</th><th>Tets</th><th>Orphan / Inv</th>
                <th>Open / NM Edges</th><th>q_min / q_mean</th><th>Vol Err</th><th>Surf Dev [mm]</th><th>Valid</th>
              </tr>
            </thead>
            <tbody>
              {ROWS.map((r) => {
                const m = stage4.volumetric_tet_meshes[r];
                return m ? (
                  <tr key={r}>
                    <td>{r}</td>
                    <td>{m.node_count}</td>
                    <td>{m.element_count}</td>
                    <td>{m.orphan_nodes} / {m.inverted_tets}</td>
                    <td>{m.open_edges} / {m.nonmanifold_edges}</td>
                    <td>{m.q_min?.toFixed(3)} / {m.q_mean?.toFixed(3)}</td>
                    <td>{m.volume_error_pct?.toFixed(2)}%</td>
                    <td>{m.surface_dev_mean_mm?.toFixed(3)}</td>
                    <td style={{ color: m.is_valid_volumetric_mesh ? "#34d399" : "#f87171", fontWeight: 700 }}>
                      {String(m.is_valid_volumetric_mesh)}
                    </td>
                  </tr>
                ) : null;
              })}
            </tbody>
          </table>
        </div>
      )}

      {tab === "stage7" && (
        <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
          <div className="card">
            <h2>Stage 7 — Live WebSocket Streaming Inference (<code>/ws/predict</code>)</h2>
            <p style={{ fontSize: 12.5, color: "#cbd5e1", margin: "4px 0 10px" }}>
              Streams 8 sequential real predictions across all 4 blade rows over WebSocket and measures actual browser round-trip latency (no page reload).
            </p>
            <button className="btn-primary" disabled={wsRunning} onClick={runLiveWsTest}>
              {wsRunning ? "Streaming..." : "Run Live 8-Frame WebSocket Test"}
            </button>
            {wsError && <div className="err-box" style={{ marginTop: 10 }}>{wsError}</div>}
            {wsSamples.length > 0 && (
              <div style={{ marginTop: 12 }}>
                <div style={{ fontSize: 13, color: "#34d399", marginBottom: 8 }}>
                  Mean WS RTT: <strong>{wsMean?.toFixed(2)} ms</strong> ({wsSamples.length} frames)
                </div>
                <table>
                  <thead><tr><th>#</th><th>Blade Row</th><th>Model</th><th>Pred [K]</th><th>RTT [ms]</th></tr></thead>
                  <tbody>
                    {wsSamples.map((s, i) => (
                      <tr key={i}>
                        <td>{i + 1}</td><td>{s.row}</td><td>{s.model}</td>
                        <td>{s.tempK.toFixed(2)}</td><td>{s.rttMs.toFixed(2)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>

          {stage7?.streaming_and_http_benchmark && (
            <div className="card">
              <h2>Measured Backend Latency &amp; Memory Benchmark</h2>
              <p style={{ fontSize: 12, color: "#94a3b8", marginBottom: 10 }}>
                Device: <strong>{stage7.streaming_and_http_benchmark.device}</strong> · Startup:{" "}
                <strong>{stage7.streaming_and_http_benchmark.startup_init_ms} ms</strong> · Peak Python traced RAM:{" "}
                <strong>{stage7.streaming_and_http_benchmark.peak_python_traced_memory_MB} MB</strong>
              </p>
              <table>
                <thead><tr><th>Benchmark</th><th>Runs</th><th>Mean [ms]</th><th>P50 [ms]</th><th>P95 [ms]</th><th>P99 [ms]</th><th>Throughput [req/s]</th></tr></thead>
                <tbody>
                  {Object.entries(stage7.streaming_and_http_benchmark.benchmarks).map(([k, v]) => (
                    <tr key={k}>
                      <td><code>{k}</code></td>
                      <td>{v.runs}</td><td>{v.mean_ms.toFixed(3)}</td>
                      <td>{v.p50_ms.toFixed(3)}</td><td>{v.p95_ms.toFixed(3)}</td>
                      <td>{v.p99_ms.toFixed(3)}</td><td>{v.throughput_req_per_s?.toFixed(1) ?? "—"}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              <div className="warn-box" style={{ marginTop: 10 }}>
                <strong>CFD Speedup Honesty Note:</strong> {stage7.cfd_speedup_note}
              </div>
            </div>
          )}
        </div>
      )}

      {tab === "roadmap" && roadmap && (
        <div className="card">
          <h2>AeroTwin Roadmap — Live Verified Status (Stages 1–8)</h2>
          <p style={{ fontSize: 12.5, color: "#cbd5e1", margin: "4px 0 12px" }}>{roadmap.scientific_scope}</p>
          <table>
            <thead><tr><th>Stage</th><th>Name</th><th>Verified Status</th><th>Primary Module / Endpoint</th></tr></thead>
            <tbody>
              {roadmap.stages.map((s) => (
                <tr key={s.stage}>
                  <td><strong>Stage {s.stage}</strong></td>
                  <td>{s.name}</td>
                  <td style={{ color: statusColor(s.status), fontWeight: 600 }}>
                    {s.status.startsWith("complete") ? (
                      <CheckCircle2 size={13} style={{ verticalAlign: -2, marginRight: 5 }} />
                    ) : null}
                    {s.status}
                  </td>
                  <td><code>{s.module || s.endpoint || "—"}</code></td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
