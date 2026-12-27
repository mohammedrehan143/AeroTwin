import { AlertTriangle, CheckCircle2, Database, Layers, Link2, Radio, ShieldCheck } from "lucide-react";
import type { Stage3SensorReportResponse } from "../types/aerotwin";

interface SensorIntegrationViewProps {
  report: Stage3SensorReportResponse | null;
  loading: boolean;
  error: string | null;
  onRetry: () => void;
  onOpen3DSensorRig?: () => void;
}

const VERDICT_LABELS: Record<string, string> = {
  sensor_ingestion_and_validation: "Sensor Ingestion & Schema Validation",
  data_cleaning_and_outlier_flagging: "Data Cleaning & Non-Destructive Outlier Flagging",
  coordinate_and_si_unit_consistency: "Coordinate Transform & SI Unit Consistency",
  train_only_scaling_and_leakage_prevention: "Train-Only Scaling & Leakage Prevention",
  sensor_to_pinn_tensor_interface: "Sensor-to-Thermal-PINN Tensor Interface",
  provenance_and_metadata_tracking: "Provenance & Metadata Tracking",
  hardware_calibration_uncertainty_and_timestamps: "Hardware Calibration Uncertainty & Timestamps",
  eee_hpt_rotating_blade_sensor_data: "Rotating EEE-HPT Blade-Mounted Thermocouple Data",
};

const MODEL_LABELS: Record<string, string> = {
  Thermal_PINN_3D: "ThermalPINN 3D (Stage 2)",
  Baseline_IDW_Interp: "IDW Interpolation Baseline",
  Baseline_5NN_4D: "5-NN 4D Baseline",
};

function parseFileMeta(fileName: string): { br: string; kind: string } {
  const br = fileName.includes("BR=2") ? "BR=2" : fileName.includes("BR=1") ? "BR=1" : "Unknown";
  const kind = fileName.includes("centerline")
    ? "Centerline"
    : fileName.includes("xplanes")
    ? "Cross-Plane (xplanes)"
    : "Other";
  return { br, kind };
}

export function SensorIntegrationView({ report, loading, error, onRetry, onOpen3DSensorRig }: SensorIntegrationViewProps) {
  if (loading && !report) {
    return (
      <div className="card">
        <h2><Radio size={18} /> Stage 3 — Real Sensor Integration</h2>
        <p style={{ color: "#94a3b8", fontSize: 13 }}>Loading validated Stage 3 sensor audit report from backend…</p>
      </div>
    );
  }

  if (error || !report) {
    return (
      <div className="card">
        <h2><Radio size={18} /> Stage 3 — Real Sensor Integration</h2>
        <div className="err-box" style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 12 }}>
          <span>Stage 3 sensor audit report could not be loaded: {error || "Unavailable"}</span>
          <button className="btn-primary" style={{ padding: "6px 12px", fontSize: 12 }} onClick={onRetry}>
            Retry
          </button>
        </div>
        <p style={{ color: "#94a3b8", fontSize: 12.5, marginTop: 10 }}>
          No default or synthetic metrics are displayed when the verified report artifact is unavailable.
        </p>
      </div>
    );
  }

  const ing = report.ingestion_report;
  const split = report.split_verification;
  const scaler = report.train_only_scaler;
  const fileEntries = Object.entries(ing.per_file);

  const totalDropped = fileEntries.reduce(
    (sum, [, st]) => sum + st.dropped_nonfinite + st.dropped_physical_range,
    0
  );

  let br1Center = 0;
  let br1Xplane = 0;
  let br2Center = 0;
  let br2Xplane = 0;
  for (const [name, st] of fileEntries) {
    const meta = parseFileMeta(name);
    if (meta.br === "BR=1" && meta.kind === "Centerline") br1Center += st.rows_kept;
    if (meta.br === "BR=1" && meta.kind.startsWith("Cross")) br1Xplane += st.rows_kept;
    if (meta.br === "BR=2" && meta.kind === "Centerline") br2Center += st.rows_kept;
    if (meta.br === "BR=2" && meta.kind.startsWith("Cross")) br2Xplane += st.rows_kept;
  }
  const br1Total = br1Center + br1Xplane;
  const br2Total = br2Center + br2Xplane;
  const centerlineTotal = br1Center + br2Center;
  const xplaneTotal = br1Xplane + br2Xplane;
  const maxBarRows = Math.max(br1Center, br1Xplane, br2Center, br2Xplane, 1);

  const verdictEntries = Object.entries(report.verdicts);
  const passCount = verdictEntries.filter(([, v]) => v === "PASS").length;
  const blockedCount = verdictEntries.filter(([, v]) => v.startsWith("BLOCKED")).length;
  const checkpointCount = Object.keys(report.preserved_stage2_checkpoints.after).length;

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
      {/* Provenance & Rig Context Banner */}
      <div className="card" style={{ borderColor: "#0284c7" }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", gap: 12, flexWrap: "wrap" }}>
          <div>
            <h2 style={{ marginBottom: 6 }}><Radio size={18} /> {report.stage}</h2>
            <p style={{ color: "#cbd5e1", fontSize: 13, margin: 0, lineHeight: 1.55 }}>
              Source archive: <code>{ing.archive}</code> &bull; Provenance: <span className="badge-pass">{ing.provenance}</span>{" "}
              &bull; Rig geometry: <code>{ing.rig_geometry}</code>
            </p>
          </div>
          <div style={{ fontSize: 11.5, color: "#94a3b8", textAlign: "right", display: "flex", flexDirection: "column", alignItems: "flex-end", gap: 6 }}>
            <div>
              Report timestamp (UTC)<br />
              <code style={{ color: "#e2e8f0" }}>{report.timestamp_utc.slice(0, 19).replace("T", " ")}</code>
            </div>
            {onOpen3DSensorRig && (
              <button className="btn-primary" style={{ padding: "5px 10px", fontSize: 11.5 }} onClick={onOpen3DSensorRig}>
                View Real Points in 3D Rig
              </button>
            )}
          </div>
        </div>
        <div className="warn-box" style={{ marginTop: 12 }}>
          <strong>Important Rig Separation:</strong> These are real experimental measurements from the{" "}
          <strong>NASA flat-plate 3-hole heated inclined film-cooling rig</strong> (dimensionless &theta;, BR=1 and BR=2).
          They are <strong>not</strong> rotating <strong>EEE-HPT</strong> blade-mounted thermocouple measurements and are kept
          strictly separate from the 3D turbine assembly geometry.
        </div>
      </div>

      {/* Dataset Overview KPIs */}
      <div className="grid-4">
        <div className="card">
          <div className="stat-val">{ing.total_rows.toLocaleString()}</div>
          <div className="stat-lbl">Total Real NASA Sensor Rows</div>
        </div>
        <div className="card">
          <div className="stat-val" style={{ color: "#38bdf8" }}>{br1Total.toLocaleString()} / {br2Total.toLocaleString()}</div>
          <div className="stat-lbl">BR=1 / BR=2 Kept Rows</div>
        </div>
        <div className="card">
          <div className="stat-val" style={{ color: totalDropped === 0 ? "#4ade80" : "#fbbf24" }}>{totalDropped}</div>
          <div className="stat-lbl">Dropped Rows (Non-Finite / Range)</div>
        </div>
        <div className="card">
          <div className="stat-val" style={{ color: "#fbbf24" }}>{ing.flagged_theta_outliers.toLocaleString()}</div>
          <div className="stat-lbl">Non-Destructively Flagged Outliers</div>
        </div>
      </div>

      {/* Dataset Breakdown & Visual Distribution */}
      <div className="grid-2">
        <div className="card">
          <h3><Database size={16} /> Operating-Condition &amp; Plane Breakdown</h3>
          <div style={{ display: "flex", gap: 16, flexWrap: "wrap", fontSize: 12.5, color: "#cbd5e1", marginBottom: 14 }}>
            <span>Centerline: <strong>{centerlineTotal.toLocaleString()}</strong></span>
            <span>Cross-Plane: <strong>{xplaneTotal.toLocaleString()}</strong></span>
            <span>Unique Coord UIDs: <strong>{ing.unique_coord_uids.toLocaleString()}</strong></span>
          </div>
          {[
            { label: "BR=1 Centerline", value: br1Center, color: "#0ea5e9" },
            { label: "BR=1 Cross-Plane (xplanes)", value: br1Xplane, color: "#38bdf8" },
            { label: "BR=2 Centerline", value: br2Center, color: "#f59e0b" },
            { label: "BR=2 Cross-Plane (xplanes)", value: br2Xplane, color: "#fb923c" },
          ].map((b) => (
            <div key={b.label} className="bar-row">
              <div className="bar-meta">
                <span>{b.label}</span>
                <strong>{b.value.toLocaleString()} ({((b.value / ing.total_rows) * 100).toFixed(1)}%)</strong>
              </div>
              <div className="bar-track">
                <div className="bar-fill" style={{ width: `${(b.value / maxBarRows) * 100}%`, background: b.color }} />
              </div>
            </div>
          ))}
        </div>

        <div className="card">
          <h3><Layers size={16} /> Data Processing Pipeline</h3>
          <ul style={{ color: "#cbd5e1", fontSize: 12.5, lineHeight: 1.65, paddingLeft: 18, margin: 0 }}>
            <li>
              <strong>Imperial &rarr; SI Conversions:</strong>{" "}
              {Object.entries(ing.units_converted).map(([k, v]) => (
                <span key={k} className="pill-tag" style={{ marginRight: 6 }}>{k}: {v}</span>
              ))}
            </li>
            <li>
              <strong>Pressure &amp; Density Validation:</strong> Static pressure checked in 50–200 kPa; density in 0.5–2.0 kg/m&sup3;; &theta; in &minus;0.25 to 1.25.
            </li>
            <li>
              <strong>Right-Handed Coordinate Transform:</strong> <code>{ing.coordinate_transform}</code>
            </li>
            <li>
              <strong>Per-File Wire-Offset Corrections:</strong> Applied individually using verified <code>z/D_temperature &minus; z/D</code> offsets (see table below; never one global constant).
            </li>
            <li>
              <strong>Non-Destructive MAD Outlier Flagging:</strong> <strong>{ing.flagged_theta_outliers.toLocaleString()}</strong> rows flagged per BR via modified z-score (&gt;5.0); real sensor records are retained, not dropped.
            </li>
            <li>
              <strong>Train-Only Normalization (<code>SensorScaler</code>):</strong> Fitted strictly on <strong>{split.train_rows.toLocaleString()}</strong> training rows (
              &theta; mean <code>{scaler.theta_mean.toFixed(4)}</code>, std <code>{scaler.theta_std.toFixed(4)}</code>, BR [{scaler.br_min}, {scaler.br_max}]).
            </li>
            <li>
              <strong>Leakage-Free X-Plane Split:</strong> Holdout band <code>X_piv &isin; [{split.band_X_piv[0]}, {split.band_X_piv[1]}]</code> &rarr; Train{" "}
              <strong>{split.train_rows.toLocaleString()}</strong> / Test <strong>{split.test_rows.toLocaleString()}</strong> / Duplicate overlap:{" "}
              <strong style={{ color: split.duplicate_coord_overlap === 0 ? "#4ade80" : "#f87171" }}>
                {split.duplicate_coord_overlap}
              </strong>.
            </li>
          </ul>
        </div>
      </div>

      {/* Per-File Ingestion & Wire-Offset Verification Table */}
      <div className="card">
        <h3>Per-File Ingestion &amp; Temperature-Probe Wire-Offset Verification</h3>
        <div className="table-scroll">
          <table>
            <thead>
              <tr>
                <th>Source File</th>
                <th>BR</th>
                <th>Plane Type</th>
                <th>Raw Rows</th>
                <th>Kept</th>
                <th>Dropped</th>
                <th>Unique Coords</th>
                <th>Measured Offset [D]</th>
                <th>Expected Offset [D]</th>
              </tr>
            </thead>
            <tbody>
              {fileEntries.map(([name, st]) => {
                const meta = parseFileMeta(name);
                const dropped = st.dropped_nonfinite + st.dropped_physical_range;
                return (
                  <tr key={name}>
                    <td><code>{name}</code></td>
                    <td>{meta.br}</td>
                    <td>{meta.kind}</td>
                    <td>{st.rows_raw.toLocaleString()}</td>
                    <td>{st.rows_kept.toLocaleString()}</td>
                    <td style={{ color: dropped === 0 ? "#4ade80" : "#fbbf24" }}>{dropped}</td>
                    <td>{st.unique_coord_uid.toLocaleString()}</td>
                    <td>+{st.measured_wire_offset_D.toFixed(5)}</td>
                    <td>+{st.expected_wire_offset_D.toFixed(4)}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>

      {/* SI Thermodynamic Consistency & Scaler Bounds */}
      <div className="grid-2">
        <div className="card">
          <h3><ShieldCheck size={16} /> Verified SI Thermodynamic Consistency</h3>
          <p style={{ color: "#94a3b8", fontSize: 12, marginTop: 0 }}>
            Ideal-gas / density-temperature linearity verified after imperial-to-SI conversion on real centerline measurements.
          </p>
          <div className="table-scroll">
            <table>
              <thead>
                <tr>
                  <th>Dataset</th>
                  <th>N</th>
                  <th>SI Linear R&sup2;</th>
                  <th>Implied T<sub>pl</sub>/T<sub>&infin;</sub></th>
                  <th>Mean P<sub>s</sub> [Pa]</th>
                  <th>Mean &rho; [kg/m&sup3;]</th>
                </tr>
              </thead>
              <tbody>
                {Object.entries(report.si_thermodynamic_consistency).map(([key, m]) => (
                  <tr key={key}>
                    <td><code>{key}</code></td>
                    <td>{m.n.toLocaleString()}</td>
                    <td style={{ color: "#4ade80", fontWeight: 600 }}>{m.si_linear_r2.toFixed(4)}</td>
                    <td>{m.implied_T_pl_over_T_inf.toFixed(4)}</td>
                    <td>{m.Ps_Pa_mean.toFixed(1)}</td>
                    <td>{m.rho_kg_m3_mean.toFixed(4)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        <div className="card">
          <h3><Link2 size={16} /> Sensor-to-Thermal-PINN Tensor Interface</h3>
          <p style={{ color: "#cbd5e1", fontSize: 12.5, lineHeight: 1.55, marginTop: 0 }}>
            Implemented in <code>src/data/nasa_sensor_adapter.py</code> via <code>sensors_to_thermal_pinn_tensors()</code>, converting
            cleaned real NASA measurements into PyTorch tensors consumed by the validated Stage 2 one-way coupled{" "}
            <code>ThermalAdvectionDiffusionPINN3D</code> model.
          </p>
          <div style={{ display: "flex", flexDirection: "column", gap: 6, fontSize: 12.5, color: "#cbd5e1" }}>
            <div className="overview-kv"><span>Tensor <code>xyz</code> (float32)</span><span>[N, 3] &mdash; (X_piv, Y_piv, Z_piv)</span></div>
            <div className="overview-kv"><span>Tensor <code>br</code> (float32)</span><span>[N] &mdash; Blowing Ratio [{scaler.br_min}, {scaler.br_max}]</span></div>
            <div className="overview-kv"><span>Tensor <code>theta</code> (float32)</span><span>[N] &mdash; Dimensionless Temp &theta;</span></div>
            <div className="overview-kv">
              <span>Train-Only <code>X_piv</code> Range</span>
              <span>[{scaler.xyz_min[0].toFixed(3)}, {scaler.xyz_max[0].toFixed(3)}] D</span>
            </div>
            <div className="overview-kv">
              <span>Train-Only <code>Y_piv</code> Range</span>
              <span>[{scaler.xyz_min[1].toFixed(3)}, {scaler.xyz_max[1].toFixed(3)}] D</span>
            </div>
            <div className="overview-kv">
              <span>Train-Only <code>Z_piv</code> Range</span>
              <span>[{scaler.xyz_min[2].toFixed(3)}, {scaler.xyz_max[2].toFixed(3)}] D</span>
            </div>
          </div>
          <div className={report.preserved_stage2_checkpoints.all_unchanged ? "ok-box" : "err-box"} style={{ fontSize: 12 }}>
            {report.preserved_stage2_checkpoints.all_unchanged ? (
              <>All <strong>{checkpointCount}</strong> Stage 2 checkpoints verified bit-identical (SHA-256 unchanged).</>
            ) : (
              <>Warning: Stage 2 checkpoint integrity check flagged a mismatch.</>
            )}
          </div>
        </div>
      </div>

      {/* Linked Stage 2 Independent LOPO Validation */}
      <div className="card">
        <h3>Linked Stage 2 Independent Leave-One-Plane-Out (LOPO) Validation</h3>
        <p style={{ color: "#94a3b8", fontSize: 12, marginTop: 0 }}>
          Independent held-out evaluation of the Stage 2 <code>ThermalAdvectionDiffusionPINN3D</code> model fed by this sensor interface
          against IDW and 5-NN baselines on identical unseen X/D planes (dimensionless &theta;; NASA flat-plate rig).
        </p>
        <div className="table-scroll">
          <table>
            <thead>
              <tr>
                <th>Holdout Plane</th>
                <th>BR</th>
                <th>Model</th>
                <th>N</th>
                <th>MAE (&theta;)</th>
                <th>RMSE (&theta;)</th>
                <th>R&sup2;</th>
                <th>Bias (&theta;)</th>
                <th>P95 |Err| (&theta;)</th>
              </tr>
            </thead>
            <tbody>
              {Object.entries(report.linked_stage2_independent_sensor_validation).flatMap(([plane, brMap]) =>
                Object.entries(brMap).flatMap(([br, models]) =>
                  Object.entries(models).map(([modelKey, m]) => (
                    <tr key={`${plane}-${br}-${modelKey}`}>
                      <td><code>{plane}</code></td>
                      <td>{br}</td>
                      <td style={{ fontWeight: modelKey === "Thermal_PINN_3D" ? 600 : 400 }}>
                        {MODEL_LABELS[modelKey] || modelKey}
                      </td>
                      <td>{m.n.toLocaleString()}</td>
                      <td>{m.mae.toFixed(4)}</td>
                      <td>{m.rmse.toFixed(4)}</td>
                      <td style={{ color: m.r2 < 0 ? "#f87171" : m.r2 > 0.85 ? "#4ade80" : "#cbd5e1", fontWeight: 600 }}>
                        {m.r2.toFixed(4)}
                      </td>
                      <td>{m.bias >= 0 ? `+${m.bias.toFixed(4)}` : m.bias.toFixed(4)}</td>
                      <td>{m.p95_abs_err.toFixed(4)}</td>
                    </tr>
                  ))
                )
              )}
            </tbody>
          </table>
        </div>
      </div>

      {/* Requirement Verdicts & Unavailable Hardware Metadata */}
      <div className="grid-2">
        <div className="card">
          <h3>
            Requirement Status ({passCount} PASS &bull; {blockedCount} BLOCKED)
          </h3>
          <div className="table-scroll">
            <table>
              <thead>
                <tr>
                  <th>Requirement</th>
                  <th>Status</th>
                </tr>
              </thead>
              <tbody>
                {verdictEntries.map(([key, status]) => {
                  const isPass = status === "PASS";
                  const reason = isPass ? null : status.replace(/^BLOCKED\s*/, "");
                  return (
                    <tr key={key}>
                      <td>
                        <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
                          {isPass ? (
                            <CheckCircle2 size={14} color="#4ade80" />
                          ) : (
                            <AlertTriangle size={14} color="#f59e0b" />
                          )}
                          <span>{VERDICT_LABELS[key] || key.replace(/_/g, " ")}</span>
                        </div>
                        {reason && (
                          <div style={{ fontSize: 11.5, color: "#94a3b8", marginLeft: 20, marginTop: 2 }}>
                            {reason}
                          </div>
                        )}
                      </td>
                      <td>
                        <span className={isPass ? "badge-pass" : "badge-blocked"}>
                          {isPass ? "PASS" : "BLOCKED"}
                        </span>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>

        <div className="card">
          <h3><AlertTriangle size={16} color="#f59e0b" /> Unavailable Hardware Metadata (Not Fabricated)</h3>
          <p style={{ color: "#cbd5e1", fontSize: 12.5, lineHeight: 1.55, marginTop: 0 }}>
            The following physical reference constants and instrumentation fields are absent from the public NASA ASCII exports and
            remain explicitly unpopulated rather than guessed or synthesized:
          </p>
          <div style={{ display: "flex", flexWrap: "wrap", gap: 8, marginBottom: 14 }}>
            {ing.unavailable_metadata.map((item) => (
              <span key={item} className="pill-tag" style={{ borderColor: "#b45309", color: "#fde68a" }}>
                {item}
              </span>
            ))}
          </div>
          <div className="warn-box" style={{ marginTop: 0 }}>
            <strong>Scope Boundary:</strong> Without real blade-mounted thermocouples on the rotating EEE-HPT hardware,
            calibration uncertainty sheets, acquisition timestamps, and dimensional reference constants (<code>D</code>,{" "}
            <code>Uinf</code>, <code>Tinf</code>, <code>Tcool</code>), hardware-level turbine validation remains{" "}
            <strong>BLOCKED</strong>.
          </div>
        </div>
      </div>
    </div>
  );
}
