import { useEffect, useState } from "react";
import { Activity, BarChart3, Box, Cpu, Flame, History, Radio, RotateCcw, Thermometer } from "lucide-react";
import { api } from "./services/api";
import { SensorIntegrationView } from "./components/SensorIntegrationView";
import { StagesWorkspaceView } from "./components/StagesWorkspaceView";
import {
  FlatPlateSensorScene,
  type SelectedSensorPoint,
} from "./visualizations/FlatPlateSensorScene";
import {
  TurbineAssemblyScene,
  type AssemblyInspectedInfo,
} from "./visualizations/TurbineAssemblyScene";
import { CooledBladeSchematicScene } from "./visualizations/CooledBladeSchematicScene";
import type {
  AnalyticsResponse,
  AssemblyResponse,
  BatchPredictResponse,
  BenchmarkSummaryResponse,
  BladeRow,
  CameraPreset,
  CompareResponse,
  GeometryComponentsResponse,
  HealthResponse,
  HistoryItem,
  ModelsStatusResponse,
  PinnPredictResponse,
  PinnSurfaceResponse,
  PredictionTask,
  RegistryEntry,
  SinglePredictResponse,
  Stage3SensorPointsResponse,
  Stage3SensorReportResponse,
  Stage3SensorSlicesResponse,
  SurfaceFieldMode,
  ViewerWorkspaceMode,
  ViewMode,
} from "./types/aerotwin";

type Page = "3d" | "analytics" | "sensors" | "stages" | "overview" | "predict" | "performance" | "history";

const ROWS: BladeRow[] = ["Stator_1", "Rotor_1", "Stator_2", "Rotor_2"];

const FROZEN_REGISTRY_SUMMARY = [
  { row: "Stator_1", interp: "5-NN", extrap: "10-NN" },
  { row: "Rotor_1", interp: "10-NN", extrap: "Independent_MLP" },
  { row: "Stator_2", interp: "10-NN", extrap: "5-NN" },
  { row: "Rotor_2", interp: "5-NN", extrap: "10-NN" },
];

export default function App() {
  // Default directly to the complete 3D 2-Stage HPT Assembly
  const [page, setPage] = useState<Page>("3d");
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [assembly, setAssembly] = useState<AssemblyResponse | null>(null);
  const [analytics, setAnalytics] = useState<AnalyticsResponse | null>(null);
  const [pinnSurface, setPinnSurface] = useState<PinnSurfaceResponse | null>(null);
  const [modelsStatus, setModelsStatus] = useState<ModelsStatusResponse | null>(null);
  const [fieldMode, setFieldMode] = useState<SurfaceFieldMode>("cfd");
  const [registry, setRegistry] = useState<RegistryEntry[]>([]);
  const [benchmarkSummary, setBenchmarkSummary] = useState<BenchmarkSummaryResponse | null>(null);
  const [compareResult, setCompareResult] = useState<CompareResponse | null>(null);
  const [compareError, setCompareError] = useState<string | null>(null);
  const [history, setHistory] = useState<HistoryItem[]>([]);
  const [sensorReport, setSensorReport] = useState<Stage3SensorReportResponse | null>(null);
  const [sensorReportLoading, setSensorReportLoading] = useState(false);
  const [sensorReportError, setSensorReportError] = useState<string | null>(null);
  const [geometryMeta, setGeometryMeta] = useState<GeometryComponentsResponse | null>(null);
  const [viewerWorkspace, setViewerWorkspace] = useState<ViewerWorkspaceMode>("turbine");
  const [selectedComponent, setSelectedComponent] = useState<BladeRow | null>(null);
  const [sensorPoints, setSensorPoints] = useState<Stage3SensorPointsResponse | null>(null);
  const [sensorSlices, setSensorSlices] = useState<Stage3SensorSlicesResponse | null>(null);
  const [sensorPointsLoading, setSensorPointsLoading] = useState(false);
  const [sensorPointsError, setSensorPointsError] = useState<string | null>(null);
  const [sensorBrFilter, setSensorBrFilter] = useState<"all" | "1" | "2">("1");
  const [sensorKindFilter, setSensorKindFilter] = useState<"all" | "centerline" | "xplanes">("all");
  const [sensorColorBy, setSensorColorBy] = useState<"theta" | "br" | "outlier">("theta");
  const [sensorHighlightOutliers, setSensorHighlightOutliers] = useState(true);
  const [sensorPointSize, setSensorPointSize] = useState(0.14);
  const [sensorShowSlices, setSensorShowSlices] = useState(true);
  const [sensorShowIr, setSensorShowIr] = useState(true);
  const [sensorShowArrows, setSensorShowArrows] = useState(true);
  const [sensorShowLabels, setSensorShowLabels] = useState(true);
  const [sensorCutawayPlate, setSensorCutawayPlate] = useState(true);
  const [sensorHoleAngleDeg, setSensorHoleAngleDeg] = useState(30);
  const [sensorResetSignal, setSensorResetSignal] = useState(0);
  const [selectedSensorPt, setSelectedSensorPt] = useState<SelectedSensorPoint | null>(null);

  // Cooled Blade Cutaway (Schematic Internal Cooling Architecture) controls
  const [cbRow, setCbRow] = useState<BladeRow>("Rotor_1");
  const [cbShellOpacity, setCbShellOpacity] = useState(0.24);
  const [cbShowSerpentine, setCbShowSerpentine] = useState(true);
  const [cbShowShowerhead, setCbShowShowerhead] = useState(true);
  const [cbShowPsHoles, setCbShowPsHoles] = useState(true);
  const [cbShowSsHoles, setCbShowSsHoles] = useState(true);
  const [cbShowPinFins, setCbShowPinFins] = useState(true);
  const [cbShowRibs, setCbShowRibs] = useState(true);
  const [cbShowFlow, setCbShowFlow] = useState(true);
  const [cbShowHeatPickup, setCbShowHeatPickup] = useState(true);
  const [cbShowLabels, setCbShowLabels] = useState(true);
  const [cbResetSignal, setCbResetSignal] = useState(0);
  const [apiError, setApiError] = useState<string | null>(null);
  const [isLoadingAssembly, setIsLoadingAssembly] = useState(true);
  const [loadNotices, setLoadNotices] = useState<string[]>([]);
  const [inspectNotice, setInspectNotice] = useState<string | null>(null);

  // Analytics threshold controls
  const [hsPercentile, setHsPercentile] = useState("98");
  const [hsRadiusMm, setHsRadiusMm] = useState("4.0");
  const [showHotspots, setShowHotspots] = useState(true);

  // 3D Assembly Controls
  const [viewMode, setViewMode] = useState<ViewMode>("assembly");
  const [cameraPreset, setCameraPreset] = useState<CameraPreset>("3d");
  const [resetSignal, setResetSignal] = useState(0);
  const [visibleRows, setVisibleRows] = useState<Record<BladeRow, boolean>>({
    Stator_1: true,
    Rotor_1: true,
    Stator_2: true,
    Rotor_2: true,
  });
  const [showCasing, setShowCasing] = useState(true);
  const [cutawayCasing, setCutawayCasing] = useState(true);
  const [showShaft, setShowShaft] = useState(true);
  const [showAirflow, setShowAirflow] = useState(true);
  const [showTempMap, setShowTempMap] = useState(true);
  const [perRowScale, setPerRowScale] = useState(true);
  const [explodedView, setExplodedView] = useState(false);
  const [inspectionMode, setInspectionMode] = useState(false);
  const [showCallouts, setShowCallouts] = useState(true);
  const [inspected, setInspected] = useState<AssemblyInspectedInfo | null>(null);

  // Prediction state
  const [bladeRow, setBladeRow] = useState<BladeRow>("Stator_1");
  const [task, setTask] = useState<PredictionTask>("interpolation");
  const [xM, setXM] = useState("6.325");
  const [yM, setYM] = useState("-0.025");
  const [zM, setZM] = useState("0.345");
  const [singleResult, setSingleResult] = useState<SinglePredictResponse | null>(null);
  const [batchText, setBatchText] = useState("6.325, -0.025, 0.345\n6.330, -0.020, 0.350");
  const [batchResult, setBatchResult] = useState<BatchPredictResponse | null>(null);
  const [predError, setPredError] = useState<string | null>(null);
  const [pinnTimeS, setPinnTimeS] = useState("0.0");
  const [pinnResult, setPinnResult] = useState<PinnPredictResponse | null>(null);
  const [pinnError, setPinnError] = useState<string | null>(null);

  const addNotice = (msg: string) => {
    setLoadNotices((prev) => (prev.includes(msg) ? prev : [...prev, msg]));
  };

  const refreshAnalytics = (pct = parseFloat(hsPercentile), rad = parseFloat(hsRadiusMm)) => {
    api
      .analytics(pct, rad)
      .then(setAnalytics)
      .catch((e: Error) => addNotice(`Analytics unavailable: ${e.message}`));
  };

  const handleSelectSurfacePoint = (info: AssemblyInspectedInfo) => {
    setInspected(info);
    setSelectedComponent(info.blade_row);
    setInspectNotice(null);
    // Upgrade click coordinates to exact full-resolution 41x128 original CFD node;
    // CFD inspection and experimental PINN v2 comparison fail independently.
    api
      .inspect({ blade_row: info.blade_row, x_m: info.x_m, y_m: info.y_m, z_m: info.z_m })
      .then((exact) => {
        setInspected((prev) =>
          prev
            ? {
                ...prev,
                x_m: exact.x_m,
                y_m: exact.y_m,
                z_m: exact.z_m,
                T_K: exact.temperature_K,
                cfd_node_index: exact.cfd_node_index,
                grid_resolution: exact.grid_resolution,
              }
            : null
        );
        api
          .pinnPredict({
            blade_row: info.blade_row,
            x_m: exact.x_m,
            y_m: exact.y_m,
            z_m: exact.z_m,
            time_s: 0.0,
          })
          .then((pr) => {
            setInspected((prev) =>
              prev
                ? {
                    ...prev,
                    pinn_temp_K: pr.predicted_temperature_K,
                    abs_error_K: Math.abs(pr.predicted_temperature_K - exact.temperature_K),
                    ood_warning: pr.ood_warning,
                  }
                : null
            );
          })
          .catch((e: Error) => setInspectNotice(`Experimental PINN v2 unavailable for this point: ${e.message}`));
      })
      .catch((e: Error) => setInspectNotice(`CFD node lookup failed: ${e.message}`));
  };

  const loadSensorReport = () => {
    setSensorReportLoading(true);
    setSensorReportError(null);
    api
      .stage3SensorReport()
      .then(setSensorReport)
      .catch((e: Error) => {
        setSensorReport(null);
        setSensorReportError(e.message);
        addNotice(`Stage 3 sensor report unavailable: ${e.message}`);
      })
      .finally(() => setSensorReportLoading(false));
  };

  const loadSensorPoints = (br = sensorBrFilter, kind = sensorKindFilter) => {
    setSensorPointsLoading(true);
    setSensorPointsError(null);
    api
      .stage3SensorPoints(br, kind, 4000)
      .then((res) => {
        setSensorPoints(res);
        setSelectedSensorPt(null);
      })
      .catch((e: Error) => {
        setSensorPoints(null);
        setSensorPointsError(e.message);
      })
      .finally(() => setSensorPointsLoading(false));

    if (br === "1" || br === "2") {
      api
        .stage3SensorSlices(br)
        .then(setSensorSlices)
        .catch((e: Error) => {
          setSensorSlices(null);
          addNotice(`Sensor rig planar slices unavailable: ${e.message}`);
        });
    } else {
      // Do not blend BR=1 and BR=2 regimes into one interpolated slice
      setSensorSlices(null);
    }
  };

  const loadAll = () => {
    setApiError(null);
    setLoadNotices([]);
    setIsLoadingAssembly(true);
    api.health().then(setHealth).catch((e: Error) => setApiError(e.message));
    api
      .assembly()
      .then(setAssembly)
      .catch((e: Error) => setApiError(e.message))
      .finally(() => setIsLoadingAssembly(false));
    api.geometryComponents().then(setGeometryMeta).catch((e: Error) => addNotice(`Component geometry metadata unavailable: ${e.message}`));
    api.analytics(98, 4.0).then(setAnalytics).catch((e: Error) => addNotice(`Analytics unavailable: ${e.message}`));
    api.modelsStatus().then(setModelsStatus).catch((e: Error) => addNotice(`Model status unavailable: ${e.message}`));
    api.pinnSurface().then(setPinnSurface).catch((e: Error) => addNotice(`PINN v2 surface overlay unavailable: ${e.message}`));
    api.registry().then((r) => setRegistry(r.entries || [])).catch((e: Error) => addNotice(`Registry unavailable: ${e.message}`));
    api.benchmarkSummary().then(setBenchmarkSummary).catch((e: Error) => addNotice(`Unified benchmark summary unavailable: ${e.message}`));
    api.history().then((h) => setHistory(h.items || [])).catch((e: Error) => addNotice(`History unavailable: ${e.message}`));
    loadSensorReport();
  };

  useEffect(() => {
    if (viewerWorkspace === "sensor_rig") {
      loadSensorPoints(sensorBrFilter, sensorKindFilter);
    }
  }, [viewerWorkspace, sensorBrFilter, sensorKindFilter]);

  useEffect(() => {
    loadAll();
  }, []);

  const refreshHistory = () => {
    api.history().then((h) => setHistory(h.items || [])).catch((e: Error) => addNotice(`History unavailable: ${e.message}`));
  };

  const applyViewMode = (mode: ViewMode) => {
    setViewMode(mode);
    setCameraPreset("3d");
    if (mode === "assembly") {
      setVisibleRows({ Stator_1: true, Rotor_1: true, Stator_2: true, Rotor_2: true });
    } else if (mode === "stage1") {
      setVisibleRows({ Stator_1: true, Rotor_1: true, Stator_2: false, Rotor_2: false });
    } else if (mode === "stage2") {
      setVisibleRows({ Stator_1: false, Rotor_1: false, Stator_2: true, Rotor_2: true });
    } else {
      setVisibleRows({
        Stator_1: mode === "Stator_1",
        Rotor_1: mode === "Rotor_1",
        Stator_2: mode === "Stator_2",
        Rotor_2: mode === "Rotor_2",
      });
    }
  };

  const handleSelectComponent = (row: BladeRow | null) => {
    setSelectedComponent(row);
    if (row === null) {
      applyViewMode("assembly");
    } else {
      setInspectionMode(true);
      setVisibleRows({ Stator_1: true, Rotor_1: true, Stator_2: true, Rotor_2: true });
      setViewMode(row);
      setCameraPreset("3d");
    }
  };

  const handleResetCamera = () => {
    setSelectedComponent(null);
    setViewMode("assembly");
    setCameraPreset("3d");
    setExplodedView(false);
    setVisibleRows({ Stator_1: true, Rotor_1: true, Stator_2: true, Rotor_2: true });
    setResetSignal((n) => n + 1);
  };

  const handleSinglePredict = async () => {
    setPredError(null);
    setBatchResult(null);
    try {
      const res = await api.predictSingle({
        blade_row: bladeRow,
        task,
        x_m: parseFloat(xM),
        y_m: parseFloat(yM),
        z_m: parseFloat(zM),
      });
      setSingleResult(res);
      refreshHistory();
    } catch (e: any) {
      setPredError(e.message);
    }
  };

  const handleBatchPredict = async () => {
    setPredError(null);
    setSingleResult(null);
    const lines = batchText
      .split(/\r?\n/)
      .map((l) => l.trim())
      .filter((l) => l.length > 0);
    if (lines.length === 0) {
      setPredError("Batch input is empty. Enter one 'x_m, y_m, z_m' coordinate triple per line.");
      return;
    }
    const coords: number[][] = [];
    for (let i = 0; i < lines.length; i++) {
      const parts = lines[i].split(",").map((v) => v.trim());
      if (parts.length !== 3) {
        setPredError(`Row ${i + 1} is malformed ('${lines[i]}'). Expected exactly 3 comma-separated numbers: x_m, y_m, z_m.`);
        return;
      }
      const nums = parts.map((p) => Number(p));
      if (nums.some((n) => !Number.isFinite(n))) {
        setPredError(`Row ${i + 1} contains a non-numeric or non-finite value ('${lines[i]}').`);
        return;
      }
      coords.push(nums);
    }
    try {
      const res = await api.predictBatch({ blade_row: bladeRow, task, coordinates_m: coords });
      setBatchResult(res);
      refreshHistory();
    } catch (e: any) {
      setPredError(e.message);
    }
  };

  const handleCompareModels = async () => {
    setCompareError(null);
    setCompareResult(null);
    try {
      const res = await api.compareModels({
        blade_row: bladeRow,
        task,
        x_m: parseFloat(xM),
        y_m: parseFloat(yM),
        z_m: parseFloat(zM),
        time_s: parseFloat(pinnTimeS),
      });
      setCompareResult(res);
      refreshHistory();
    } catch (e: any) {
      setCompareError(e.message);
    }
  };

  const handlePinnPredict = async () => {
    setPinnError(null);
    setPinnResult(null);
    try {
      const res = await api.pinnPredict({
        blade_row: bladeRow,
        x_m: parseFloat(xM),
        y_m: parseFloat(yM),
        z_m: parseFloat(zM),
        time_s: parseFloat(pinnTimeS),
      });
      setPinnResult(res);
    } catch (e: any) {
      setPinnError(e.message);
    }
  };

  const totalBlades = assembly
    ? Object.values(assembly.rows).reduce((sum, r) => sum + r.blade_count, 0)
    : 240;

  return (
    <div className="layout">
      <aside className="sidebar">
        <div className="brand-row">
          <div className="brand-icon">A</div>
          <div>
            <div className="brand-title">AeroTwin</div>
            <div className="brand-sub">AI-Powered Turbine Thermal Twin</div>
          </div>
        </div>
        <nav className="nav-list">
          <button className={`nav-btn ${page === "3d" ? "active" : ""}`} onClick={() => setPage("3d")}>
            <Box size={16} /> 3D Turbine Assembly
          </button>
          <button className={`nav-btn ${page === "analytics" ? "active" : ""}`} onClick={() => { setPage("analytics"); refreshAnalytics(); }}>
            <Flame size={16} /> Thermal Analytics
          </button>
          <button
            className={`nav-btn ${page === "sensors" ? "active" : ""}`}
            onClick={() => {
              setPage("sensors");
              if (!sensorReport && !sensorReportLoading) loadSensorReport();
            }}
          >
            <Radio size={16} /> Sensor Integration
          </button>
          <button className={`nav-btn ${page === "overview" ? "active" : ""}`} onClick={() => setPage("overview")}>
            <Activity size={16} /> Overview
          </button>
          <button className={`nav-btn ${page === "predict" ? "active" : ""}`} onClick={() => setPage("predict")}>
            <Thermometer size={16} /> Temperature Prediction
          </button>
          <button className={`nav-btn ${page === "performance" ? "active" : ""}`} onClick={() => setPage("performance")}>
            <BarChart3 size={16} /> Model Performance
          </button>
          <button className={`nav-btn ${page === "history" ? "active" : ""}`} onClick={() => { setPage("history"); refreshHistory(); }}>
            <History size={16} /> Prediction History
          </button>
          <button className={`nav-btn ${page === "stages" ? "active" : ""}`} onClick={() => setPage("stages")}>
            <Box size={16} /> Physics &amp; Stages
          </button>
        </nav>
      </aside>

      <main className="main">
        <div className="topbar">
          <div className="scope-banner">
            <strong>Disclaimer:</strong> Experimental steady-state CFD surface{" "}
            <code>StaticTemperature[K]</code> surrogate. Not a validated solid-blade thermal twin.
          </div>
          <div className="nasa-meta-pill">NASA EEE 2-Stage HPT &bull; {totalBlades} Blades</div>
        </div>

        {isLoadingAssembly && !assembly && !apiError && (
          <div className="warn-box" style={{ marginTop: 0 }}>
            <strong>Loading 3D turbine assembly...</strong> Free-tier cloud backends (e.g., Render) may take 30–60 seconds on cold start.
          </div>
        )}
        {apiError && (
          <div className="err-box" style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 12 }}>
            <span>Backend API request failed (if hosted on Render, the instance may still be waking up): {apiError}</span>
            <button className="btn-primary" style={{ padding: "4px 10px", fontSize: 12 }} onClick={loadAll}>Retry</button>
          </div>
        )}
        {loadNotices.length > 0 && !apiError && (
          <div className="warn-box" style={{ marginTop: 0 }}>
            <strong>Partial data notice:</strong> {loadNotices.join(" | ")}
          </div>
        )}

        {page === "3d" && (
          <div className="assembly-stage">
            {/* Top-center explicit workspace switcher separating Turbine Geometry vs Flat-Plate Sensor Rig */}
            <div className="viewer-mode-bar">
              <button
                className={`chip-btn ${viewerWorkspace === "turbine" ? "active" : ""}`}
                onClick={() => setViewerWorkspace("turbine")}
              >
                Turbine Geometry (EEE-HPT)
              </button>
              <button
                className={`chip-btn chip-btn-warn ${viewerWorkspace === "sensor_rig" ? "active" : ""}`}
                onClick={() => setViewerWorkspace("sensor_rig")}
              >
                Flat-Plate Sensor Rig (Stage 3)
              </button>
              <button
                className={`chip-btn chip-btn-warn ${viewerWorkspace === "cooled_blade" ? "active" : ""}`}
                onClick={() => setViewerWorkspace("cooled_blade")}
              >
                Cooled Blade Cutaway (Schematic)
              </button>
              <span className="dataset-badge">
                {viewerWorkspace === "turbine"
                  ? "Gas-Phase CFD Surface • 0 Blade Sensors"
                  : viewerWorkspace === "sensor_rig"
                  ? "Real NASA Anemometry • Dimensionless X/D, Y/D, Z/D"
                  : "Real Outer Airfoil + SCHEMATIC Cooling Holes (Not NASA CAD)"}
              </span>
            </div>

            {viewerWorkspace === "turbine" ? (
              <>
                <TurbineAssemblyScene
                  assembly={assembly}
                  analytics={analytics}
                  pinnSurface={pinnSurface}
                  fieldMode={fieldMode}
                  visibleRows={visibleRows}
                  showCasing={showCasing}
                  cutawayCasing={cutawayCasing}
                  showShaft={showShaft}
                  showAirflow={showAirflow}
                  showTempMap={showTempMap}
                  perRowScale={perRowScale}
                  showHotspots={showHotspots}
                  explodedView={explodedView}
                  inspectionMode={inspectionMode}
                  selectedComponent={selectedComponent}
                  showCallouts={showCallouts}
                  viewMode={viewMode}
                  cameraPreset={cameraPreset}
                  resetSignal={resetSignal}
                  onSelectPoint={handleSelectSurfacePoint}
                />

                {/* Left Floating Visualization Controls Panel */}
                <div className="hud-panel hud-left">
                  <div>
                    <div className="hud-heading">Visualization Controls</div>
                    <label className="hud-label">Interactive Component Selection</label>
                    <div className="chip-row" style={{ marginBottom: 8 }}>
                      <button
                        className={`chip-btn ${selectedComponent === null ? "active" : ""}`}
                        onClick={() => handleSelectComponent(null)}
                      >
                        All
                      </button>
                      {ROWS.map((r) => (
                        <button
                          key={r}
                          className={`chip-btn ${selectedComponent === r ? "active" : ""}`}
                          onClick={() => handleSelectComponent(r)}
                        >
                          {r.replace("_", " ")}
                        </button>
                      ))}
                    </div>
                    <label className="hud-label">View Mode</label>
                    <select
                      className="hud-select"
                      value={viewMode}
                      onChange={(e) => applyViewMode(e.target.value as ViewMode)}
                    >
                      <option value="assembly">Complete Turbine Assembly</option>
                      <option value="stage1">Stage 1 (S1 + R1)</option>
                      <option value="stage2">Stage 2 (S2 + R2)</option>
                      <option value="Stator_1">Stator 1 Ring</option>
                      <option value="Rotor_1">Rotor 1 Ring</option>
                      <option value="Stator_2">Stator 2 Ring</option>
                      <option value="Rotor_2">Rotor 2 Ring</option>
                    </select>
                  </div>

              <div>
                <label className="hud-label">Thermal Surface Mode</label>
                <div className="mode-pill-row">
                  <button
                    className={`mode-btn ${fieldMode === "cfd" ? "active" : ""}`}
                    onClick={() => setFieldMode("cfd")}
                  >
                    1. Actual CFD Temp [K]
                  </button>
                  <button
                    className={`mode-btn ${fieldMode === "pinn" ? "active" : ""}`}
                    disabled={!pinnSurface}
                    onClick={() => { setFieldMode("pinn"); setPerRowScale(false); }}
                  >
                    2. PINN v2 Predicted [K] {!pinnSurface ? "(N/A)" : ""}
                  </button>
                  <button
                    className={`mode-btn ${fieldMode === "error" ? "active" : ""}`}
                    disabled={!pinnSurface}
                    onClick={() => setFieldMode("error")}
                  >
                    3. Absolute Error |Pred-CFD|
                  </button>
                </div>
              </div>

              <div>
                <label className="hud-label">Toggle Components</label>
                <div className="hud-check-grid">
                  {ROWS.map((r) => (
                    <label key={r} className="hud-check">
                      <input
                        type="checkbox"
                        checked={visibleRows[r]}
                        onChange={(e) => setVisibleRows({ ...visibleRows, [r]: e.target.checked })}
                      />
                      {r.replace("_", " ")} {assembly ? `(${assembly.rows[r].blade_count})` : ""}
                    </label>
                  ))}
                  <label className="hud-check">
                    <input type="checkbox" checked={showCasing} onChange={(e) => setShowCasing(e.target.checked)} />
                    Casing Housing
                  </label>
                  <label className="hud-check">
                    <input type="checkbox" checked={cutawayCasing} onChange={(e) => setCutawayCasing(e.target.checked)} />
                    Cutaway View
                  </label>
                  <label className="hud-check">
                    <input type="checkbox" checked={showShaft} onChange={(e) => setShowShaft(e.target.checked)} />
                    Shaft &amp; Hub
                  </label>
                  <label className="hud-check">
                    <input type="checkbox" checked={showAirflow} onChange={(e) => setShowAirflow(e.target.checked)} />
                    Airflow Ribbons
                  </label>
                </div>
              </div>

              <div style={{ display: "flex", flexDirection: "column", gap: 5 }}>
                <label className="hud-label">Display Options</label>
                <label className="hud-toggle-row">
                  <span>Temperature Map</span>
                  <input type="checkbox" checked={showTempMap} onChange={(e) => setShowTempMap(e.target.checked)} />
                </label>
                <label className="hud-toggle-row">
                  <span>Per-Row Contrast</span>
                  <input type="checkbox" checked={perRowScale} onChange={(e) => setPerRowScale(e.target.checked)} />
                </label>
                <label className="hud-toggle-row">
                  <span>Hotspot Markers</span>
                  <input type="checkbox" checked={showHotspots} onChange={(e) => setShowHotspots(e.target.checked)} />
                </label>
                <label className="hud-toggle-row">
                  <span>Exploded View</span>
                  <input type="checkbox" checked={explodedView} onChange={(e) => setExplodedView(e.target.checked)} />
                </label>
                <label className="hud-toggle-row">
                  <span>Blade Inspection</span>
                  <input type="checkbox" checked={inspectionMode} onChange={(e) => setInspectionMode(e.target.checked)} />
                </label>
                <label className="hud-toggle-row">
                  <span>Stage Callouts</span>
                  <input type="checkbox" checked={showCallouts} onChange={(e) => setShowCallouts(e.target.checked)} />
                </label>
              </div>

              <button className="hud-btn" onClick={handleResetCamera}>
                <RotateCcw size={13} /> Reset Camera
              </button>
            </div>

            {/* Right Floating Component Geometry & Turbine Overview Panel */}
            <div className="hud-panel hud-right" style={{ width: 256 }}>
              {selectedComponent && geometryMeta?.components[selectedComponent] ? (() => {
                const c = geometryMeta.components[selectedComponent];
                return (
                  <>
                    <div className="hud-heading">Geometry: {c.blade_row.replace("_", " ")}</div>
                    <div className="overview-kv"><span>Stage / Type</span><span>S{c.stage} {c.row_type}</span></div>
                    <div className="overview-kv"><span>Blades / Speed</span><span>{c.blade_count} &bull; {c.rpm.toLocaleString()} RPM</span></div>
                    <div className="overview-kv"><span>Surface Area</span><span>{c.surface_area_mm2.toLocaleString()} mm&sup2;</span></div>
                    <div className="overview-kv"><span>Enclosed Volume</span><span>{c.enclosed_volume_mm3.toLocaleString()} mm&sup3;</span></div>
                    <div className="overview-kv"><span>Watertight Shell</span><span style={{ color: c.is_watertight ? "#4ade80" : "#f87171" }}>{c.is_watertight ? "Yes (0 err)" : "No"}</span></div>
                    <div className="overview-kv"><span>Alloy (CR-167955)</span><span style={{ color: "#38bdf8" }}>{c.alloy.airfoil_alloy || "Unknown"}</span></div>
                    <div className="overview-kv"><span>Gas CFD Temp</span><span>{c.gas_surface_temp_range_K[0].toFixed(0)}–{c.gas_surface_temp_range_K[1].toFixed(0)} K</span></div>
                    {c.volumetric_tet_mesh && (
                      <div className="overview-kv">
                        <span>Tet Mesh (Stage 4)</span>
                        <span>{c.volumetric_tet_mesh.element_count.toLocaleString()} tets ({c.volumetric_tet_mesh.volume_error_pct >= 0 ? "+" : ""}{c.volumetric_tet_mesh.volume_error_pct.toFixed(2)}%)</span>
                      </div>
                    )}
                    <div className="hud-note" style={{ color: "#fde68a" }}>
                      <strong>0 blade-mounted sensors.</strong> Temperature shown is steady adiabatic gas-phase CFD surface data, not solid metal or flat-plate sensor readings.
                    </div>
                  </>
                );
              })() : (
                <>
                  <div className="hud-heading">Turbine Overview</div>
                  <div className="overview-kv"><span>Stages / Rows</span><span>2 stages &bull; 4 rows</span></div>
                  <div className="overview-kv"><span>Total Blades</span><span>{totalBlades}</span></div>
                  <div className="overview-kv"><span>S1 / R1 / S2 / R2</span><span>46 / 76 / 48 / 70</span></div>
                  {geometryMeta && (
                    <>
                      <div className="overview-kv"><span>4-Blade Area</span><span>{geometryMeta.total_source_surface_area_mm2.toLocaleString()} mm&sup2;</span></div>
                      <div className="overview-kv"><span>4-Blade Volume</span><span>{geometryMeta.total_source_volume_mm3.toLocaleString()} mm&sup3;</span></div>
                    </>
                  )}
                  <div className="overview-kv"><span>Flow Axis</span><span>Axial X &rarr;</span></div>
                  <div className="overview-kv"><span>Data Source</span><span>NASA EEE-HPT</span></div>
                  <div className="hud-note">
                    Select <strong>Stator 1–Rotor 2</strong> to inspect verified area, volume, alloy &amp; tet mesh stats.
                    Stage 3 flat-plate sensors live in the separate <strong>Flat-Plate Sensor Rig</strong> view above.
                  </div>
                </>
              )}
            </div>

            {/* Bottom-Left Inspection Info Panel */}
            <div className="hud-panel hud-inspect">
              <div className="hud-heading">Inspection Info</div>
              {inspected ? (
                <>
                  <div className="overview-kv">
                    <span>Blade Row</span>
                    <span>{inspected.blade_row.replace("_", " ")} (#{inspected.instance_id + 1})</span>
                  </div>
                  <div className="overview-kv">
                    <span>Geometry</span>
                    <span style={{ color: inspected.is_source_blade ? "#4ade80" : "#fbbf24" }}>
                      {inspected.is_source_blade ? "CFD Source Blade" : "Replica (source mapped)"}
                    </span>
                  </div>
                  <div className="overview-kv">
                    <span>Pos (x,y,z) m</span>
                    <span>
                      ({inspected.x_m.toFixed(3)}, {inspected.y_m.toFixed(3)}, {inspected.z_m.toFixed(3)})
                    </span>
                  </div>
                  <div className="overview-kv">
                    <span>Actual CFD</span>
                    <span style={{ color: "#facc15" }}>{inspected.T_K.toFixed(2)} K</span>
                  </div>
                  {inspected.pinn_temp_K !== undefined && (
                    <div className="overview-kv">
                      <span>PINN v2 Pred</span>
                      <span style={{ color: "#fb923c" }}>{inspected.pinn_temp_K.toFixed(2)} K</span>
                    </div>
                  )}
                  {inspected.abs_error_K !== undefined && (
                    <div className="overview-kv">
                      <span>|Error|</span>
                      <span style={{ color: "#f87171" }}>{inspected.abs_error_K.toFixed(2)} K</span>
                    </div>
                  )}
                  {inspected.ood_warning && (
                    <div style={{ color: "#fbbf24", fontSize: 10.5, marginTop: 4 }}>
                      ⚠ Point flagged outside training bounds (OOD).
                    </div>
                  )}
                  {inspected.cfd_node_index !== undefined && (
                    <div className="overview-kv">
                      <span>CFD Node ID</span>
                      <span style={{ color: "#38bdf8" }}>#{inspected.cfd_node_index} (41&times;128)</span>
                    </div>
                  )}
                  {inspectNotice && (
                    <div style={{ color: "#fbbf24", fontSize: 10.5, marginTop: 4 }}>{inspectNotice}</div>
                  )}
                </>
              ) : (
                <div className="hud-note" style={{ marginTop: 0 }}>
                  Click any blade surface to inspect its real CFD coordinates (m) and StaticTemperature (K).
                </div>
              )}
            </div>

            {/* Bottom-Center Static Temperature / Absolute Error Colorbar */}
            <div className="hud-panel hud-colorbar">
              {fieldMode === "error" && pinnSurface ? (
                <>
                  <div className="colorbar-title">
                    Absolute Error |PINN v2 &minus; Actual CFD| [K] (Experimental; grey = OOD)
                  </div>
                  <div className="colorbar-error" />
                  <div className="colorbar-ticks">
                    <span>0 K</span>
                    <span>{(pinnSurface.global_max_abs_error_K * 0.33).toFixed(1)} K</span>
                    <span>{(pinnSurface.global_max_abs_error_K * 0.66).toFixed(1)} K</span>
                    <span>{pinnSurface.global_max_abs_error_K.toFixed(1)} K</span>
                  </div>
                </>
              ) : (
                <>
                  <div className="colorbar-title">
                    {fieldMode === "pinn" ? "PINN v2 Predicted Temp [K] (Shared Scale, Experimental)" : `Static Temperature [K] ${perRowScale ? "(Normalized Per Blade Row)" : "(Shared Global Scale)"}`}
                  </div>
                  <div className="colorbar-gradient" />
                  <div className="colorbar-ticks">
                    {perRowScale && fieldMode === "cfd" ? (
                      <>
                        <span>Row Min</span>
                        <span>Mid-Low</span>
                        <span>Mid-High</span>
                        <span>Row Max</span>
                      </>
                    ) : (() => {
                      const lo = pinnSurface && assembly ? Math.min(assembly.global_temp_range_K[0], pinnSurface.global_pred_range_K[0]) : (assembly ? assembly.global_temp_range_K[0] : 1166);
                      const hi = pinnSurface && assembly ? Math.max(assembly.global_temp_range_K[1], pinnSurface.global_pred_range_K[1]) : (assembly ? assembly.global_temp_range_K[1] : 1588);
                      return (
                        <>
                          <span>{lo.toFixed(0)} K</span>
                          <span>{(lo + (hi - lo) * 0.33).toFixed(0)} K</span>
                          <span>{(lo + (hi - lo) * 0.66).toFixed(0)} K</span>
                          <span>{hi.toFixed(0)} K</span>
                        </>
                      );
                    })()}
                  </div>
                </>
              )}
            </div>

            {/* Bottom-Right Camera Preset Switcher */}
            <div className="hud-panel hud-presets">
              {(["3d", "2d", "cross-section", "thermal"] as CameraPreset[]).map((p) => (
                <button
                  key={p}
                  className={`preset-btn ${cameraPreset === p ? "active" : ""}`}
                  onClick={() => setCameraPreset(p)}
                >
                  {p === "3d" ? "3D" : p === "2d" ? "2D" : p === "cross-section" ? "Cross-Section" : "Thermal View"}
                </button>
              ))}
            </div>
              </>
            ) : viewerWorkspace === "sensor_rig" ? (
              <>
                <FlatPlateSensorScene
                  data={sensorPoints}
                  slicesData={sensorSlices}
                  loading={sensorPointsLoading}
                  error={sensorPointsError}
                  colorBy={sensorColorBy}
                  planeFilter={sensorKindFilter}
                  highlightOutliers={sensorHighlightOutliers}
                  pointSize={sensorPointSize}
                  showSlices={sensorShowSlices && sensorBrFilter !== "all"}
                  showIrFootprint={sensorShowIr && sensorBrFilter !== "all"}
                  showFlowArrows={sensorShowArrows}
                  showLabels={sensorShowLabels}
                  cutawayPlate={sensorCutawayPlate}
                  holeInclinationDeg={sensorHoleAngleDeg}
                  selectedPoint={selectedSensorPt}
                  resetSignal={sensorResetSignal}
                  onSelectPoint={setSelectedSensorPt}
                />

                {/* Left Controls for Physical Flat-Plate Film-Cooling Rig (full height safe — never overlaps observation card) */}
                <div className="hud-panel hud-left" style={{ bottom: 14, overflowY: "auto", gap: 8, padding: "11px 12px" }}>
                  <div className="hud-heading">Film-Cooling Rig Controls</div>
                  <div>
                    <label className="hud-label">Blowing Ratio (BR)</label>
                    <div className="chip-row">
                      {(["all", "1", "2"] as const).map((br) => (
                        <button
                          key={br}
                          className={`chip-btn ${sensorBrFilter === br ? "active" : ""}`}
                          onClick={() => setSensorBrFilter(br)}
                        >
                          {br === "all" ? "All" : `BR=${br}`}
                        </button>
                      ))}
                    </div>
                  </div>
                  <div>
                    <label className="hud-label">Measurement Plane</label>
                    <div className="chip-row">
                      {(["all", "centerline", "xplanes"] as const).map((k) => (
                        <button
                          key={k}
                          className={`chip-btn ${sensorKindFilter === k ? "active" : ""}`}
                          onClick={() => setSensorKindFilter(k)}
                        >
                          {k === "all" ? "All" : k === "centerline" ? "Centerline" : "Cross-Planes"}
                        </button>
                      ))}
                    </div>
                  </div>
                  <div>
                    <label className="hud-label">Color Mode</label>
                    <div className="mode-pill-row">
                      <button className={`mode-btn ${sensorColorBy === "theta" ? "active" : ""}`} onClick={() => setSensorColorBy("theta")}>
                        Dimensionless Temp &theta;
                      </button>
                      <button className={`mode-btn ${sensorColorBy === "br" ? "active" : ""}`} onClick={() => setSensorColorBy("br")}>
                        Blowing Ratio (BR=1 vs 2)
                      </button>
                      <button className={`mode-btn ${sensorColorBy === "outlier" ? "active" : ""}`} onClick={() => setSensorColorBy("outlier")}>
                        MAD Outliers Flagged
                      </button>
                    </div>
                  </div>
                  <div style={{ display: "flex", flexDirection: "column", gap: 4 }}>
                    <label className="hud-label">Rig &amp; Field Layers</label>
                    <label className="hud-toggle-row">
                      <span>2D Planar Slices (&theta;, no extrap.)</span>
                      <input type="checkbox" checked={sensorShowSlices} onChange={(e) => setSensorShowSlices(e.target.checked)} />
                    </label>
                    <label className="hud-toggle-row">
                      <span>IR Wall Footprint (eta_IR)</span>
                      <input type="checkbox" checked={sensorShowIr} onChange={(e) => setSensorShowIr(e.target.checked)} />
                    </label>
                    <label className="hud-toggle-row">
                      <span>Flow &amp; Jet Arrows</span>
                      <input type="checkbox" checked={sensorShowArrows} onChange={(e) => setSensorShowArrows(e.target.checked)} />
                    </label>
                    <label className="hud-toggle-row">
                      <span>3D Labels</span>
                      <input type="checkbox" checked={sensorShowLabels} onChange={(e) => setSensorShowLabels(e.target.checked)} />
                    </label>
                    <label className="hud-toggle-row">
                      <span>Cutaway Plate / Plenum</span>
                      <input type="checkbox" checked={sensorCutawayPlate} onChange={(e) => setSensorCutawayPlate(e.target.checked)} />
                    </label>
                    <label className="hud-toggle-row">
                      <span>Highlight Outliers (Pink)</span>
                      <input
                        type="checkbox"
                        checked={sensorHighlightOutliers}
                        onChange={(e) => setSensorHighlightOutliers(e.target.checked)}
                      />
                    </label>
                  </div>
                  <div>
                    <label className="hud-label">Hole Angle (Schematic: {sensorHoleAngleDeg}&deg;)</label>
                    <input
                      type="range"
                      min="20"
                      max="45"
                      step="1"
                      value={sensorHoleAngleDeg}
                      onChange={(e) => setSensorHoleAngleDeg(parseInt(e.target.value, 10))}
                      style={{ width: "100%" }}
                    />
                  </div>
                  <div>
                    <label className="hud-label">Point Size ({sensorPointSize.toFixed(2)})</label>
                    <input
                      type="range"
                      min="0.06"
                      max="0.30"
                      step="0.02"
                      value={sensorPointSize}
                      onChange={(e) => setSensorPointSize(parseFloat(e.target.value))}
                      style={{ width: "100%" }}
                    />
                  </div>
                  <button className="hud-btn" onClick={() => setSensorResetSignal((n) => n + 1)}>
                    <RotateCcw size={13} /> Reset Rig Camera
                  </button>
                </div>

                {/* Right Provenance & Geometry Assumptions Card */}
                <div className="hud-panel hud-right" style={{ width: 266 }}>
                  <div className="hud-heading">NASA 3-Hole Film-Cooling Rig</div>
                  <div className="overview-kv"><span>Provenance</span><span style={{ color: "#4ade80" }}>real_sensor</span></div>
                  <div className="overview-kv"><span>Hole Pitch (IR)</span><span>P/D = 3.0 (&minus;3, 0, +3)</span></div>
                  <div className="overview-kv"><span>Injection Datum</span><span>X/D = 0.0, Y/D = 0.0</span></div>
                  <div className="overview-kv"><span>Coord Transform</span><span>(x, z_temp, +y)_Anem</span></div>
                  <div className="overview-kv"><span>Bore Angle</span><span style={{ color: "#fcd34d" }}>{sensorHoleAngleDeg}&deg; (schematic)</span></div>
                  {sensorPoints && (
                    <>
                      <div className="overview-kv"><span>Measured Dots</span><span>{sensorPoints.returned_count.toLocaleString()} / {sensorPoints.total_available.toLocaleString()}</span></div>
                      <div className="overview-kv"><span>&theta; Range</span><span>[{sensorPoints.bounds.theta[0].toFixed(3)}, {sensorPoints.bounds.theta[1].toFixed(3)}]</span></div>
                    </>
                  )}
                  {sensorBrFilter === "all" && (sensorShowSlices || sensorShowIr) ? (
                    <div className="hud-note" style={{ color: "#fcd34d" }}>
                      Select <strong>BR=1</strong> or <strong>BR=2</strong> to display non-extrapolating 2D planar slices &amp; IR wall footprint (regimes are never blended).
                    </div>
                  ) : (
                    <div className="hud-note">
                      <strong>Dots = real measured observations.</strong> Translucent planes = 2D Delaunay linear interpolation inside measured planes only (no 3D gap extrapolation).
                      Hole angle, plate thickness (1.6 D), &amp; plenum are <em>schematic assumptions</em>.
                    </div>
                  )}
                </div>

                {/* Bottom-Right Selected Sensor Point Inspector (zero overlap with left panel on laptop screens!) */}
                <div className="hud-panel hud-inspect" style={{ left: "auto", right: 14, width: 266 }}>
                  <div className="hud-heading">Sensor Observation</div>
                  {selectedSensorPt ? (
                    <>
                      <div className="overview-kv"><span>Plane / BR</span><span>{selectedSensorPt.source_kind} &bull; BR={selectedSensorPt.BR}</span></div>
                      <div className="overview-kv"><span>(X, Y, Z)/D</span><span>({selectedSensorPt.X_piv.toFixed(3)}, {selectedSensorPt.Y_piv.toFixed(3)}, {selectedSensorPt.Z_piv.toFixed(3)})</span></div>
                      <div className="overview-kv"><span>Wire Offset</span><span style={{ color: "#38bdf8" }}>+{selectedSensorPt.wire_offset_D.toFixed(4)} D</span></div>
                      <div className="overview-kv"><span>Measured &theta;</span><span style={{ color: "#facc15" }}>{selectedSensorPt.theta.toFixed(4)}</span></div>
                      <div className="overview-kv"><span>MAD Outlier?</span><span style={{ color: selectedSensorPt.is_theta_outlier ? "#f472b6" : "#4ade80" }}>{selectedSensorPt.is_theta_outlier ? "Flagged (retained)" : "Normal"}</span></div>
                      <div className="hud-note" style={{ marginTop: 4 }}>{selectedSensorPt.source_file}</div>
                    </>
                  ) : (
                    <div className="hud-note" style={{ marginTop: 0 }}>
                      Click any real measurement dot to inspect transformed (X/D, Y/D, Z/D), per-file wire offset, source file, and measured &theta;.
                    </div>
                  )}
                </div>

                {/* Bottom-Center Dual Legend (Measured theta vs IR eta_IR) */}
                {sensorPoints && (
                  <div className="hud-panel hud-colorbar">
                    {sensorColorBy === "theta" ? (
                      <>
                        <div className="colorbar-title">
                          Dimensionless &theta; &mdash; Solid Dots: Measured | Planes: 2D Linear (No Extrap.)
                        </div>
                        <div className="colorbar-gradient" />
                        <div className="colorbar-ticks">
                          <span>-0.02 (Free)</span>
                          <span>0.30</span>
                          <span>0.62</span>
                          <span>0.92 (Coolant)</span>
                        </div>
                      </>
                    ) : sensorColorBy === "br" ? (
                      <div style={{ display: "flex", justifyContent: "center", gap: 16, fontSize: 11.5 }}>
                        <span style={{ color: "#38bdf8", fontWeight: 700 }}>&bull; BR = 1</span>
                        <span style={{ color: "#fb923c", fontWeight: 700 }}>&bull; BR = 2</span>
                        <span style={{ color: "#f472b6", fontWeight: 600 }}>&bull; MAD Outlier</span>
                      </div>
                    ) : (
                      <div style={{ display: "flex", justifyContent: "center", gap: 16, fontSize: 11.5 }}>
                        <span style={{ color: "#38bdf8", fontWeight: 700 }}>&bull; Normal Observation</span>
                        <span style={{ color: "#f472b6", fontWeight: 700 }}>&bull; Flagged MAD Outlier (&gt;5&sigma;, retained)</span>
                      </div>
                    )}
                  </div>
                )}
              </>
            ) : (
              <>
                <CooledBladeSchematicScene
                  rowName={cbRow}
                  rowData={assembly?.rows[cbRow] ?? null}
                  shellOpacity={cbShellOpacity}
                  showSerpentine={cbShowSerpentine}
                  showShowerhead={cbShowShowerhead}
                  showPsFilmHoles={cbShowPsHoles}
                  showSsFilmHoles={cbShowSsHoles}
                  showPinFins={cbShowPinFins}
                  showRibs={cbShowRibs}
                  showCoolantFlow={cbShowFlow}
                  showHeatPickup={cbShowHeatPickup}
                  showLabels={cbShowLabels}
                  resetSignal={cbResetSignal}
                />

                {/* Left Controls — Cooled Blade Internal Architecture */}
                <div className="hud-panel hud-left">
                  <div className="hud-heading">Cooled Blade Cutaway</div>
                  <div>
                    <span className="hud-label">Blade Row (Real Outer Airfoil)</span>
                    <div style={{ display: "flex", flexWrap: "wrap", gap: 4 }}>
                      {ROWS.map((r) => (
                        <button
                          key={r}
                          className={`chip-btn ${cbRow === r ? "active" : ""}`}
                          onClick={() => setCbRow(r)}
                        >
                          {r.replace("_", " ")}
                        </button>
                      ))}
                    </div>
                  </div>
                  <div>
                    <span className="hud-label">Outer Shell Opacity ({Math.round(cbShellOpacity * 100)}%)</span>
                    <input
                      type="range"
                      min={0}
                      max={0.85}
                      step={0.02}
                      style={{ width: "100%" }}
                      value={cbShellOpacity}
                      onChange={(e) => setCbShellOpacity(parseFloat(e.target.value))}
                    />
                  </div>
                  <div>
                    <span className="hud-label">Internal Cooling Features</span>
                    <div className="hud-check-grid">
                      <label className="hud-check"><input type="checkbox" checked={cbShowSerpentine} onChange={(e) => setCbShowSerpentine(e.target.checked)} /> 3-Pass Serpentine</label>
                      <label className="hud-check"><input type="checkbox" checked={cbShowShowerhead} onChange={(e) => setCbShowShowerhead(e.target.checked)} /> LE Showerhead (3 rows)</label>
                      <label className="hud-check"><input type="checkbox" checked={cbShowPsHoles} onChange={(e) => setCbShowPsHoles(e.target.checked)} /> Pressure-Side Holes</label>
                      <label className="hud-check"><input type="checkbox" checked={cbShowSsHoles} onChange={(e) => setCbShowSsHoles(e.target.checked)} /> Suction-Side Holes</label>
                      <label className="hud-check"><input type="checkbox" checked={cbShowPinFins} onChange={(e) => setCbShowPinFins(e.target.checked)} /> TE Pin Fins &amp; Slots</label>
                      <label className="hud-check"><input type="checkbox" checked={cbShowRibs} onChange={(e) => setCbShowRibs(e.target.checked)} /> Turbulator Trip Ribs</label>
                      <label className="hud-check"><input type="checkbox" checked={cbShowFlow} onChange={(e) => setCbShowFlow(e.target.checked)} /> Animated Coolant Flow</label>
                      <label className="hud-check"><input type="checkbox" checked={cbShowHeatPickup} onChange={(e) => setCbShowHeatPickup(e.target.checked)} /> Heat-Pickup Gradient</label>
                      <label className="hud-check"><input type="checkbox" checked={cbShowLabels} onChange={(e) => setCbShowLabels(e.target.checked)} /> 3D Feature Labels</label>
                    </div>
                  </div>
                  <button className="hud-btn" onClick={() => setCbResetSignal((s) => s + 1)}>
                    <RotateCcw size={13} /> Reset Blade Camera
                  </button>
                </div>

                {/* Right Info Panel — Strict Provenance Distinction */}
                <div className="hud-panel hud-right">
                  <div className="hud-heading">Cooling Architecture</div>
                  <div className="overview-kv"><span>Outer Airfoil</span><span style={{ color: "#34d399" }}>Real {cbRow.replace("_", " ")}</span></div>
                  <div className="overview-kv"><span>Internal Ducts</span><span style={{ color: "#fbbf24" }}>Schematic 3-Pass</span></div>
                  <div className="overview-kv"><span>Film / Showerhead</span><span style={{ color: "#fbbf24" }}>Schematic Pattern</span></div>
                  <div className="overview-kv"><span>TE Cooling</span><span style={{ color: "#fbbf24" }}>Pin Fins + Slots</span></div>
                  <div className="overview-kv"><span>Real NASA CAD</span><span style={{ color: "#f87171" }}>Absent</span></div>
                  <div className="hud-note" style={{ color: "#fde68a", background: "rgba(120, 53, 15, 0.42)", padding: "7px 8px", borderRadius: 6, border: "1px solid rgba(245, 158, 11, 0.45)" }}>
                    <strong>Schematic only — NOT real NASA EEE-HPT internal CAD.</strong> The NASA archive provides outer airfoil surfaces only. Channels, ribs, showerhead, film holes, and pin fins are seated inside the real outer airfoil envelope.
                  </div>
                </div>

                {/* Bottom Colorbar */}
                <div className="hud-panel hud-colorbar">
                  <div className="colorbar-title">
                    Schematic Coolant Heat-Pickup (Blue: Cold Hub Root Inlet &rarr; Cyan: Mid-Pass &rarr; Orange: Heated Exit)
                  </div>
                  <div
                    style={{
                      height: 8,
                      borderRadius: 4,
                      background: "linear-gradient(90deg, #1473fa 0%, #1fd6ef 42%, #5ee363 68%, #f7871c 100%)",
                    }}
                  />
                  <div className="colorbar-ticks">
                    <span>Cold Root Feed</span>
                    <span>Pass 1 &rarr; 2</span>
                    <span>Pass 3</span>
                    <span>Film / TE Exit</span>
                  </div>
                </div>
              </>
            )}
          </div>
        )}

        {page === "analytics" && (
          <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
            <div className="card">
              <h2><Flame size={18} /> Thermal Analytics &amp; Hotspot Region Detection (Original 41&times;128 CFD Nodes)</h2>
              <div className="form-row" style={{ alignItems: "flex-end" }}>
                <div className="field" style={{ maxWidth: 180 }}>
                  <label>Hotspot Percentile (%)</label>
                  <input value={hsPercentile} onChange={(e) => setHsPercentile(e.target.value)} />
                </div>
                <div className="field" style={{ maxWidth: 180 }}>
                  <label>Cluster Radius (mm)</label>
                  <input value={hsRadiusMm} onChange={(e) => setHsRadiusMm(e.target.value)} />
                </div>
                <button className="btn-primary" onClick={() => refreshAnalytics()}>Recalculate Hotspots</button>
              </div>
              {analytics && (
                <div className="grid-4" style={{ marginTop: 12 }}>
                  <div className="card" style={{ background: "#070b14" }}>
                    <div className="stat-val" style={{ color: "#f97316" }}>{analytics.global_hottest_point.T_K.toFixed(2)} K</div>
                    <div className="stat-lbl">
                      Global Hottest ({analytics.global_hottest_point.blade_row}, node #{analytics.global_hottest_point.node_index})
                    </div>
                  </div>
                  <div className="card" style={{ background: "#070b14" }}>
                    <div className="stat-val" style={{ color: "#38bdf8" }}>{analytics.global_coldest_point.T_K.toFixed(2)} K</div>
                    <div className="stat-lbl">
                      Global Coldest ({analytics.global_coldest_point.blade_row}, node #{analytics.global_coldest_point.node_index})
                    </div>
                  </div>
                  <div className="card" style={{ background: "#070b14" }}>
                    <div className="stat-val">{analytics.hotspot_regions_total}</div>
                    <div className="stat-lbl">Clustered Hotspot Regions</div>
                  </div>
                  <div className="card" style={{ background: "#070b14" }}>
                    <div className="stat-val">20,992</div>
                    <div className="stat-lbl">Original CFD Surface Nodes</div>
                  </div>
                </div>
              )}
            </div>

            {analytics && (
              <>
                <div className="card">
                  <h3>Four-Row CFD StaticTemperature[K] Statistics</h3>
                  <table>
                    <thead>
                      <tr>
                        <th>Blade Row</th><th>Nodes</th><th>Min [K]</th><th>Max [K]</th>
                        <th>Mean [K]</th><th>Std [K]</th><th>Median [K]</th><th>P95 [K]</th><th>Hotspot Regions</th>
                      </tr>
                    </thead>
                    <tbody>
                      {ROWS.map((r) => {
                        const s = analytics.rows[r];
                        return (
                          <tr key={r}>
                            <td>{r}</td><td>{s.count}</td>
                            <td>{s.temp_min_K.toFixed(2)}</td><td>{s.temp_max_K.toFixed(2)}</td>
                            <td>{s.temp_mean_K.toFixed(2)}</td><td>{s.temp_std_K.toFixed(2)}</td>
                            <td>{s.temp_median_K.toFixed(2)}</td><td>{s.temp_p95_K.toFixed(2)}</td>
                            <td>{s.hotspot_region_count}</td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>

                <div className="grid-2">
                  {ROWS.map((r) => {
                    const h = analytics.rows[r].histogram;
                    const maxC = Math.max(...h.counts, 1);
                    return (
                      <div key={r} className="card">
                        <h3>{r} Temperature Distribution ({analytics.rows[r].temp_min_K.toFixed(1)}–{analytics.rows[r].temp_max_K.toFixed(1)} K)</h3>
                        <div style={{ display: "flex", alignItems: "flex-end", gap: 2, height: 110, paddingTop: 6 }}>
                          {h.counts.map((c, idx) => (
                            <div
                              key={idx}
                              title={`${h.bin_edges_K[idx]}–${h.bin_edges_K[idx + 1]} K: ${c} nodes`}
                              style={{
                                flex: 1,
                                height: `${Math.max((c / maxC) * 100, c > 0 ? 3 : 0)}%`,
                                background: idx / h.counts.length > 0.7 ? "#ef4444" : idx / h.counts.length > 0.4 ? "#f59e0b" : "#0ea5e9",
                                borderRadius: "2px 2px 0 0",
                              }}
                            />
                          ))}
                        </div>
                        <div style={{ display: "flex", justifyContent: "space-between", fontSize: 11, color: "#94a3b8", marginTop: 4 }}>
                          <span>{h.bin_edges_K[0]} K</span>
                          <span>{h.bin_edges_K[h.bin_edges_K.length - 1]} K</span>
                        </div>
                      </div>
                    );
                  })}
                </div>

                <div className="card">
                  <h3>Detected Hotspot Regions (Clustered by {analytics.parameters.cluster_radius_mm} mm Radius)</h3>
                  <div className="warn-box" style={{ marginTop: 0, marginBottom: 12 }}>
                    {analytics.scientific_scope}
                  </div>
                  <table>
                    <thead>
                      <tr>
                        <th>Region ID</th><th>Blade Row</th><th>Nodes</th><th>Peak T [K]</th>
                        <th>Mean T [K]</th><th>Peak Node</th><th>Peak (x, y, z) m</th>
                      </tr>
                    </thead>
                    <tbody>
                      {ROWS.flatMap((r) => analytics.rows[r].hotspots).map((hs) => (
                        <tr key={hs.region_id}>
                          <td>{hs.region_id}</td><td>{hs.blade_row}</td><td>{hs.node_count}</td>
                          <td style={{ color: "#f97316", fontWeight: 600 }}>{hs.peak_temp_K.toFixed(2)}</td>
                          <td>{hs.mean_temp_K.toFixed(2)}</td><td>#{hs.peak_node_index}</td>
                          <td>({hs.peak_x_m.toFixed(4)}, {hs.peak_y_m.toFixed(4)}, {hs.peak_z_m.toFixed(4)})</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </>
            )}
          </div>
        )}

        {page === "sensors" && (
          <SensorIntegrationView
            report={sensorReport}
            loading={sensorReportLoading}
            error={sensorReportError}
            onRetry={loadSensorReport}
            onOpen3DSensorRig={() => {
              setPage("3d");
              setViewerWorkspace("sensor_rig");
            }}
          />
        )}

        {page === "stages" && <StagesWorkspaceView />}

        {page === "overview" && (
          <>
            <div className="grid-4">
              <div className="card">
                <div className="stat-val">{health ? health.status.toUpperCase() : "OFFLINE"}</div>
                <div className="stat-lbl">FastAPI Backend Status</div>
              </div>
              <div className="card">
                <div className="stat-val">4 Rings</div>
                <div className="stat-lbl">46 / 76 / 48 / 70 Blades</div>
              </div>
              <div className="card">
                <div className="stat-val">{totalBlades}</div>
                <div className="stat-lbl">360&deg; Instanced Blades</div>
              </div>
              <div className="card">
                <div className="stat-val">{health?.registry_loaded_from_file ? "Loaded" : "Fallback"}</div>
                <div className="stat-lbl">Phase 9 Model Registry</div>
              </div>
            </div>
            <div className="grid-2">
              <div className="card">
                <h3><Cpu size={16} /> Phase 9 Frozen Model Selection</h3>
                <table>
                  <thead>
                    <tr><th>Blade Row</th><th>Spatial Interpolation</th><th>Axial Extrapolation</th></tr>
                  </thead>
                  <tbody>
                    {FROZEN_REGISTRY_SUMMARY.map((r) => (
                      <tr key={r.row}><td>{r.row}</td><td>{r.interp}</td><td>{r.extrap}</td></tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <div className="card">
                <h3>Dataset &amp; Geometry Limitations</h3>
                <ul style={{ color: "#cbd5e1", fontSize: 13, lineHeight: 1.6, paddingLeft: 18 }}>
                  <li>Source data: NASA EEE 2-Stage HPT steady-state adiabatic-wall CFD surface outputs (<code>sol_time = 0.0</code>).</li>
                  <li>Each blade ring replicates the 1 simulated NASA source blade around the X-axis using exact <code>NBLADE</code> counts from <code>blade*.agf</code>.</li>
                  <li>No solid-blade interior volume mesh, alloy conductivity, or cooling-hole BCs are present in the archives.</li>
                </ul>
              </div>
            </div>
          </>
        )}

        {page === "predict" && (
          <div className="grid-2">
            <div className="card">
              <h2>Task-Aware Temperature Prediction (Metres &rarr; Kelvin)</h2>
              <div className="form-row">
                <div className="field">
                  <label>Blade Row</label>
                  <select value={bladeRow} onChange={(e) => setBladeRow(e.target.value as BladeRow)}>
                    {ROWS.map((r) => <option key={r} value={r}>{r}</option>)}
                  </select>
                </div>
                <div className="field">
                  <label>Prediction Task</label>
                  <select value={task} onChange={(e) => setTask(e.target.value as PredictionTask)}>
                    <option value="interpolation">Spatial Interpolation</option>
                    <option value="extrapolation">Axial Extrapolation</option>
                  </select>
                </div>
              </div>
              <div className="form-row">
                <div className="field"><label>X (m)</label><input value={xM} onChange={(e) => setXM(e.target.value)} /></div>
                <div className="field"><label>Y (m)</label><input value={yM} onChange={(e) => setYM(e.target.value)} /></div>
                <div className="field"><label>Z (m)</label><input value={zM} onChange={(e) => setZM(e.target.value)} /></div>
              </div>
              <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
                <button className="btn-primary" onClick={handleSinglePredict}>Predict Single Point</button>
                <button className="btn-primary" style={{ background: "#0f766e" }} onClick={handleCompareModels}>
                  Compare CFD vs Phase 9 vs PINN v2
                </button>
              </div>

              <div className="field" style={{ marginTop: 18 }}>
                <label>Batch Coordinates (one <code>x_m, y_m, z_m</code> per line in metres)</label>
                <textarea rows={4} value={batchText} onChange={(e) => setBatchText(e.target.value)} />
              </div>
              <button className="btn-primary" style={{ marginTop: 10 }} onClick={handleBatchPredict}>Run Batch Prediction</button>

              <hr style={{ borderColor: "#1e293b", margin: "20px 0" }} />
              <h3 style={{ marginBottom: 8 }}>Experimental ThermalPINN v2 Query</h3>
              <div className="field" style={{ maxWidth: 200, marginBottom: 10 }}>
                <label>Time t (s) — trained on 0.0 s only</label>
                <input value={pinnTimeS} onChange={(e) => setPinnTimeS(e.target.value)} />
              </div>
              <button className="btn-primary" onClick={handlePinnPredict}>Predict with ThermalPINN v2</button>
              {pinnError && <div className="err-box">{pinnError}</div>}
              {pinnResult && (
                <div className={pinnResult.ood_warning ? "warn-box" : "ok-box"}>
                  <strong>ThermalPINN v2 (Experimental): {pinnResult.predicted_temperature_K.toFixed(2)} K</strong>
                  <div style={{ fontSize: 12, marginTop: 4 }}>Status: {pinnResult.prediction_status}</div>
                  <ul style={{ margin: "6px 0 0 16px", padding: 0, fontSize: 12 }}>
                    {pinnResult.warnings.map((w, i) => <li key={i}>{w}</li>)}
                  </ul>
                </div>
              )}
            </div>

            <div className="card">
              <h2>Prediction Output &amp; OOD Coverage</h2>
              {predError && <div className="err-box">{predError}</div>}
              {singleResult && (
                <div>
                  <div className="stat-val">{singleResult.temperature_K.toFixed(2)} K</div>
                  <div className="stat-lbl">
                    Model: {singleResult.selected_model} ({singleResult.blade_row} / {singleResult.task})
                    {singleResult.model_status ? ` · ${singleResult.model_status}` : ""}
                  </div>
                  <p style={{ fontSize: 13, color: "#cbd5e1" }}>
                    Nearest Training Sample: <strong>{singleResult.nn_dist_mm.toFixed(3)} mm</strong> (Train P95 spacing: {singleResult.train_p95_spacing_mm.toFixed(3)} mm)
                    {singleResult.ood_severity ? (
                      <> · Domain: <strong>{singleResult.ood_severity}</strong></>
                    ) : null}
                  </p>
                  {singleResult.ood_warning ? (
                    <div className="warn-box">
                      <strong>{singleResult.ood_severity === "extreme_ood" ? "EXTREME OOD Warning" : "OOD Warning"}:</strong>{" "}
                      {singleResult.warnings.join(" ")}
                    </div>
                  ) : (
                    <div className="ok-box">Point lies within evaluated training spatial coverage.</div>
                  )}
                </div>
              )}
              {compareError && <div className="err-box" style={{ marginTop: 12 }}>{compareError}</div>}
              {compareResult && (
                <div style={{ marginTop: 14 }}>
                  <h3 style={{ marginBottom: 6 }}>Side-by-Side Comparison (CFD vs Phase 9 Primary vs PINN v2 Experimental)</h3>
                  <table>
                    <thead>
                      <tr><th>Source</th><th>Status</th><th>Temp [K]</th><th>Signed vs CFD [K]</th><th>|Error| [K]</th></tr>
                    </thead>
                    <tbody>
                      <tr>
                        <td>CFD Ref (#{compareResult.cfd_reference.cfd_node_index}, {compareResult.cfd_reference.distance_mm.toFixed(3)} mm)</td>
                        <td>Reference</td>
                        <td>{compareResult.cfd_reference.temperature_K.toFixed(3)}</td>
                        <td>0.000</td>
                        <td>0.000</td>
                      </tr>
                      <tr>
                        <td>Phase 9 ({compareResult.phase9_primary.selected_model})</td>
                        <td>Primary ({compareResult.phase9_primary.ood_severity})</td>
                        <td>{compareResult.phase9_primary.predicted_temperature_K.toFixed(3)}</td>
                        <td>{compareResult.phase9_primary.signed_error_vs_cfd_K.toFixed(3)}</td>
                        <td>{compareResult.phase9_primary.abs_error_vs_cfd_K.toFixed(3)}</td>
                      </tr>
                      {compareResult.pinn_v2_experimental ? (
                        <tr>
                          <td>ThermalPINN v2</td>
                          <td style={{ color: "#f59e0b" }}>Experimental</td>
                          <td>{compareResult.pinn_v2_experimental.predicted_temperature_K.toFixed(3)}</td>
                          <td>{compareResult.pinn_v2_experimental.signed_error_vs_cfd_K.toFixed(3)}</td>
                          <td>{compareResult.pinn_v2_experimental.abs_error_vs_cfd_K.toFixed(3)}</td>
                        </tr>
                      ) : (
                        <tr>
                          <td>ThermalPINN v2</td>
                          <td colSpan={4} style={{ color: "#94a3b8" }}>Unavailable: {compareResult.pinn_v2_unavailable_reason}</td>
                        </tr>
                      )}
                    </tbody>
                  </table>
                </div>
              )}
              {batchResult && (
                <div>
                  <div className="stat-lbl">Batch Model: {batchResult.selected_model} ({batchResult.predictions_K.length} points)</div>
                  {batchResult.ood_warning && (
                    <div className="warn-box"><strong>OOD Warning:</strong> {batchResult.warnings.join(" ")}</div>
                  )}
                  <table style={{ marginTop: 10 }}>
                    <thead><tr><th>#</th><th>Pred [K]</th><th>NN Dist [mm]</th><th>In BBox</th></tr></thead>
                    <tbody>
                      {batchResult.predictions_K.map((t, i) => (
                        <tr key={i}>
                          <td>{i + 1}</td>
                          <td>{t.toFixed(2)}</td>
                          <td>{batchResult.nn_dist_mm[i].toFixed(3)}</td>
                          <td>{batchResult.within_training_bbox[i] ? "Yes" : "No"}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
          </div>
        )}

        {page === "performance" && (
          <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
            <div className="card">
              <h2>Week 4 Unified Scientific Validation Tracks</h2>
              <p style={{ color: "#cbd5e1", fontSize: 13, lineHeight: 1.55, margin: "6px 0 0" }}>
                <strong>Phase 9 per-row models</strong> are the <strong>primary validated</strong> prediction models;{" "}
                <strong>ThermalPINN v2</strong> is retained strictly as an <strong>experimental</strong> model.
                Global R&sup2; (0.979) reflects 99.88% inter-stage variance and must never be used alone — all negative per-row R&sup2; values are shown verbatim below.
              </p>
              <ul style={{ color: "#cbd5e1", fontSize: 12.5, lineHeight: 1.55, paddingLeft: 18, margin: "8px 0 0" }}>
                <li><strong>Track 1 — Spatial Interpolation (Benchmark A, N=2,100):</strong> 0% overlap with ThermalPINN v2 training set; Phase 9 KNN wins all 4 rows (MAE 0.74–2.95 K, R&sup2; +0.50 to +0.82 vs ThermalPINN v2 R&sup2; &minus;3.80 to &minus;29.94).</li>
                <li><strong>Track 2A — Axial Extrapolation (Benchmark B, N=3,780):</strong> Phase 9 models (MAE 2.91–4.93 K) vs Row-Mean baseline. ThermalPINN v2 excluded due to 80.6% training overlap.</li>
                <li><strong>Track 2B — Diagnostic Intersection (N=734):</strong> Shared subset of Benchmark B &cap; ThermalPINN v2 spanwise holdout (not pure axial extrapolation for PINN v2).</li>
              </ul>
              {benchmarkSummary && (
                <div style={{ marginTop: 14, overflowX: "auto" }}>
                  <h3 style={{ marginBottom: 6 }}>Live Verified Unified Benchmark Table (<code>/api/benchmark/summary</code>)</h3>
                  <table>
                    <thead>
                      <tr>
                        <th>Track</th><th>Row</th><th>Model</th><th>N</th>
                        <th>MAE [K]</th><th>RMSE [K]</th><th>R&sup2;</th><th>Bias [K]</th><th>P95 |Err| [K]</th><th>Std Ratio</th>
                      </tr>
                    </thead>
                    <tbody>
                      {benchmarkSummary.metrics_table.map((row, idx) => (
                        <tr key={idx}>
                          <td style={{ fontSize: 11 }}>{row.track.replace("Track1_Interpolation_BmA", "Track 1 (Interp)").replace("Track2A_Extrapolation_BmB_Full", "Track 2A (Extrap)").replace("Track2B_Diagnostic_BmB_Intersect_PINNv2Holdout", "Track 2B (Diag)")}</td>
                          <td>{row.blade_row}</td>
                          <td>{row.model}</td>
                          <td>{row.n}</td>
                          <td>{row.mae_K.toFixed(3)}</td>
                          <td>{row.rmse_K.toFixed(3)}</td>
                          <td style={{ color: row.r2 < 0 ? "#f87171" : "#34d399", fontWeight: 600 }}>{row.r2.toFixed(3)}</td>
                          <td>{row.mean_bias_K.toFixed(3)}</td>
                          <td>{row.p95_abs_err_K.toFixed(3)}</td>
                          <td>{row.std_ratio_pred_over_true.toFixed(2)}&times;</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
            {modelsStatus && (
              <div className="card">
                <h2>ThermalPINN v2 Status &amp; Scientific Validation Limitations (Experimental)</h2>
                <div className="warn-box" style={{ marginTop: 0, marginBottom: 12 }}>
                  <strong>Availability &ne; Scientific Validation:</strong> Checkpoint loaded=
                  <strong>{modelsStatus.pinn_v2.available ? "YES" : "NO"}</strong> ({modelsStatus.pinn_v2.parameter_count.toLocaleString()} params,{" "}
                  {modelsStatus.pinn_v2.device}), Validation Status=<strong>{modelsStatus.pinn_v2.validation_status}</strong>.
                  <ul style={{ margin: "6px 0 0 16px", padding: 0, fontSize: 12 }}>
                    {modelsStatus.pinn_v2.limitations.map((l, i) => <li key={i}>{l}</li>)}
                  </ul>
                </div>
                {modelsStatus.pinn_v2.validation_summary.per_blade_row && (
                  <table>
                    <thead>
                      <tr><th>ThermalPINN v2 Held-Out Row</th><th>N</th><th>MAE [K]</th><th>RMSE [K]</th><th>R&sup2;</th><th>Max |Err| [K]</th></tr>
                    </thead>
                    <tbody>
                      {ROWS.map((r) => {
                        const m = modelsStatus.pinn_v2.validation_summary.per_blade_row?.[r];
                        return m ? (
                          <tr key={r}>
                            <td>{r}</td><td>{m.n}</td><td>{m.mae_K.toFixed(3)}</td>
                            <td>{m.rmse_K.toFixed(3)}</td>
                            <td style={{ color: "#f87171", fontWeight: 600 }}>{m.r2.toFixed(3)}</td>
                            <td>{m.max_abs_err_K.toFixed(3)}</td>
                          </tr>
                        ) : null;
                      })}
                    </tbody>
                  </table>
                )}
              </div>
            )}
            <div className="card">
              <h2>Phase 9 Model Performance Registry — Primary Validated Models (Per-Row Interpolation &amp; Extrapolation)</h2>
              {registry.length === 0 ? (
                <div className="warn-box">
                  <code>aerotwin_model_registry_phase9.json</code> has not been copied to <code>checkpoints/phase9/</code> yet.
                </div>
              ) : (
                <table>
                  <thead>
                    <tr>
                      <th>Task</th><th>Blade Row</th><th>Selected Model</th>
                      <th>MAE [K]</th><th>RMSE [K]</th><th>R&sup2;</th><th>Bias [K]</th><th>P95 |Err| [K]</th><th>Pearson r</th>
                    </tr>
                  </thead>
                  <tbody>
                    {registry.map((e, idx) => (
                      <tr key={idx}>
                        <td>{e.task}</td><td>{e.blade_row}</td><td>{e.selected_model}</td>
                        <td>{e.validation_metrics.MAE_K.toFixed(3)}</td>
                        <td>{e.validation_metrics.RMSE_K.toFixed(3)}</td>
                        <td>{e.validation_metrics.R2.toFixed(3)}</td>
                        <td>{e.validation_metrics.Mean_Bias_K.toFixed(3)}</td>
                        <td>{e.validation_metrics.P95_Abs_Err_K.toFixed(3)}</td>
                        <td>{e.validation_metrics.Pearson_r.toFixed(3)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              )}
            </div>
          </div>
        )}

        {page === "history" && (
          <div className="card">
            <h2>Prediction History (Session)</h2>
            {history.length === 0 ? (
              <p style={{ color: "#94a3b8", fontSize: 13 }}>No predictions recorded in this backend session yet.</p>
            ) : (
              <table>
                <thead>
                  <tr><th>Timestamp (UTC)</th><th>Blade Row</th><th>Task</th><th>Model</th><th>Count</th><th>Mean Pred [K]</th><th>Max NN [mm]</th><th>OOD</th></tr>
                </thead>
                <tbody>
                  {history.map((h, i) => (
                    <tr key={i}>
                      <td>{h.timestamp.slice(0, 19)}</td><td>{h.blade_row}</td><td>{h.task}</td>
                      <td>{h.selected_model}</td><td>{h.count}</td><td>{h.mean_pred_K.toFixed(2)}</td>
                      <td>{h.max_nn_dist_mm.toFixed(2)}</td><td>{h.ood_warning ? "Yes" : "No"}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
          </div>
        )}
      </main>
    </div>
  );
}
