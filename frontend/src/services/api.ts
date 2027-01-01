import type {
  AnalyticsResponse,
  AssemblyResponse,
  BatchPredictResponse,
  BenchmarkSummaryResponse,
  BladeRow,
  CompareResponse,
  GeometryComponentsResponse,
  GeometryResponse,
  HealthResponse,
  HistoryItem,
  InspectResponse,
  ModelsStatusResponse,
  PinnPredictResponse,
  PinnSurfaceResponse,
  PredictionTask,
  RegistryEntry,
  RoadmapStatusResponse,
  SinglePredictResponse,
  Stage3SensorPointsResponse,
  Stage3SensorReportResponse,
  Stage3SensorSlicesResponse,
  Stage4SummaryResponse,
  Stage5FieldSurfaceResponse,
  Stage5SummaryResponse,
  Stage7PerformanceResponse,
  StructuralLoadCase,
} from "../types/aerotwin";

export const API_BASE = (import.meta.env.VITE_API_URL || "").replace(/\/+$/, "");

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const resp = await fetch(`${API_BASE}${path}`, {
    headers: { "Content-Type": "application/json", ...(init?.headers || {}) },
    ...init,
  });
  if (!resp.ok) {
    const errBody = await resp.json().catch(() => ({ detail: resp.statusText }));
    throw new Error(errBody.detail || `Request failed (${resp.status})`);
  }
  return resp.json() as Promise<T>;
}

export const api = {
  health: () => requestJson<HealthResponse>("/api/health"),
  registry: () => requestJson<{ registry_from_file: boolean; entries: RegistryEntry[] }>("/api/registry"),
  geometry: (stride = 2) => requestJson<GeometryResponse>(`/api/geometry?stride=${stride}`),
  geometryComponents: () => requestJson<GeometryComponentsResponse>("/api/geometry/components"),
  assembly: () => requestJson<AssemblyResponse>("/api/assembly"),
  analytics: (thresholdPercentile = 98, clusterRadiusMm = 4.0) =>
    requestJson<AnalyticsResponse>(
      `/api/analytics?threshold_percentile=${thresholdPercentile}&cluster_radius_mm=${clusterRadiusMm}`
    ),
  inspect: (payload: { blade_row: BladeRow; x_m: number; y_m: number; z_m: number }) =>
    requestJson<InspectResponse>("/api/inspect", { method: "POST", body: JSON.stringify(payload) }),
  modelsStatus: () => requestJson<ModelsStatusResponse>("/api/models/status"),
  pinnPredict: (payload: { blade_row: BladeRow; x_m: number; y_m: number; z_m: number; time_s: number }) =>
    requestJson<PinnPredictResponse>("/api/pinn/thermal/predict", { method: "POST", body: JSON.stringify(payload) }),
  pinnSurface: () => requestJson<PinnSurfaceResponse>("/api/pinn/thermal/surface"),
  predictSingle: (payload: { blade_row: BladeRow; task: PredictionTask; x_m: number; y_m: number; z_m: number }) =>
    requestJson<SinglePredictResponse>("/api/predict", { method: "POST", body: JSON.stringify(payload) }),
  predictBatch: (payload: { blade_row: BladeRow; task: PredictionTask; coordinates_m: number[][] }) =>
    requestJson<BatchPredictResponse>("/api/predict/batch", { method: "POST", body: JSON.stringify(payload) }),
  compareModels: (payload: { blade_row: BladeRow; task: PredictionTask; x_m: number; y_m: number; z_m: number; time_s?: number }) =>
    requestJson<CompareResponse>("/api/compare", { method: "POST", body: JSON.stringify(payload) }),
  benchmarkSummary: () => requestJson<BenchmarkSummaryResponse>("/api/benchmark/summary"),
  history: () => requestJson<{ items: HistoryItem[] }>("/api/history"),
  stage3SensorReport: () => requestJson<Stage3SensorReportResponse>("/api/sensors/stage3/report"),
  stage3SensorPoints: (br: "all" | "1" | "2" = "all", sourceKind: "all" | "centerline" | "xplanes" = "all", maxPoints = 4000) =>
    requestJson<Stage3SensorPointsResponse>(
      `/api/sensors/stage3/points?br=${br}&source_kind=${sourceKind}&max_points=${maxPoints}`
    ),
  stage3SensorSlices: (br: "1" | "2") =>
    requestJson<Stage3SensorSlicesResponse>(`/api/sensors/stage3/slices?br=${br}`),
  stage4Summary: () => requestJson<Stage4SummaryResponse>("/api/stage4/summary"),
  stage5Summary: () => requestJson<Stage5SummaryResponse>("/api/stage5/summary"),
  stage5Field: (bladeRow: BladeRow, loadCase: StructuralLoadCase) =>
    requestJson<Stage5FieldSurfaceResponse>(`/api/stage5/field/${bladeRow}/${loadCase}`),
  performanceBenchmark: () => requestJson<Stage7PerformanceResponse>("/api/performance/benchmark"),
  roadmapStatus: () => requestJson<RoadmapStatusResponse>("/api/roadmap/status"),
};
