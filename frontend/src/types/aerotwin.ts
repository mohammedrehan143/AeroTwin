export type BladeRow = "Stator_1" | "Rotor_1" | "Stator_2" | "Rotor_2";
export type PredictionTask = "interpolation" | "extrapolation";

export interface HealthResponse {
  status: string;
  version?: string;
  dataset_loaded?: boolean;
  assembly_cache_available?: boolean;
  assembly_source?: string | null;
  pinn_v2_available?: boolean;
  registry_loaded_from_file: boolean;
  registry_path: string;
  models_available: Record<string, Record<string, boolean>>;
  scientific_scope: string;
}

export interface GeometryRowData {
  count: number;
  x_m: number[];
  y_m: number[];
  z_m: number[];
  T_K: number[];
}

export interface GeometryResponse {
  source: string;
  units: { coordinates: string; temperature: string };
  rows: Record<BladeRow, GeometryRowData>;
}

export type OodSeverity = "in_domain" | "expected_extrapolation" | "extreme_ood";

export interface SinglePredictResponse {
  blade_row: BladeRow;
  task: PredictionTask;
  selected_model: string;
  model_status?: "primary_validated" | "experimental";
  units?: { coordinates: string; temperature: string };
  temperature_K: number;
  nn_dist_mm: number;
  train_p95_spacing_mm: number;
  within_training_bbox: boolean;
  ood_warning: boolean;
  ood_severity?: OodSeverity;
  warnings: string[];
  validation_metrics?: RegistryEntry["validation_metrics"] | null;
  scientific_scope: string;
}

export interface BatchPredictResponse {
  blade_row: BladeRow;
  task: PredictionTask;
  selected_model: string;
  model_status?: "primary_validated" | "experimental";
  units?: { coordinates: string; temperature: string };
  predictions_K: number[];
  nn_dist_mm: number[];
  train_p95_spacing_mm: number;
  within_training_bbox: boolean[];
  ood_warning: boolean;
  ood_severity?: OodSeverity;
  warnings: string[];
  scientific_scope: string;
}

export interface RegistryEntry {
  blade_row: BladeRow;
  task: PredictionTask;
  selected_model: string;
  checkpoint_location: string;
  evaluation_benchmark: string;
  known_limitations: string;
  validation_metrics: {
    MAE_K: number;
    RMSE_K: number;
    R2: number;
    Mean_Bias_K: number;
    P95_Abs_Err_K: number;
    Pearson_r: number;
  };
}

export interface HistoryItem {
  timestamp: string;
  blade_row: BladeRow;
  task: PredictionTask;
  selected_model: string;
  count: number;
  mean_pred_K: number;
  max_nn_dist_mm: number;
  ood_warning: boolean;
}

export interface AssemblyRowData {
  row_id: number;
  stage: number;
  row_type: "Stator" | "Rotor";
  blade_count: number;
  rpm: number;
  source_node_count: number;
  x_range_mm: [number, number];
  r_range_mm: [number, number];
  temp_range_K: [number, number];
  positions_mm: number[];
  indices: number[];
  temps_K: number[];
}

export interface AssemblyResponse {
  source: string;
  assembly_source?: string;
  units: { coordinates: string; temperature: string };
  x_origin_mm: number;
  x_extent_mm: [number, number];
  global_temp_range_K: [number, number];
  hub_profile_mm: [number, number][];
  shroud_profile_mm: [number, number][];
  replication_note: string;
  rows: Record<BladeRow, AssemblyRowData>;
}

export type ViewMode =
  | "assembly"
  | "stage1"
  | "stage2"
  | "Stator_1"
  | "Rotor_1"
  | "Stator_2"
  | "Rotor_2";

export type CameraPreset = "3d" | "2d" | "cross-section" | "thermal";

export interface ThermalPoint {
  blade_row: BladeRow;
  node_index: number;
  x_m: number;
  y_m: number;
  z_m: number;
  T_K: number;
}

export interface HotspotRegion {
  region_id: string;
  blade_row: BladeRow;
  node_count: number;
  peak_node_index: number;
  peak_temp_K: number;
  mean_temp_K: number;
  peak_x_m: number;
  peak_y_m: number;
  peak_z_m: number;
  centroid_x_m: number;
  centroid_y_m: number;
  centroid_z_m: number;
}

export interface RowAnalytics {
  count: number;
  temp_min_K: number;
  temp_max_K: number;
  temp_mean_K: number;
  temp_std_K: number;
  temp_median_K: number;
  temp_p95_K: number;
  threshold_used_K: number;
  hottest_point: ThermalPoint;
  coldest_point: ThermalPoint;
  hotspot_region_count: number;
  hotspots: HotspotRegion[];
  histogram: {
    counts: number[];
    bin_edges_K: number[];
  };
}

export interface AnalyticsResponse {
  source: string;
  units: { coordinates: string; temperature: string; cluster_radius: string };
  parameters: {
    threshold_percentile: number;
    threshold_K_override: number | null;
    cluster_radius_mm: number;
  };
  global_hottest_point: ThermalPoint;
  global_coldest_point: ThermalPoint;
  hotspot_regions_total: number;
  rows: Record<BladeRow, RowAnalytics>;
  scientific_scope: string;
}

export interface InspectResponse {
  blade_row: BladeRow;
  cfd_node_index: number;
  x_m: number;
  y_m: number;
  z_m: number;
  temperature_K: number;
  distance_mm: number;
  grid_resolution: string;
}

export type SurfaceFieldMode = "cfd" | "pinn" | "error";

export interface PinnPredictResponse {
  model_name: string;
  model_version: string;
  blade_row: BladeRow | null;
  coordinates_m: { x_m: number; y_m: number; z_m: number };
  time_s: number;
  predicted_temperature_K: number;
  units: { coordinates: string; time: string; temperature: string };
  prediction_status: string;
  ood_warning: boolean;
  warnings: string[];
  validation_info: {
    overall_test_mae_K: number | null;
    overall_test_rmse_K: number | null;
    overall_test_r2_note: string;
    row_mean_baseline_mae_K: number;
    per_blade_row_metrics: Record<string, number> | null;
  };
  scientific_scope: string;
}

export interface PinnSurfaceRow {
  pinn_temps_K: number[];
  abs_error_K: number[];
  signed_error_K: number[];
  ood_flags: boolean[];
  ood_count: number;
  mae_K: number;
  rmse_K: number;
  max_abs_error_K: number;
  pred_range_K: [number, number];
}

export interface PinnSurfaceResponse {
  model_name: string;
  model_version: string;
  note: string;
  global_pred_range_K: [number, number];
  global_max_abs_error_K: number;
  rows: Record<BladeRow, PinnSurfaceRow>;
}

export interface ModelsStatusResponse {
  pinn_v2: {
    available: boolean;
    load_error: string | null;
    checkpoint_path: string;
    model_class: string;
    model_version: string;
    architecture: Record<string, number> | null;
    activation: string;
    parameter_count: number;
    device: string;
    units: { inputs: string[]; output: string };
    training_bounds: {
      x_min: number[] | null;
      x_max: number[] | null;
      T_min_K: number | null;
      T_max_K: number | null;
      steady_state_only: boolean;
    };
    validation_status: string;
    validation_summary: {
      test_mae_K: number | null;
      test_rmse_K: number | null;
      global_r2: number | null;
      row_mean_baseline_mae_K: number;
      per_row_r2_all_negative: boolean;
      per_blade_row: Record<string, Record<string, number>> | null;
    };
    limitations: string[];
  };
  phase9_registry: {
    loaded_from_file: boolean;
    entry_count: number;
  };
}

export interface Stage3PerFileStats {
  rows_raw: number;
  dropped_nonfinite: number;
  dropped_physical_range: number;
  rows_kept: number;
  unique_coord_uid: number;
  measured_wire_offset_D: number;
  expected_wire_offset_D: number;
}

export interface Stage3ThermoMetrics {
  n: number;
  si_linear_r2: number;
  implied_T_pl_over_T_inf: number;
  Ps_Pa_mean: number;
  rho_kg_m3_mean: number;
}

export interface Stage3ValidationMetrics {
  n: number;
  mae: number;
  rmse: number;
  r2: number;
  bias: number;
  p95_abs_err: number;
}

export interface Stage3SensorReportResponse {
  timestamp_utc: string;
  stage: string;
  preserved_stage2_checkpoints: {
    before: Record<string, string>;
    after: Record<string, string>;
    all_unchanged: boolean;
  };
  ingestion_report: {
    archive: string;
    provenance: string;
    rig_geometry: string;
    coordinate_transform: string;
    units_converted: Record<string, string>;
    unavailable_metadata: string[];
    total_rows: number;
    unique_coord_uids: number;
    flagged_theta_outliers: number;
    per_file: Record<string, Stage3PerFileStats>;
  };
  split_verification: {
    band_X_piv: [number, number];
    train_rows: number;
    test_rows: number;
    duplicate_coord_overlap: number;
  };
  train_only_scaler: {
    xyz_min: [number, number, number];
    xyz_max: [number, number, number];
    br_min: number;
    br_max: number;
    theta_mean: number;
    theta_std: number;
  };
  si_thermodynamic_consistency: Record<string, Stage3ThermoMetrics>;
  linked_stage2_independent_sensor_validation: Record<
    string,
    Record<string, Record<string, Stage3ValidationMetrics>>
  >;
  verdicts: Record<string, string>;
}

export interface ComponentTetMeshSummary {
  element_count: number;
  volume_mm3: number;
  volume_error_pct: number;
  inverted_tets: number;
  nonmanifold_pinch_edges: number;
  is_positive_closed_tet_complex: boolean;
  is_valid_volumetric_mesh: boolean;
  mesh_method: string;
}

export interface ComponentGeometryInfo {
  blade_row: BladeRow;
  stage: number;
  row_type: "Stator" | "Rotor";
  blade_count: number;
  rpm: number;
  source_vertex_count: number;
  source_triangle_count: number;
  source_node_count: number;
  surface_area_mm2: number;
  enclosed_volume_mm3: number;
  enclosed_volume_m3: number;
  is_watertight: boolean;
  boundary_edges: number;
  nonmanifold_edges: number;
  inconsistent_half_edges: number;
  flipped_triangles_repaired: number;
  x_range_mm: [number, number];
  r_range_mm: [number, number];
  gas_surface_temp_range_K: [number, number];
  temp_data_provenance: string;
  blade_mounted_sensor_data_available: boolean;
  alloy: {
    airfoil_alloy: string | null;
    band_alloy: string | null;
    processing_form: string | null;
    isotropy: string | null;
    source: string | null;
    full_temp_property_table_in_nasa_archive: boolean;
  };
  volumetric_tet_mesh: ComponentTetMeshSummary | null;
}

export interface GeometryComponentsResponse {
  source: string;
  provenance: string;
  units: {
    length: string;
    surface_area: string;
    enclosed_volume: string;
    temperature: string;
  };
  total_blades: number;
  total_source_surface_area_mm2: number;
  total_source_volume_mm3: number;
  blade_mounted_sensor_data_available: boolean;
  sensor_compatibility_note: string;
  components: Record<BladeRow, ComponentGeometryInfo>;
}

export interface Stage3SensorPointsResponse {
  archive: string;
  provenance: string;
  rig_geometry: string;
  coordinate_frame: string;
  coordinate_transform: string;
  units: {
    X_piv: string;
    Y_piv: string;
    Z_piv: string;
    theta: string;
  };
  compatibility_disclaimer: string;
  filters: { br: string; source_kind: string; max_points: number };
  total_available: number;
  returned_count: number;
  stride: number;
  bounds: {
    X_piv: [number, number];
    Y_piv: [number, number];
    Z_piv: [number, number];
    theta: [number, number];
  };
  outlier_count_returned: number;
  X_piv: number[];
  Y_piv: number[];
  Z_piv: number[];
  BR: number[];
  theta: number[];
  source_kind: string[];
  source_file: string[];
  wire_offset_D: number[];
  is_theta_outlier: boolean[];
}

export interface Stage3SensorSlice {
  name: string;
  kind: "centerline" | "xplane";
  plane_value_D: number;
  vertex_count: number;
  triangle_count: number;
  interpolation_method: string;
  positions: number[];
  theta: number[];
  indices: number[];
}

export interface Stage3IRWallFootprint {
  source: string;
  provenance: string;
  variable: string;
  nx: number;
  nz: number;
  x_range_D: [number, number];
  z_range_D: [number, number];
  eta_range: [number, number];
  eta_p99: number;
  values: (number | null)[];
}

export interface Stage3SensorSlicesResponse {
  br: number;
  provenance: string;
  extrapolation_warning: string;
  rig_geometry_metadata: {
    verified_from_nasa_data: {
      hole_count: number;
      hole_centers_Z_over_D: number[];
      hole_pitch_over_D: number;
      hole_pitch_source: string;
      x_injection_datum_over_D: number;
      measured_jet_exit_angle_deg: Record<string, { median: number; p90: number }>;
      wire_offsets_D: Record<string, number>;
    };
    schematic_assumptions: {
      hole_diameter_D: number;
      default_inclination_deg: number;
      plate_thickness_D: number;
      plate_X_range_D: [number, number];
      plate_Z_range_D: [number, number];
      plenum_depth_D: number;
      note: string;
    };
  };
  slices: Stage3SensorSlice[];
  ir_wall_footprint: Stage3IRWallFootprint | null;
}

export type ViewerWorkspaceMode = "turbine" | "sensor_rig" | "cooled_blade";

export interface BenchmarkMetricRow {
  track: string;
  blade_row: BladeRow;
  model: string;
  n: number;
  mae_K: number;
  rmse_K: number;
  r2: number;
  mean_bias_K: number;
  p95_abs_err_K: number;
  max_abs_err_K: number;
  pearson_r: number;
  std_ratio_pred_over_true: number;
}

export interface BenchmarkSummaryResponse {
  benchmark_name: string;
  scientific_scope: string;
  bias_convention: string;
  track_2_exclusion_note?: string | null;
  variance_decompositions: Record<
    string,
    Record<
      string,
      {
        n_total: number;
        between_rows_pct: number;
        within_rows_pct: number;
        global_r2: number;
        pooled_within_row_r2: number;
      }
    >
  >;
  metrics_table: BenchmarkMetricRow[];
}

export interface CompareResponse {
  blade_row: BladeRow;
  task: PredictionTask;
  units: { coordinates: string; time: string; temperature: string };
  query_m: { x_m: number; y_m: number; z_m: number; time_s: number };
  cfd_reference: InspectResponse;
  phase9_primary: {
    selected_model: string;
    model_status: string;
    predicted_temperature_K: number;
    signed_error_vs_cfd_K: number;
    abs_error_vs_cfd_K: number;
    nn_dist_mm: number;
    ood_warning: boolean;
    ood_severity: OodSeverity;
    warnings: string[];
    validation_metrics: RegistryEntry["validation_metrics"] | null;
  };
  pinn_v2_experimental: {
    model_name: string;
    model_status: string;
    predicted_temperature_K: number;
    signed_error_vs_cfd_K: number;
    abs_error_vs_cfd_K: number;
    ood_warning: boolean;
    warnings: string[];
  } | null;
  pinn_v2_unavailable_reason: string | null;
  error_note: string;
  scientific_scope: string;
}

export type StructuralLoadCase =
  | "thermal_only"
  | "centrifugal_only"
  | "pressure_only"
  | "combined_thermal_mechanical";

export interface Stage4SummaryResponse {
  stage: string;
  overall_verdict: string;
  implementation_verdict: string;
  scientific_real_turbine_cht_verdict: string;
  scientific_scope: string;
  volumetric_tet_meshes: Record<
    BladeRow,
    {
      blade_row: BladeRow;
      node_count: number;
      interior_node_count: number;
      boundary_node_count: number;
      element_count: number;
      orphan_nodes: number;
      inverted_tets: number;
      open_edges: number;
      nonmanifold_edges: number;
      is_valid_volumetric_mesh: boolean;
      volume_mm3: number;
      q_min: number;
      q_mean: number;
      volume_error_pct: number;
      surface_dev_mean_mm: number;
    }
  >;
  rotor1_pinn_diagnosis_and_fem_validation: Record<string, any>;
  operating_scenarios_strictly_separated: Record<string, any>;
  material_provenance: Record<string, any>;
  analytical_benchmarks: Record<string, any>;
}

export interface Stage5SummaryResponse {
  validation_scope: string;
  scientific_restrictions: string[];
  stage5_2_all_four_meshes_valid: boolean;
  stage5_2_convergence: Record<string, any>;
  stage5_3_validation: {
    centrifugal_spinning_bar_refinement: Record<string, any>;
    pressure_traction_benchmarks: Record<string, any>;
    temperature_dependent_material_benchmark: Record<string, any>;
  };
  blades: Record<
    BladeRow,
    {
      blade_row: BladeRow;
      is_rotor: boolean;
      nasa_cr167955_alloy_status: Record<string, string>;
      mesh_valid: boolean;
      node_count: number;
      element_count: number;
      hub_constrained_node_count: number;
      closed_surface_hydrostatic_check: Record<string, number>;
      linear_superposition_check: {
        displacement_relative_l2_diff: number;
        stress_relative_l2_diff: number;
      };
      load_cases: Record<
        StructuralLoadCase,
        {
          summary: Record<string, any>;
          load_metadata: Record<string, any>;
          temperature_stats_k: Record<string, number>;
          is_validated_turbine_prediction: boolean;
        }
      >;
    }
  >;
  synthetic_t_dependent_material_demo_rotor1: {
    summary: Record<string, any>;
    temperature_stats_k: Record<string, number>;
    is_validated_turbine_prediction: boolean;
  };
}

export interface Stage5FieldSurfaceResponse {
  blade_row: BladeRow;
  load_case: StructuralLoadCase;
  scope: string;
  units: { coordinates: string; displacement: string; stress: string };
  node_count_total: number;
  element_count_total: number;
  boundary_vertex_count: number;
  boundary_triangle_count: number;
  center_offset_mm: [number, number, number];
  positions_mm: number[];
  displacement_vec_mm: number[];
  displacement_mag_mm: number[];
  von_mises_mpa: number[];
  indices: number[];
  hub_constrained_vertex_indices: number[];
  stats: {
    max_displacement_mm: number;
    avg_displacement_mm: number;
    max_element_von_mises_mpa: number;
    avg_element_von_mises_mpa: number;
    max_nodal_von_mises_mpa: number;
  };
  disclaimer: string;
}

export interface Stage7BenchmarkStats {
  runs: number;
  mean_ms: number;
  p50_ms: number;
  p95_ms: number;
  p99_ms: number;
  min_ms: number;
  max_ms: number;
  throughput_req_per_s?: number;
}

export interface Stage7PerformanceResponse {
  cpu_inference_benchmark: {
    device: string;
    torch_version: string;
    peak_python_traced_memory_MB: number;
    benchmarks: Record<string, Stage7BenchmarkStats>;
  } | null;
  streaming_and_http_benchmark: {
    device: string;
    transport: string;
    startup_init_ms: number;
    peak_python_traced_memory_MB: number;
    benchmarks: Record<string, Stage7BenchmarkStats>;
  } | null;
  cfd_speedup_note: string;
}

export interface RoadmapStatusResponse {
  scientific_scope: string;
  stages: {
    stage: number;
    name: string;
    status: string;
    module?: string;
    endpoint?: string;
  }[];
}
