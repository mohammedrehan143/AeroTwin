import { useEffect, useMemo, useRef } from "react";
import { Canvas, useFrame, useThree } from "@react-three/fiber";
import { Environment, Html, Lightformer, OrbitControls } from "@react-three/drei";
import type { OrbitControls as OrbitControlsImpl } from "three-stdlib";
import * as THREE from "three";
import type {
  AnalyticsResponse,
  AssemblyResponse,
  AssemblyRowData,
  BladeRow,
  CameraPreset,
  HotspotRegion,
  PinnSurfaceResponse,
  PinnSurfaceRow,
  SurfaceFieldMode,
  ViewMode,
} from "../types/aerotwin";

export interface AssemblyInspectedInfo {
  blade_row: BladeRow;
  instance_id: number;
  is_source_blade: boolean;
  x_m: number;
  y_m: number;
  z_m: number;
  T_K: number;
  row_temp_range_K: [number, number];
  cfd_node_index?: number;
  grid_resolution?: string;
  pinn_temp_K?: number;
  abs_error_K?: number;
  ood_warning?: boolean;
}

interface TurbineAssemblySceneProps {
  assembly: AssemblyResponse | null;
  analytics: AnalyticsResponse | null;
  pinnSurface: PinnSurfaceResponse | null;
  fieldMode: SurfaceFieldMode;
  visibleRows: Record<BladeRow, boolean>;
  showCasing: boolean;
  cutawayCasing: boolean;
  showShaft: boolean;
  showAirflow: boolean;
  showTempMap: boolean;
  perRowScale: boolean;
  showHotspots: boolean;
  explodedView: boolean;
  inspectionMode: boolean;
  selectedComponent: BladeRow | null;
  showCallouts: boolean;
  viewMode: ViewMode;
  cameraPreset: CameraPreset;
  resetSignal: number;
  onSelectPoint: (info: AssemblyInspectedInfo) => void;
}

const SCALE = 0.015; // 100 mm -> 1.5 scene units (radius ~5.5, total length ~4.2)
const ROW_ORDER: BladeRow[] = ["Stator_1", "Rotor_1", "Stator_2", "Rotor_2"];

// Classic CFD thermal contour colormap matching reference image:
// deep cobalt blue -> cyan -> yellow -> vivid orange -> crimson red -> dark red
function staticTempToRgb(t: number, tMin: number, tMax: number): [number, number, number] {
  const u = Math.max(0, Math.min(1, (t - tMin) / Math.max(tMax - tMin, 1e-6)));
  const stops: [number, number, number, number][] = [
    [0.0, 0.08, 0.22, 0.72],  // Deep cobalt blue (coolest)
    [0.20, 0.10, 0.56, 0.88], // Bright blue-cyan
    [0.36, 0.30, 0.82, 0.65], // Aqua / teal-green transition
    [0.50, 0.96, 0.90, 0.22], // Vivid yellow
    [0.68, 0.96, 0.45, 0.08], // Intense orange-red
    [0.85, 0.80, 0.12, 0.08], // Crimson red
    [1.0, 0.48, 0.05, 0.05],  // Deep hot-spot dark red
  ];
  for (let i = 0; i < stops.length - 1; i++) {
    const a = stops[i];
    const b = stops[i + 1];
    if (u >= a[0] && u <= b[0]) {
      const f = (u - a[0]) / Math.max(b[0] - a[0], 1e-6);
      return [
        a[1] + f * (b[1] - a[1]),
        a[2] + f * (b[2] - a[2]),
        a[3] + f * (b[3] - a[3]),
      ];
    }
  }
  return [0.48, 0.05, 0.05];
}

// Sequential absolute-error colormap: dark blue (0 K) -> teal -> yellow -> crimson (max error)
function errorToRgb(err: number, errMax: number): [number, number, number] {
  const u = Math.max(0, Math.min(1, err / Math.max(errMax, 1e-6)));
  const stops: [number, number, number, number][] = [
    [0.0, 0.06, 0.09, 0.26],  // Low error (~0 K)
    [0.30, 0.05, 0.45, 0.56], // Teal
    [0.65, 0.98, 0.80, 0.08], // Yellow
    [1.0, 0.86, 0.15, 0.15],  // High error (crimson)
  ];
  for (let i = 0; i < stops.length - 1; i++) {
    const a = stops[i];
    const b = stops[i + 1];
    if (u >= a[0] && u <= b[0]) {
      const f = (u - a[0]) / Math.max(b[0] - a[0], 1e-6);
      return [
        a[1] + f * (b[1] - a[1]),
        a[2] + f * (b[2] - a[2]),
        a[3] + f * (b[3] - a[3]),
      ];
    }
  }
  return [0.86, 0.15, 0.15];
}

// Convert LatheGeometry revolved around +Y into engine axial +X
const LATHE_TO_AXIAL: [number, number, number] = [0, 0, -Math.PI / 2];

// Cutaway angle keeping back/top/bottom solid and opening front (+Z, slightly up) window
const CUT_PHI_START = 0.48 * Math.PI;
const CUT_PHI_LEN = 1.24 * Math.PI;

/**
 * Thick-walled machined cutaway casing shell with outer ribs, flanges, and cross-section end caps.
 */
function ThickLatheCasing({
  innerCurve,
  wallThickness,
  phiStart,
  phiLength,
  color = "#7c8798",
  metalness = 0.84,
  roughness = 0.34,
  opacity = 1,
  transparent = false,
}: {
  innerCurve: [number, number][];
  wallThickness: number;
  phiStart: number;
  phiLength: number;
  color?: string;
  metalness?: number;
  roughness?: number;
  opacity?: number;
  transparent?: boolean;
}) {
  const { shellGeo, capStartGeo, capEndGeo } = useMemo(() => {
    // Closed profile polygon in (r, x_rel) plane for LatheGeometry
    const innerPts = innerCurve.map(([x, r]) => new THREE.Vector2(r * SCALE, x * SCALE));
    const outerPts = [...innerCurve]
      .reverse()
      .map(([x, r]) => new THREE.Vector2((r + wallThickness) * SCALE, x * SCALE));
    const closedProfile = [...innerPts, ...outerPts, innerPts[0].clone()];
    const shell = new THREE.LatheGeometry(closedProfile, 72, phiStart, phiLength);
    shell.computeVertexNormals();

    // End-cap cross-section geometry at phiStart and phiStart + phiLength
    const buildCap = (phi: number) => {
      const n = innerCurve.length;
      const verts: number[] = [];
      const idx: number[] = [];
      const sinP = Math.sin(phi);
      const cosP = Math.cos(phi);
      for (let i = 0; i < n; i++) {
        const [x, rIn] = innerCurve[i];
        const rOut = rIn + wallThickness;
        const rx = x * SCALE;
        const r0 = rIn * SCALE;
        const r1 = rOut * SCALE;
        // Lathe local coords: (r * sin(phi), x_rel, r * cos(phi))
        verts.push(r0 * sinP, rx, r0 * cosP);
        verts.push(r1 * sinP, rx, r1 * cosP);
      }
      for (let i = 0; i < n - 1; i++) {
        const a = i * 2;
        const b = a + 1;
        const c = a + 3;
        const d = a + 2;
        idx.push(a, b, c, a, c, d);
      }
      const g = new THREE.BufferGeometry();
      g.setAttribute("position", new THREE.Float32BufferAttribute(verts, 3));
      g.setIndex(idx);
      g.computeVertexNormals();
      return g;
    };

    const isCutaway = phiLength < Math.PI * 1.99;
    return {
      shellGeo: shell,
      capStartGeo: isCutaway ? buildCap(phiStart) : null,
      capEndGeo: isCutaway ? buildCap(phiStart + phiLength) : null,
    };
  }, [innerCurve, wallThickness, phiStart, phiLength]);

  useEffect(() => {
    return () => {
      shellGeo.dispose();
      capStartGeo?.dispose();
      capEndGeo?.dispose();
    };
  }, [shellGeo, capStartGeo, capEndGeo]);

  return (
    <group rotation={LATHE_TO_AXIAL}>
      <mesh geometry={shellGeo} castShadow receiveShadow>
        <meshStandardMaterial
          color={color}
          metalness={metalness}
          roughness={roughness}
          side={THREE.DoubleSide}
          transparent={transparent}
          opacity={opacity}
        />
      </mesh>
      {capStartGeo && (
        <mesh geometry={capStartGeo}>
          <meshStandardMaterial color="#a6b0bf" metalness={0.85} roughness={0.28} side={THREE.DoubleSide} />
        </mesh>
      )}
      {capEndGeo && (
        <mesh geometry={capEndGeo}>
          <meshStandardMaterial color="#a6b0bf" metalness={0.85} roughness={0.28} side={THREE.DoubleSide} />
        </mesh>
      )}
    </group>
  );
}

/**
 * Instanced hex flange bolts distributed around the casing mounting rings.
 */
function FlangeBoltRing({
  xMm,
  radiusMm,
  count,
  cutaway,
}: {
  xMm: number;
  radiusMm: number;
  count: number;
  cutaway: boolean;
}) {
  const ref = useRef<THREE.InstancedMesh>(null);
  const boltGeo = useMemo(() => new THREE.CylinderGeometry(0.055, 0.055, 0.14, 6), []);

  useEffect(() => {
    const mesh = ref.current;
    if (!mesh) return;
    const dummy = new THREE.Object3D();
    let placed = 0;
    for (let i = 0; i < count; i++) {
      const phi = (i / count) * Math.PI * 2;
      if (cutaway) {
        const diff = ((phi - CUT_PHI_START) % (Math.PI * 2) + Math.PI * 2) % (Math.PI * 2);
        if (diff > CUT_PHI_LEN) continue;
      }
      const r = radiusMm * SCALE;
      dummy.position.set(xMm * SCALE, -r * Math.sin(phi), r * Math.cos(phi));
      dummy.rotation.set(0, 0, Math.PI / 2);
      dummy.updateMatrix();
      mesh.setMatrixAt(placed++, dummy.matrix);
    }
    mesh.count = placed;
    mesh.instanceMatrix.needsUpdate = true;
  }, [xMm, radiusMm, count, cutaway]);

  useEffect(() => () => boltGeo.dispose(), [boltGeo]);

  return (
    <instancedMesh ref={ref} args={[boltGeo, undefined, count]}>
      <meshStandardMaterial color="#cbd5e1" metalness={0.92} roughness={0.22} />
    </instancedMesh>
  );
}

/**
 * Full 360-degree NASA EEE outer casing, inter-stage flanges, stiffening ribs, and bolts.
 */
function OuterCasingAssembly({
  shroudProfileMm,
  xOriginMm,
  cutaway,
  thermalFocus,
}: {
  shroudProfileMm: [number, number][];
  xOriginMm: number;
  cutaway: boolean;
  thermalFocus: boolean;
}) {
  const relShroud = useMemo<[number, number][]>(() => {
    const pts = shroudProfileMm.map(([x, r]): [number, number] => [x - xOriginMm, r + 4]);
    // Extend slightly front and back with realistic inlet/exhaust collars
    const [x0, r0] = pts[0];
    const [x1, r1] = pts[pts.length - 1];
    return [
      [x0 - 42, r0 + 18],
      [x0 - 30, r0 + 18],
      [x0 - 20, r0 + 2],
      ...pts,
      [x1 + 22, r1 + 6],
      [x1 + 36, r1 + 14],
      [x1 + 48, r1 + 14],
    ];
  }, [shroudProfileMm, xOriginMm]);

  const phiStart = cutaway ? CUT_PHI_START : 0;
  const phiLen = cutaway ? CUT_PHI_LEN : Math.PI * 2;
  const xMin = relShroud[0][0];
  const xMax = relShroud[relShroud.length - 1][0];
  const rFront = relShroud[0][1];
  const rRear = relShroud[relShroud.length - 1][1];

  const ribSpecs = useMemo(() => {
    // Structural circumferential flange/rib stations along the casing
    const fracStations = [0.02, 0.25, 0.50, 0.72, 0.96];
    return fracStations.map((f) => {
      const targetX = xMin + f * (xMax - xMin);
      const nearest = relShroud.reduce((best, p) => (Math.abs(p[0] - targetX) < Math.abs(best[0] - targetX) ? p : best), relShroud[0]);
      return { x: nearest[0], r: nearest[1] + 18, w: f === 0.02 || f === 0.96 ? 12 : 8, h: f === 0.02 || f === 0.96 ? 24 : 14 };
    });
  }, [relShroud, xMin, xMax]);

  const casingOpacity = thermalFocus ? 0.28 : 1;

  return (
    <group>
      <ThickLatheCasing
        innerCurve={relShroud}
        wallThickness={18}
        phiStart={phiStart}
        phiLength={phiLen}
        color="#647082"
        metalness={0.86}
        roughness={0.34}
        transparent={thermalFocus}
        opacity={casingOpacity}
      />
      {ribSpecs.map((rib, idx) => (
        <ThickLatheCasing
          key={idx}
          innerCurve={[
            [rib.x - rib.w / 2, rib.r],
            [rib.x + rib.w / 2, rib.r],
          ]}
          wallThickness={rib.h}
          phiStart={phiStart}
          phiLength={phiLen}
          color="#8592a6"
          metalness={0.88}
          roughness={0.28}
          transparent={thermalFocus}
          opacity={casingOpacity}
        />
      ))}
      <FlangeBoltRing xMm={xMin + 5} radiusMm={rFront + 32} count={36} cutaway={cutaway} />
      <FlangeBoltRing xMm={xMax - 5} radiusMm={rRear + 32} count={36} cutaway={cutaway} />
      <FlangeBoltRing xMm={(xMin + xMax) * 0.5} radiusMm={408} count={30} cutaway={cutaway} />
    </group>
  );
}

/**
 * Multi-stepped machined central turbine shaft and NASA hub drum/rotor disks.
 */
function ShaftAndHubAssembly({
  hubProfileMm,
  xOriginMm,
  explodedOffset,
}: {
  hubProfileMm: [number, number][];
  xOriginMm: number;
  explodedOffset: number;
}) {
  const shaftRef = useRef<THREE.Group>(null);

  const { shaftGeo, hubDrumGeo } = useMemo(() => {
    // Realistic stepped central rotating shaft extending well beyond inlet and outlet
    const shaftPts = [
      [0.01, -260],
      [78, -260],
      [82, -252],
      [82, -195],
      [112, -190],
      [112, -148],
      [165, -142],
      [165, -110],
      [215, -104],
      [215, -40],
      [230, -32],
      [230, 32],
      [215, 40],
      [215, 108],
      [160, 118],
      [160, 152],
      [118, 160],
      [118, 210],
      [88, 218],
      [88, 268],
      [0.01, 268],
    ].map(([r, x]) => new THREE.Vector2(r * SCALE, x * SCALE));
    const sGeo = new THREE.LatheGeometry(shaftPts, 64);
    sGeo.computeVertexNormals();

    // Exact NASA EEE hub.csv annular drum connected cleanly down to the shaft core
    const hubRel = hubProfileMm.map(([x, r]) => new THREE.Vector2(r * SCALE, (x - xOriginMm) * SCALE));
    const first = hubRel[0];
    const last = hubRel[hubRel.length - 1];
    const hubPoly = [
      new THREE.Vector2(170 * SCALE, first.y),
      ...hubRel,
      new THREE.Vector2(170 * SCALE, last.y),
      new THREE.Vector2(170 * SCALE, first.y),
    ];
    const hGeo = new THREE.LatheGeometry(hubPoly, 64);
    hGeo.computeVertexNormals();

    return { shaftGeo: sGeo, hubDrumGeo: hGeo };
  }, [hubProfileMm, xOriginMm]);

  useEffect(() => {
    return () => {
      shaftGeo.dispose();
      hubDrumGeo.dispose();
    };
  }, [shaftGeo, hubDrumGeo]);

  useFrame(() => {
    if (shaftRef.current) {
      shaftRef.current.position.x = THREE.MathUtils.lerp(shaftRef.current.position.x, explodedOffset, 0.08);
    }
  });

  return (
    <group ref={shaftRef}>
      <group rotation={LATHE_TO_AXIAL}>
        <mesh geometry={shaftGeo} castShadow receiveShadow>
          <meshStandardMaterial color="#b4bcc8" metalness={0.93} roughness={0.22} />
        </mesh>
        <mesh geometry={hubDrumGeo} castShadow receiveShadow>
          <meshStandardMaterial color="#596475" metalness={0.86} roughness={0.38} />
        </mesh>
      </group>
    </group>
  );
}

/**
 * Full 360-degree circumferential blade ring built from the single real NASA SURFDATA blade mesh.
 * Uses THREE.InstancedMesh (1 draw call per blade row = 4 draw calls for all 240 blades).
 */
function BladeRowInstancedRing({
  rowName,
  rowData,
  pinnRow,
  fieldMode,
  globalTMin,
  globalTMax,
  globalErrMax,
  xOriginMm,
  showTempMap,
  inspectionMode,
  isSelected,
  hasSelection,
  targetXOffset,
  onSelectPoint,
}: {
  rowName: BladeRow;
  rowData: AssemblyRowData;
  pinnRow?: PinnSurfaceRow;
  fieldMode: SurfaceFieldMode;
  globalTMin: number;
  globalTMax: number;
  globalErrMax: number;
  xOriginMm: number;
  showTempMap: boolean;
  inspectionMode: boolean;
  isSelected: boolean;
  hasSelection: boolean;
  targetXOffset: number;
  onSelectPoint: (info: AssemblyInspectedInfo) => void;
}) {
  const meshRef = useRef<THREE.InstancedMesh>(null);
  const groupRef = useRef<THREE.Group>(null);
  const sourceRingRef = useRef<THREE.Mesh>(null);

  const bladeGeo = useMemo(() => {
    const nVerts = rowData.temps_K.length;
    const positions = new Float32Array(nVerts * 3);
    const colors = new Float32Array(nVerts * 3);
    for (let i = 0; i < nVerts; i++) {
      positions[i * 3] = rowData.positions_mm[i * 3] * SCALE;
      positions[i * 3 + 1] = rowData.positions_mm[i * 3 + 1] * SCALE;
      positions[i * 3 + 2] = rowData.positions_mm[i * 3 + 2] * SCALE;
      let rgb: [number, number, number];
      const isOod = pinnRow?.ood_flags[i] ?? false;
      if (fieldMode === "error" && pinnRow) {
        rgb = isOod ? [0.45, 0.50, 0.58] : errorToRgb(pinnRow.abs_error_K[i], globalErrMax);
      } else if (fieldMode === "pinn" && pinnRow) {
        rgb = isOod ? [0.45, 0.50, 0.58] : staticTempToRgb(pinnRow.pinn_temps_K[i], globalTMin, globalTMax);
      } else {
        rgb = staticTempToRgb(rowData.temps_K[i], globalTMin, globalTMax);
      }
      colors[i * 3] = rgb[0];
      colors[i * 3 + 1] = rgb[1];
      colors[i * 3 + 2] = rgb[2];
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(positions, 3));
    g.setAttribute("color", new THREE.BufferAttribute(colors, 3));
    g.setIndex(rowData.indices);
    g.computeVertexNormals();
    return g;
  }, [rowData, pinnRow, fieldMode, globalTMin, globalTMax, globalErrMax]);

  useEffect(() => {
    const inst = meshRef.current;
    if (!inst) return;
    const dummy = new THREE.Object3D();
    const tint = new THREE.Color();
    for (let k = 0; k < rowData.blade_count; k++) {
      const angle = (k / rowData.blade_count) * Math.PI * 2;
      dummy.position.set(0, 0, 0);
      dummy.rotation.set(angle, 0, 0); // Rotate around engine axial X-axis!
      dummy.updateMatrix();
      inst.setMatrixAt(k, dummy.matrix);

      // Dim non-selected rings when a specific component is selected or highlight source blade in inspection mode
      if (hasSelection && !isSelected) {
        tint.set("#3a4556");
      } else if (inspectionMode) {
        tint.set(k === 0 ? "#ffffff" : "#5e6a7c");
      } else {
        tint.set("#ffffff");
      }
      inst.setColorAt(k, tint);
    }
    inst.instanceMatrix.needsUpdate = true;
    if (inst.instanceColor) inst.instanceColor.needsUpdate = true;
  }, [rowData.blade_count, inspectionMode, isSelected, hasSelection]);

  useEffect(() => () => bladeGeo.dispose(), [bladeGeo]);

  // Smooth exploded-view axial slide
  useFrame(() => {
    if (groupRef.current) {
      groupRef.current.position.x = THREE.MathUtils.lerp(groupRef.current.position.x, targetXOffset, 0.08);
    }
  });

  const handleClick = (e: any) => {
    e.stopPropagation();
    const instanceId = typeof e.instanceId === "number" ? e.instanceId : 0;
    const angle = (instanceId / rowData.blade_count) * Math.PI * 2;
    // Rotate clicked world point back into source blade frame to find closest real CFD vertex
    const localPt = e.point.clone();
    localPt.x -= groupRef.current ? groupRef.current.position.x : 0;
    const px = localPt.x / SCALE;
    const py = localPt.y / SCALE;
    const pz = localPt.z / SCALE;
    const cosA = Math.cos(-angle);
    const sinA = Math.sin(-angle);
    const sy = py * cosA - pz * sinA;
    const sz = py * sinA + pz * cosA;

    let bestIdx = 0;
    let bestD2 = Infinity;
    const nVerts = rowData.temps_K.length;
    for (let i = 0; i < nVerts; i++) {
      const dx = rowData.positions_mm[i * 3] - px;
      const dy = rowData.positions_mm[i * 3 + 1] - sy;
      const dz = rowData.positions_mm[i * 3 + 2] - sz;
      const d2 = dx * dx + dy * dy + dz * dz;
      if (d2 < bestD2) {
        bestD2 = d2;
        bestIdx = i;
      }
    }
    onSelectPoint({
      blade_row: rowName,
      instance_id: instanceId,
      is_source_blade: instanceId === 0,
      x_m: (rowData.positions_mm[bestIdx * 3] + xOriginMm) * 1e-3,
      y_m: rowData.positions_mm[bestIdx * 3 + 1] * 1e-3,
      z_m: rowData.positions_mm[bestIdx * 3 + 2] * 1e-3,
      T_K: rowData.temps_K[bestIdx],
      row_temp_range_K: rowData.temp_range_K,
      pinn_temp_K: pinnRow?.pinn_temps_K[bestIdx],
      abs_error_K: pinnRow?.abs_error_K[bestIdx],
      ood_warning: pinnRow?.ood_flags[bestIdx],
    });
  };

  return (
    <group ref={groupRef}>
      <instancedMesh
        ref={meshRef}
        args={[bladeGeo, undefined, rowData.blade_count]}
        castShadow
        receiveShadow
        onClick={handleClick}
      >
        <meshStandardMaterial
          vertexColors={showTempMap}
          color={showTempMap ? "#ffffff" : "#9aa6b8"}
          metalness={showTempMap ? 0.24 : 0.88}
          roughness={showTempMap ? 0.26 : 0.28}
          side={THREE.DoubleSide}
        />
      </instancedMesh>
      {(inspectionMode || isSelected) && (
        <mesh ref={sourceRingRef} geometry={bladeGeo}>
          <meshBasicMaterial color={isSelected ? "#38bdf8" : "#7dd3fc"} wireframe transparent opacity={isSelected ? 0.55 : 0.28} />
        </mesh>
      )}
    </group>
  );
}

/**
 * Subtle translucent cyan-blue inlet & exhaust airflow ribbons matching aerospace simulation style.
 */
function AirflowStreamlines() {
  const streams = useMemo(() => {
    const curves: { geo: THREE.TubeGeometry; key: string }[] = [];
    const nAngles = 18;
    for (let i = 0; i < nAngles; i++) {
      const phi = (i / nAngles) * Math.PI * 2;
      const cosP = Math.cos(phi);
      const sinP = Math.sin(phi);
      // Inlet streamlines
      const rIn = (335 + (i % 3) * 16) * SCALE;
      const inCurve = new THREE.CatmullRomCurve3([
        new THREE.Vector3(-4.6, rIn * 0.96 * sinP, rIn * 0.96 * cosP),
        new THREE.Vector3(-3.3, rIn * 0.99 * sinP, rIn * 0.99 * cosP),
        new THREE.Vector3(-2.1, rIn * sinP, rIn * cosP),
      ]);
      curves.push({ key: `in-${i}`, geo: new THREE.TubeGeometry(inCurve, 20, 0.028, 6, false) });

      // Outlet streamlines
      const rOut = (330 + (i % 3) * 20) * SCALE;
      const outCurve = new THREE.CatmullRomCurve3([
        new THREE.Vector3(2.1, rOut * sinP, rOut * cosP),
        new THREE.Vector3(3.4, rOut * 1.03 * sinP, rOut * 1.03 * cosP),
        new THREE.Vector3(4.9, rOut * 1.07 * sinP, rOut * 1.07 * cosP),
      ]);
      curves.push({ key: `out-${i}`, geo: new THREE.TubeGeometry(outCurve, 20, 0.032, 6, false) });
    }
    return curves;
  }, []);

  useEffect(() => () => streams.forEach((s) => s.geo.dispose()), [streams]);

  return (
    <group>
      {streams.map((s) => (
        <mesh key={s.key} geometry={s.geo}>
          <meshBasicMaterial color="#38bdf8" transparent opacity={0.22} depthWrite={false} blending={THREE.AdditiveBlending} />
        </mesh>
      ))}
    </group>
  );
}

/**
 * Floating callout leader tags displaying real CFD StaticTemperature[K] ranges per blade row.
 */
function StageCallouts({
  assembly,
  visibleRows,
  rowOffsets,
}: {
  assembly: AssemblyResponse;
  visibleRows: Record<BladeRow, boolean>;
  rowOffsets: Record<BladeRow, number>;
}) {
  const specs: { row: BladeRow; label: string; color: string }[] = [
    { row: "Stator_1", label: "Stator 1", color: "#ef4444" },
    { row: "Rotor_1", label: "Rotor 1", color: "#f97316" },
    { row: "Stator_2", label: "Stator 2", color: "#facc15" },
    { row: "Rotor_2", label: "Rotor 2", color: "#38bdf8" },
  ];

  return (
    <>
      {specs.map(({ row, label, color }) => {
        if (!visibleRows[row]) return null;
        const d = assembly.rows[row];
        const xCenter = ((d.x_range_mm[0] + d.x_range_mm[1]) / 2 - assembly.x_origin_mm) * SCALE + rowOffsets[row];
        const yTop = d.r_range_mm[1] * SCALE + 1.15;
        return (
          <Html key={row} position={[xCenter, yTop, 0]} center distanceFactor={14} style={{ pointerEvents: "none" }}>
            <div className="callout-badge" style={{ borderColor: color }}>
              <div className="callout-title" style={{ color }}>{label}</div>
              <div className="callout-temp">
                {d.temp_range_K[0].toFixed(0)}–{d.temp_range_K[1].toFixed(0)} K
              </div>
              <div className="callout-meta">{d.blade_count} blades</div>
            </div>
          </Html>
        );
      })}
    </>
  );
}

/**
 * Smooth camera controller supporting view modes, presets, and Reset Camera.
 */
function CameraRig({
  viewMode,
  cameraPreset,
  resetSignal,
}: {
  viewMode: ViewMode;
  cameraPreset: CameraPreset;
  resetSignal: number;
}) {
  const controlsRef = useRef<OrbitControlsImpl>(null);
  const { camera } = useThree();
  const desiredPos = useRef(new THREE.Vector3(6.8, 3.8, 15.2));
  const desiredTarget = useRef(new THREE.Vector3(0, 0, 0));
  const animating = useRef(true);

  useEffect(() => {
    if (cameraPreset === "2d") {
      desiredPos.current.set(0, 0.2, 16.5);
      desiredTarget.current.set(0, 0, 0);
    } else if (cameraPreset === "cross-section") {
      desiredPos.current.set(-14.5, 1.4, 3.2);
      desiredTarget.current.set(0, 0, 0);
    } else if (viewMode === "stage1") {
      desiredPos.current.set(-2.5, 2.5, 12.2);
      desiredTarget.current.set(-1.1, 0, 0);
    } else if (viewMode === "stage2") {
      desiredPos.current.set(3.0, 2.5, 12.5);
      desiredTarget.current.set(0.7, 0, 0);
    } else if (viewMode === "Stator_1") {
      desiredPos.current.set(-3.2, 2.0, 10.8);
      desiredTarget.current.set(-1.35, 0, 0);
    } else if (viewMode === "Rotor_1") {
      desiredPos.current.set(-1.8, 2.0, 10.6);
      desiredTarget.current.set(-0.72, 0, 0);
    } else if (viewMode === "Stator_2") {
      desiredPos.current.set(1.8, 2.2, 11.2);
      desiredTarget.current.set(0.22, 0, 0);
    } else if (viewMode === "Rotor_2") {
      desiredPos.current.set(3.6, 2.2, 11.2);
      desiredTarget.current.set(1.01, 0, 0);
    } else {
      desiredPos.current.set(6.8, 3.8, 15.2);
      desiredTarget.current.set(0, 0, 0);
    }
    animating.current = true;
  }, [viewMode, cameraPreset, resetSignal]);

  useFrame(() => {
    if (!animating.current || !controlsRef.current) return;
    camera.position.lerp(desiredPos.current, 0.08);
    controlsRef.current.target.lerp(desiredTarget.current, 0.08);
    controlsRef.current.update();
    if (camera.position.distanceTo(desiredPos.current) < 0.05) {
      animating.current = false;
    }
  });

  return (
    <OrbitControls
      ref={controlsRef}
      enableDamping
      dampingFactor={0.07}
      minDistance={5}
      maxDistance={32}
      onStart={() => {
        animating.current = false;
      }}
    />
  );
}

function HotspotMarkers({
  hotspots,
  xOriginMm,
  targetXOffset,
}: {
  hotspots: HotspotRegion[];
  xOriginMm: number;
  targetXOffset: number;
}) {
  const groupRef = useRef<THREE.Group>(null);
  useFrame(() => {
    if (groupRef.current) {
      groupRef.current.position.x = THREE.MathUtils.lerp(groupRef.current.position.x, targetXOffset, 0.08);
    }
  });
  return (
    <group ref={groupRef}>
      {hotspots.map((hs) => {
        const px = (hs.peak_x_m * 1000 - xOriginMm) * SCALE;
        const py = hs.peak_y_m * 1000 * SCALE;
        const pz = hs.peak_z_m * 1000 * SCALE;
        return (
          <mesh key={hs.region_id} position={[px, py, pz]}>
            <sphereGeometry args={[0.095, 16, 16]} />
            <meshBasicMaterial color="#fef08a" />
          </mesh>
        );
      })}
    </group>
  );
}

export function TurbineAssemblyScene({
  assembly,
  analytics,
  pinnSurface,
  fieldMode,
  visibleRows,
  showCasing,
  cutawayCasing,
  showShaft,
  showAirflow,
  showTempMap,
  perRowScale,
  showHotspots,
  explodedView,
  inspectionMode,
  selectedComponent,
  showCallouts,
  viewMode,
  cameraPreset,
  resetSignal,
  onSelectPoint,
}: TurbineAssemblySceneProps) {
  const rowOffsets: Record<BladeRow, number> = explodedView
    ? { Stator_1: -2.4, Rotor_1: -0.8, Stator_2: 0.9, Rotor_2: 2.5 }
    : { Stator_1: 0, Rotor_1: 0, Stator_2: 0, Rotor_2: 0 };

  if (!assembly) {
    return (
      <div className="assembly-loading">
        Loading complete NASA EEE 2-Stage HPT assembly (240 blades across 4 circumferential rings)...
      </div>
    );
  }

  const [globalTMinRaw, globalTMaxRaw] = assembly.global_temp_range_K;
  // Shared consistent Kelvin range when comparing Actual CFD vs PINN Predicted
  const globalTMin = pinnSurface ? Math.min(globalTMinRaw, pinnSurface.global_pred_range_K[0]) : globalTMinRaw;
  const globalTMax = pinnSurface ? Math.max(globalTMaxRaw, pinnSurface.global_pred_range_K[1]) : globalTMaxRaw;
  const globalErrMax = pinnSurface ? Math.max(pinnSurface.global_max_abs_error_K, 1.0) : 60.0;
  const thermalFocus = cameraPreset === "thermal";

  return (
    <div className="assembly-canvas-wrap">
      <Canvas
        shadows
        dpr={[1, 2]}
        camera={{ position: [6.8, 3.8, 15.2], fov: 38, near: 0.1, far: 100 }}
        gl={{ antialias: true, toneMapping: THREE.ACESFilmicToneMapping, toneMappingExposure: 1.15 }}
      >
        <color attach="background" args={["#060911"]} />
        <fog attach="fog" args={["#060911", 26, 48]} />

        {/* Offline procedural studio environment for realistic metallic reflections */}
        <Environment resolution={256} frames={1}>
          <Lightformer form="rect" intensity={2.2} position={[0, 10, 6]} scale={[20, 8, 1]} rotation={[Math.PI / 2.5, 0, 0]} color="#e2e8f0" />
          <Lightformer form="rect" intensity={1.6} position={[-12, 4, 8]} scale={[12, 8, 1]} rotation={[0, Math.PI / 3, 0]} color="#93c5fd" />
          <Lightformer form="rect" intensity={1.2} position={[12, 2, -6]} scale={[14, 10, 1]} rotation={[0, -Math.PI / 1.5, 0]} color="#f8fafc" />
          <Lightformer form="ring" intensity={0.9} position={[0, -8, 0]} scale={[22, 22, 1]} rotation={[-Math.PI / 2, 0, 0]} color="#334155" />
        </Environment>

        <ambientLight intensity={0.35} />
        <directionalLight position={[10, 12, 12]} intensity={2.1} castShadow color="#f8fafc" />
        <directionalLight position={[-10, 6, -8]} intensity={1.1} color="#7dd3fc" />
        <pointLight position={[0, 0, 9]} intensity={0.9} color="#e0f2fe" distance={25} />

        {/* Subtle floor reference grid */}
        <gridHelper args={[32, 32, "#1e293b", "#0d1526"]} position={[0, -6.9, 0]} />

        {/* 1. Central rotating stepped shaft & exact hub drum */}
        {showShaft && (
          <ShaftAndHubAssembly
            hubProfileMm={assembly.hub_profile_mm}
            xOriginMm={assembly.x_origin_mm}
            explodedOffset={explodedView ? -0.4 : 0}
          />
        )}

        {/* 2. Four full 360-degree circumferential blade rows (real NASA geometry instanced) */}
        {ROW_ORDER.map((rname) => {
          if (!visibleRows[rname]) return null;
          const rData = assembly.rows[rname];
          const rPinn = pinnSurface?.rows[rname];
          // Use consistent global Kelvin scale in PINN mode so comparisons match CFD directly
          const [tLo, tHi] = perRowScale && fieldMode === "cfd" ? rData.temp_range_K : [globalTMin, globalTMax];
          return (
            <BladeRowInstancedRing
              key={rname}
              rowName={rname}
              rowData={rData}
              pinnRow={rPinn}
              fieldMode={fieldMode}
              globalTMin={tLo}
              globalTMax={tHi}
              globalErrMax={globalErrMax}
              xOriginMm={assembly.x_origin_mm}
              showTempMap={showTempMap}
              inspectionMode={inspectionMode}
              isSelected={selectedComponent === rname}
              hasSelection={selectedComponent !== null}
              targetXOffset={rowOffsets[rname]}
              onSelectPoint={onSelectPoint}
            />
          );
        })}

        {/* 3. Outer machined titanium casing (cutaway or full 360°) */}
        {showCasing && !explodedView && (
          <OuterCasingAssembly
            shroudProfileMm={assembly.shroud_profile_mm}
            xOriginMm={assembly.x_origin_mm}
            cutaway={cutawayCasing}
            thermalFocus={thermalFocus}
          />
        )}

        {/* 4. Subtle inlet & exhaust annular airflow ribbons */}
        {showAirflow && !explodedView && <AirflowStreamlines />}

        {/* 5. Floating temperature range callouts */}
        {showCallouts && (
          <StageCallouts assembly={assembly} visibleRows={visibleRows} rowOffsets={rowOffsets} />
        )}

        {/* 6. Real CFD hotspot region peak markers on original source blades */}
        {showHotspots &&
          analytics &&
          ROW_ORDER.map((rname) =>
            visibleRows[rname] ? (
              <HotspotMarkers
                key={`hs-${rname}`}
                hotspots={analytics.rows[rname].hotspots}
                xOriginMm={assembly.x_origin_mm}
                targetXOffset={rowOffsets[rname]}
              />
            ) : null
          )}

        <CameraRig viewMode={viewMode} cameraPreset={cameraPreset} resetSignal={resetSignal} />
      </Canvas>
    </div>
  );
}
