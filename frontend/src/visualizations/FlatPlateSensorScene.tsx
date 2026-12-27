import { useEffect, useMemo, useRef } from "react";
import { Canvas, useFrame } from "@react-three/fiber";
import { Environment, Html, Lightformer, OrbitControls } from "@react-three/drei";
import type { OrbitControls as OrbitControlsImpl } from "three-stdlib";
import * as THREE from "three";
import type {
  Stage3IRWallFootprint,
  Stage3SensorPointsResponse,
  Stage3SensorSlice,
  Stage3SensorSlicesResponse,
} from "../types/aerotwin";

export interface SelectedSensorPoint {
  index: number;
  X_piv: number;
  Y_piv: number;
  Z_piv: number;
  BR: number;
  theta: number;
  source_kind: string;
  source_file: string;
  wire_offset_D: number;
  is_theta_outlier: boolean;
}

interface FlatPlateSensorSceneProps {
  data: Stage3SensorPointsResponse | null;
  slicesData: Stage3SensorSlicesResponse | null;
  loading: boolean;
  error: string | null;
  colorBy: "theta" | "br" | "outlier";
  planeFilter: "all" | "centerline" | "xplanes";
  highlightOutliers: boolean;
  pointSize: number;
  showSlices: boolean;
  showIrFootprint: boolean;
  showFlowArrows: boolean;
  showLabels: boolean;
  cutawayPlate: boolean;
  holeInclinationDeg: number;
  selectedPoint: SelectedSensorPoint | null;
  resetSignal: number;
  onSelectPoint: (pt: SelectedSensorPoint) => void;
}

// Unified dimensionless coordinate shift: sceneX = X/D + X_SHIFT
const X_SHIFT = -4.0;
const PLATE_X_MIN = -3.6;
const PLATE_X_MAX = 11.4;
const PLATE_Z_MIN = -5.0;
const PLATE_Z_MAX = 5.0;
const PLATE_THICKNESS = 1.6; // schematic assumption (D units)
const HOLE_DIAMETER = 1.0;   // dimensionless D = 1.0
const HOLE_Z_CENTERS = [-3.0, 0.0, 3.0]; // verified from IR_data.zip spanwise eta_IR peaks (P/D = 3.0)

// Classic thermal colormap for dimensionless temperature theta (0 = freestream, 1 = plenum coolant)
function thetaToRgb(t: number, tMin: number, tMax: number): [number, number, number] {
  const u = Math.max(0, Math.min(1, (t - tMin) / Math.max(tMax - tMin, 1e-6)));
  const stops: [number, number, number, number][] = [
    [0.0, 0.08, 0.22, 0.72],
    [0.24, 0.10, 0.62, 0.88],
    [0.48, 0.28, 0.82, 0.62],
    [0.64, 0.96, 0.88, 0.20],
    [0.82, 0.96, 0.44, 0.08],
    [1.0, 0.78, 0.09, 0.08],
  ];
  for (let i = 0; i < stops.length - 1; i++) {
    const a = stops[i];
    const b = stops[i + 1];
    if (u >= a[0] && u <= b[0]) {
      const f = (u - a[0]) / Math.max(b[0] - a[0], 1e-6);
      return [a[1] + f * (b[1] - a[1]), a[2] + f * (b[2] - a[2]), a[3] + f * (b[3] - a[3])];
    }
  }
  return [0.78, 0.09, 0.08];
}

// Distinct sequential palette for surface IR adiabatic effectiveness (eta_IR in [0, 0.26])
function etaIrToRgb(eta: number, eMin: number, eMax: number): [number, number, number] {
  const u = Math.max(0, Math.min(1, (eta - eMin) / Math.max(eMax - eMin, 1e-6)));
  const stops: [number, number, number, number][] = [
    [0.0, 0.11, 0.16, 0.24],
    [0.35, 0.14, 0.42, 0.58],
    [0.65, 0.92, 0.62, 0.12],
    [1.0, 0.95, 0.22, 0.12],
  ];
  for (let i = 0; i < stops.length - 1; i++) {
    const a = stops[i];
    const b = stops[i + 1];
    if (u >= a[0] && u <= b[0]) {
      const f = (u - a[0]) / Math.max(b[0] - a[0], 1e-6);
      return [a[1] + f * (b[1] - a[1]), a[2] + f * (b[2] - a[2]), a[3] + f * (b[3] - a[3])];
    }
  }
  return [0.95, 0.22, 0.12];
}

/** Crisp 3D engineering arrow (cylinder shaft + cone head). */
function FlowArrow3D({
  start,
  direction,
  length,
  radius = 0.045,
  color = "#38bdf8",
  opacity = 0.9,
}: {
  start: [number, number, number];
  direction: [number, number, number];
  length: number;
  radius?: number;
  color?: string;
  opacity?: number;
}) {
  const { pos, quat, shaftLen, headLen } = useMemo(() => {
    const dir = new THREE.Vector3(...direction).normalize();
    const q = new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir);
    const hLen = Math.min(length * 0.34, 0.48);
    const sLen = Math.max(length - hLen, 0.1);
    return {
      pos: new THREE.Vector3(...start),
      quat: q,
      shaftLen: sLen,
      headLen: hLen,
    };
  }, [start, direction, length]);

  return (
    <group position={pos} quaternion={quat}>
      <mesh position={[0, shaftLen / 2, 0]}>
        <cylinderGeometry args={[radius, radius, shaftLen, 12]} />
        <meshStandardMaterial color={color} emissive={color} emissiveIntensity={0.28} transparent opacity={opacity} roughness={0.35} />
      </mesh>
      <mesh position={[0, shaftLen + headLen / 2, 0]}>
        <coneGeometry args={[radius * 2.4, headLen, 14]} />
        <meshStandardMaterial color={color} emissive={color} emissiveIntensity={0.35} transparent opacity={opacity} roughness={0.3} />
      </mesh>
    </group>
  );
}

/** Solid machined rectangular flat plate with three pierced elliptical cooling-hole openings,
 *  inclined cylindrical cooling passages, and upstream heated coolant supply plenum. */
function FilmCoolingRigAssembly({
  holeInclinationDeg,
  cutawayPlate,
  showFlowArrows,
  showLabels,
}: {
  holeInclinationDeg: number;
  cutawayPlate: boolean;
  showFlowArrows: boolean;
  showLabels: boolean;
}) {
  const alphaRad = (holeInclinationDeg * Math.PI) / 180;
  const sinA = Math.sin(alphaRad);
  const cosA = Math.cos(alphaRad);
  const holeMajor = (0.5 * HOLE_DIAMETER) / Math.max(sinA, 0.18); // ellipse semi-major along X
  const holeMinor = 0.5 * HOLE_DIAMETER;                           // semi-minor along Z
  const pipeLen = (PLATE_THICKNESS + 0.55) / Math.max(sinA, 0.18);
  const tubeRotZ = -(Math.PI / 2 - alphaRad);

  // Build extruded solid plate with three true pierced elliptical holes at (X/D=0, Z/D=-3,0,+3)
  const plateGeo = useMemo(() => {
    const shape = new THREE.Shape();
    // Shape uses sx = X/D + X_SHIFT, sy = -Z/D so rotateX(-pi/2) maps (sx, sy, sz) -> (sx, sz, -sy)
    const x0 = PLATE_X_MIN + X_SHIFT;
    const x1 = PLATE_X_MAX + X_SHIFT;
    const y0 = -PLATE_Z_MAX;
    const y1 = -PLATE_Z_MIN;
    shape.moveTo(x0, y0);
    shape.lineTo(x1, y0);
    shape.lineTo(x1, y1);
    shape.lineTo(x0, y1);
    shape.closePath();

    for (const zc of HOLE_Z_CENTERS) {
      const hole = new THREE.Path();
      hole.absellipse(X_SHIFT, -zc, holeMajor, holeMinor, 0, Math.PI * 2, true, 0);
      shape.holes.push(hole);
    }

    const g = new THREE.ExtrudeGeometry(shape, {
      depth: PLATE_THICKNESS,
      bevelEnabled: true,
      bevelThickness: 0.03,
      bevelSize: 0.03,
      bevelSegments: 2,
      curveSegments: 32,
    });
    g.computeVertexNormals();
    return g;
  }, [holeMajor, holeMinor]);

  // Flush elliptical collar rim rings marking the 3 exits on the Y/D = 0 surface
  const collarGeo = useMemo(() => {
    const s = new THREE.Shape();
    s.absellipse(0, 0, holeMajor + 0.08, holeMinor + 0.08, 0, Math.PI * 2, false, 0);
    const inner = new THREE.Path();
    inner.absellipse(0, 0, holeMajor, holeMinor, 0, Math.PI * 2, true, 0);
    s.holes.push(inner);
    return new THREE.ShapeGeometry(s, 36);
  }, [holeMajor, holeMinor]);

  useEffect(() => {
    return () => {
      plateGeo.dispose();
      collarGeo.dispose();
    };
  }, [plateGeo, collarGeo]);

  const plateTopClipPlane = useMemo(() => new THREE.Plane(new THREE.Vector3(0, -1, 0), 0.005), []);

  // Upstream plenum chamber coordinates (positioned beneath the lower mouths of all 3 inclined pipes)
  const lowerExitX = -pipeLen * cosA + X_SHIFT;
  const lowerExitY = -pipeLen * sinA;
  const plenumDepth = 1.55;
  const plenumLenX = 3.2;
  const plenumWidthZ = 8.4;
  const plenumCenterX = lowerExitX - 0.15;
  const plenumCenterY = -PLATE_THICKNESS - plenumDepth / 2 - 0.05;

  // Flush X/D scale tick positions along front edge (Z/D = +4.95)
  const xTicks = [-2, 0, 2, 4, 6, 8, 10];

  return (
    <group>
      {/* 1. Solid machined test plate with top aerodynamic surface at EXACT Y/D = 0 */}
      <mesh
        geometry={plateGeo}
        position={[0, -PLATE_THICKNESS, 0]}
        rotation={[-Math.PI / 2, 0, 0]}
        castShadow
        receiveShadow
      >
        <meshStandardMaterial
          color="#4b5b70"
          metalness={0.55}
          roughness={0.38}
          transparent={cutawayPlate}
          opacity={cutawayPlate ? 0.74 : 0.98}
          depthWrite={true}
        />
      </mesh>

      {/* Crisp dark side frame & subtle top surface grid (Y/D = 0.004) */}
      <gridHelper args={[15, 15, "#2b4d75", "#1c2d45"]} position={[(PLATE_X_MIN + PLATE_X_MAX) / 2 + X_SHIFT, 0.004, 0]} scale={[1, 1, 10 / 15]} />

      {/* 2. Laser-etched X/D = 0 injection datum line across entire plate width */}
      <mesh position={[X_SHIFT, 0.011, 0]}>
        <boxGeometry args={[0.06, 0.008, PLATE_Z_MAX - PLATE_Z_MIN]} />
        <meshBasicMaterial color="#38bdf8" />
      </mesh>

      {/* Ruler ticks along front plate border */}
      {xTicks.map((xt) => (
        <group key={xt} position={[xt + X_SHIFT, 0.012, PLATE_Z_MAX - 0.15]}>
          <mesh>
            <boxGeometry args={[xt === 0 ? 0.07 : 0.04, 0.008, xt === 0 ? 0.42 : 0.25]} />
            <meshBasicMaterial color={xt === 0 ? "#38bdf8" : "#94a3b8"} />
          </mesh>
          {showLabels && (
            <Html zIndexRange={[1, 5]} position={[0, 0.08, 0.42]} center style={{ pointerEvents: "none" }}>
              <div style={{ fontSize: 9.5, color: xt === 0 ? "#7dd3fc" : "#94a3b8", fontWeight: xt === 0 ? 700 : 500, whiteSpace: "nowrap", fontFamily: "ui-monospace, monospace" }}>
                {xt === 0 ? "X/D=0" : `${xt}`}
              </div>
            </Html>
          )}
        </group>
      ))}

      {/* 3. Three cylindrical inclined film-cooling passages (Z/D = -3, 0, +3) */}
      {HOLE_Z_CENTERS.map((zc, idx) => {
        const cx = X_SHIFT - (pipeLen / 2) * cosA;
        const cy = -(pipeLen / 2) * sinA;
        return (
          <group key={zc}>
            {/* Pierced surface collar ring */}
            <mesh position={[X_SHIFT, 0.013, zc]} rotation={[-Math.PI / 2, 0, 0]} geometry={collarGeo}>
              <meshStandardMaterial color="#f59e0b" emissive="#d97706" emissiveIntensity={0.28} metalness={0.6} roughness={0.3} side={THREE.DoubleSide} />
            </mesh>

            {/* Outer cylindrical bore wall (clipped razor-flush at Y/D = 0 aerodynamic surface) */}
            <mesh position={[cx, cy, zc]} rotation={[0, 0, tubeRotZ]} castShadow receiveShadow>
              <cylinderGeometry args={[HOLE_DIAMETER * 0.5, HOLE_DIAMETER * 0.5, pipeLen, 28, 1, true]} />
              <meshStandardMaterial
                color="#fb923c"
                metalness={0.45}
                roughness={0.32}
                transparent
                opacity={0.78}
                side={THREE.DoubleSide}
                clippingPlanes={[plateTopClipPlane]}
              />
            </mesh>

            {/* Inner translucent heated-coolant column glow (clipped razor-flush at Y/D = 0) */}
            <mesh position={[cx, cy, zc]} rotation={[0, 0, tubeRotZ]}>
              <cylinderGeometry args={[HOLE_DIAMETER * 0.34, HOLE_DIAMETER * 0.34, pipeLen * 0.98, 20]} />
              <meshStandardMaterial
                color="#f97316"
                emissive="#ea580c"
                emissiveIntensity={0.42}
                transparent
                opacity={0.42}
                depthWrite={false}
                clippingPlanes={[plateTopClipPlane]}
              />
            </mesh>

            {/* Hole spanwise label (fixed pixel size — never balloons when zooming) */}
            {showLabels && (
              <Html zIndexRange={[1, 5]} position={[X_SHIFT - 0.15, 0.32, zc]} center style={{ pointerEvents: "none" }}>
                <div style={{ fontSize: 9, color: "#fde68a", background: "rgba(15,23,42,0.82)", border: "1px solid #d97706", borderRadius: 4, padding: "1px 4px", whiteSpace: "nowrap" }}>
                  H{idx + 1} ({zc > 0 ? `+${zc}` : zc}D)
                </div>
              </Html>
            )}

            {/* Coolant injection direction arrows through each hole */}
            {showFlowArrows && (
              <>
                <FlowArrow3D
                  start={[X_SHIFT - 1.85 * cosA, -1.85 * sinA, zc]}
                  direction={[cosA, sinA, 0]}
                  length={1.65}
                  radius={0.045}
                  color="#fb923c"
                />
                <FlowArrow3D
                  start={[X_SHIFT + 0.08 * cosA, 0.08 * sinA + 0.04, zc]}
                  direction={[cosA, sinA * 0.85, 0]}
                  length={0.95}
                  radius={0.042}
                  color="#facc15"
                />
              </>
            )}
          </group>
        );
      })}

      {/* 4. Upstream heated coolant supply plenum box & inlet duct (schematic) */}
      <group>
        <mesh position={[plenumCenterX, plenumCenterY, 0]} receiveShadow>
          <boxGeometry args={[plenumLenX, plenumDepth, plenumWidthZ]} />
          <meshStandardMaterial
            color="#7c2d12"
            metalness={0.4}
            roughness={0.45}
            transparent
            opacity={cutawayPlate ? 0.36 : 0.78}
            depthWrite={!cutawayPlate}
          />
        </mesh>
        <lineSegments position={[plenumCenterX, plenumCenterY, 0]}>
          <edgesGeometry args={[new THREE.BoxGeometry(plenumLenX, plenumDepth, plenumWidthZ)]} />
          <lineBasicMaterial color="#fb923c" transparent opacity={0.6} />
        </lineSegments>
        {/* Upstream supply feed pipe entering back of plenum */}
        <mesh position={[plenumCenterX - plenumLenX / 2 - 0.65, plenumCenterY, 0]} rotation={[0, 0, Math.PI / 2]}>
          <cylinderGeometry args={[0.42, 0.42, 1.3, 24]} />
          <meshStandardMaterial color="#9a3412" metalness={0.65} roughness={0.35} transparent opacity={0.78} />
        </mesh>
        {showLabels && (
          <Html zIndexRange={[1, 5]} position={[plenumCenterX, Math.min(lowerExitY, plenumCenterY) - 0.65, 0]} center style={{ pointerEvents: "none" }}>
            <div style={{ fontSize: 9, color: "#fdba74", background: "rgba(15,23,42,0.85)", border: "1px solid #c2410c", borderRadius: 4, padding: "1px 5px", whiteSpace: "nowrap" }}>
              Plenum (T<sub>pl</sub>/T<sub>&infin;</sub>&asymp;1.15)
            </div>
          </Html>
        )}
      </group>

      {/* 5. Mainstream crossflow direction arrows hovering above the upstream plate */}
      {showFlowArrows && (
        <group>
          {[-3.0, 0.0, 3.0].map((zc) => (
            <FlowArrow3D
              key={`mf-${zc}`}
              start={[X_SHIFT - 2.9, 1.25, zc]}
              direction={[1, 0, 0]}
              length={1.85}
              radius={0.05}
              color="#38bdf8"
            />
          ))}
          <FlowArrow3D
            start={[X_SHIFT - 2.9, 2.55, 0.0]}
            direction={[1, 0, 0]}
            length={2.2}
            radius={0.055}
            color="#7dd3fc"
          />
          {showLabels && (
            <Html zIndexRange={[1, 5]} position={[X_SHIFT - 1.8, 3.05, 0]} center style={{ pointerEvents: "none" }}>
              <div style={{ fontSize: 9.5, color: "#bae6fd", background: "rgba(15,23,42,0.85)", border: "1px solid #0284c7", borderRadius: 4, padding: "2px 6px", whiteSpace: "nowrap" }}>
                U<sub>&infin;</sub> Mainstream &rarr;
              </div>
            </Html>
          )}
        </group>
      )}

      {/* 6. Right-Handed Engineering RGB Coordinate Triad (+X/D, +Y/D, +Z/D) anchored on plate corner */}
      <group position={[PLATE_X_MIN + X_SHIFT + 0.55, 0.06, PLATE_Z_MAX - 1.35]}>
        <FlowArrow3D start={[0, 0, 0]} direction={[1, 0, 0]} length={1.25} radius={0.032} color="#ef4444" />
        <FlowArrow3D start={[0, 0, 0]} direction={[0, 1, 0]} length={1.25} radius={0.032} color="#22c55e" />
        <FlowArrow3D start={[0, 0, 0]} direction={[0, 0, 1]} length={1.15} radius={0.032} color="#3b82f6" />
        {showLabels && (
          <>
            <Html zIndexRange={[1, 5]} position={[1.55, 0.05, 0]} center style={{ pointerEvents: "none" }}>
              <span style={{ fontSize: 9.5, color: "#fca5a5", fontWeight: 700, fontFamily: "ui-monospace, monospace" }}>+X</span>
            </Html>
            <Html zIndexRange={[1, 5]} position={[0, 1.55, 0]} center style={{ pointerEvents: "none" }}>
              <span style={{ fontSize: 9.5, color: "#86efac", fontWeight: 700, fontFamily: "ui-monospace, monospace" }}>+Y</span>
            </Html>
            <Html zIndexRange={[1, 5]} position={[0, 0.05, 1.45]} center style={{ pointerEvents: "none" }}>
              <span style={{ fontSize: 9.5, color: "#93c5fd", fontWeight: 700, fontFamily: "ui-monospace, monospace" }}>+Z</span>
            </Html>
          </>
        )}
      </group>

      {/* X/D = 0 datum badge anchored cleanly at far back edge */}
      {showLabels && (
        <Html zIndexRange={[1, 5]} position={[X_SHIFT, 0.25, -PLATE_Z_MAX - 0.15]} center style={{ pointerEvents: "none" }}>
          <div style={{ fontSize: 9, color: "#bae6fd", background: "rgba(15,23,42,0.85)", border: "1px solid #0284c7", borderRadius: 4, padding: "1px 5px", whiteSpace: "nowrap" }}>
            X/D = 0
          </div>
        </Html>
      )}
    </group>
  );
}

/** Real NASA IR_data.zip flat-plate surface film-cooling effectiveness eta_IR footprint. */
function IRWallFootprintMesh({ grid }: { grid: Stage3IRWallFootprint }) {
  const geo = useMemo(() => {
    const { nx, nz, x_range_D, z_range_D, values, eta_p99 } = grid;
    const positions = new Float32Array(nx * nz * 3);
    const colors = new Float32Array(nx * nz * 3);
    const indices: number[] = [];

    const dx = (x_range_D[1] - x_range_D[0]) / Math.max(nx - 1, 1);
    const dz = (z_range_D[1] - z_range_D[0]) / Math.max(nz - 1, 1);
    const eLo = 0.02;
    const eHi = Math.max(eta_p99, 0.18);

    for (let ix = 0; ix < nx; ix++) {
      for (let iz = 0; iz < nz; iz++) {
        const k = ix * nz + iz;
        positions[k * 3] = x_range_D[0] + ix * dx + X_SHIFT;
        positions[k * 3 + 1] = 0.015;
        positions[k * 3 + 2] = z_range_D[0] + iz * dz;
        const v = values[k];
        const rgb = v === null ? [0.12, 0.16, 0.24] : etaIrToRgb(v, eLo, eHi);
        colors[k * 3] = rgb[0];
        colors[k * 3 + 1] = rgb[1];
        colors[k * 3 + 2] = rgb[2];
      }
    }
    for (let ix = 0; ix < nx - 1; ix++) {
      for (let iz = 0; iz < nz - 1; iz++) {
        const a = ix * nz + iz;
        const b = (ix + 1) * nz + iz;
        const c = (ix + 1) * nz + (iz + 1);
        const d = ix * nz + (iz + 1);
        if (values[a] === null || values[b] === null || values[c] === null || values[d] === null) continue;
        indices.push(a, b, c, a, c, d);
      }
    }

    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(positions, 3));
    g.setAttribute("color", new THREE.BufferAttribute(colors, 3));
    g.setIndex(indices);
    g.computeVertexNormals();
    return g;
  }, [grid]);

  useEffect(() => () => geo.dispose(), [geo]);

  return (
    <mesh geometry={geo} receiveShadow>
      <meshStandardMaterial vertexColors side={THREE.DoubleSide} roughness={0.65} metalness={0.1} transparent opacity={0.86} />
    </mesh>
  );
}

/** Strictly non-extrapolating 2D Delaunay linear-interpolated measured plane slice. */
function MeasuredPlaneSliceMesh({ slice, showLabels }: { slice: Stage3SensorSlice; showLabels: boolean }) {
  const geo = useMemo(() => {
    const n = slice.vertex_count;
    const positions = new Float32Array(n * 3);
    const colors = new Float32Array(n * 3);
    for (let i = 0; i < n; i++) {
      positions[i * 3] = slice.positions[i * 3] + X_SHIFT;
      positions[i * 3 + 1] = slice.positions[i * 3 + 1];
      positions[i * 3 + 2] = slice.positions[i * 3 + 2];
      const rgb = thetaToRgb(slice.theta[i], -0.02, 0.92);
      colors[i * 3] = rgb[0];
      colors[i * 3 + 1] = rgb[1];
      colors[i * 3 + 2] = rgb[2];
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(positions, 3));
    g.setAttribute("color", new THREE.BufferAttribute(colors, 3));
    g.setIndex(slice.indices);
    g.computeVertexNormals();
    return g;
  }, [slice]);

  useEffect(() => () => geo.dispose(), [geo]);

  return (
    <group>
      <mesh geometry={geo}>
        <meshBasicMaterial vertexColors transparent opacity={0.58} side={THREE.DoubleSide} depthWrite={false} />
      </mesh>
      <mesh geometry={geo}>
        <meshBasicMaterial color="#e2e8f0" wireframe transparent opacity={0.08} depthWrite={false} />
      </mesh>
      {showLabels && slice.kind === "xplane" && (
        <Html zIndexRange={[1, 5]} position={[slice.plane_value_D + X_SHIFT, 3.2, -1.9]} center style={{ pointerEvents: "none" }}>
          <div style={{ fontSize: 9, color: "#e2e8f0", background: "rgba(15,23,42,0.8)", border: "1px solid #475569", borderRadius: 4, padding: "1px 4px", whiteSpace: "nowrap" }}>
            X={slice.plane_value_D.toFixed(0)}D
          </div>
        </Html>
      )}
    </group>
  );
}

/** Real NASA Anemometry measured observation points aligned exactly to the plate datum Y/D = 0. */
function SensorPointCloud({
  data,
  colorBy,
  highlightOutliers,
  pointSize,
  onSelectPoint,
}: {
  data: Stage3SensorPointsResponse;
  colorBy: "theta" | "br" | "outlier";
  highlightOutliers: boolean;
  pointSize: number;
  onSelectPoint: (pt: SelectedSensorPoint) => void;
}) {
  const pointsRef = useRef<THREE.Points>(null);

  const geo = useMemo(() => {
    const n = data.returned_count;
    const positions = new Float32Array(n * 3);
    const colors = new Float32Array(n * 3);
    const tClampLo = Math.max(data.bounds.theta[0], -0.05);
    const tClampHi = Math.min(data.bounds.theta[1], 0.95);

    for (let i = 0; i < n; i++) {
      positions[i * 3] = data.X_piv[i] + X_SHIFT;
      positions[i * 3 + 1] = data.Y_piv[i];
      positions[i * 3 + 2] = data.Z_piv[i];

      const isOut = data.is_theta_outlier[i];
      let rgb: [number, number, number];
      if (highlightOutliers && isOut) {
        rgb = [0.98, 0.25, 0.72];
      } else if (colorBy === "br") {
        rgb = data.BR[i] === 2 ? [0.98, 0.56, 0.12] : [0.22, 0.74, 0.98];
      } else if (colorBy === "outlier") {
        rgb = isOut ? [0.98, 0.25, 0.72] : [0.24, 0.68, 0.78];
      } else {
        rgb = thetaToRgb(data.theta[i], tClampLo, tClampHi);
      }
      colors[i * 3] = rgb[0];
      colors[i * 3 + 1] = rgb[1];
      colors[i * 3 + 2] = rgb[2];
    }

    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(positions, 3));
    g.setAttribute("color", new THREE.BufferAttribute(colors, 3));
    return g;
  }, [data, colorBy, highlightOutliers]);

  useEffect(() => () => geo.dispose(), [geo]);

  const handleClick = (e: any) => {
    e.stopPropagation();
    const idx = typeof e.index === "number" ? e.index : -1;
    if (idx < 0 || idx >= data.returned_count) return;
    onSelectPoint({
      index: idx,
      X_piv: data.X_piv[idx],
      Y_piv: data.Y_piv[idx],
      Z_piv: data.Z_piv[idx],
      BR: data.BR[idx],
      theta: data.theta[idx],
      source_kind: data.source_kind[idx],
      source_file: data.source_file?.[idx] || "Anemometry_data.zip",
      wire_offset_D: data.wire_offset_D?.[idx] ?? 0,
      is_theta_outlier: data.is_theta_outlier[idx],
    });
  };

  return (
    <points ref={pointsRef} geometry={geo} onClick={handleClick}>
      <pointsMaterial vertexColors size={pointSize} sizeAttenuation transparent opacity={0.96} />
    </points>
  );
}

function RigCameraController({ resetSignal }: { resetSignal: number }) {
  const ref = useRef<OrbitControlsImpl>(null);
  const animating = useRef(false);
  const targetPos = useRef(new THREE.Vector3(-11.4, 8.8, 20.4));
  const targetLook = useRef(new THREE.Vector3(-1.3, 0.2, 0.0));

  useEffect(() => {
    if (resetSignal > 0) animating.current = true;
  }, [resetSignal]);

  useFrame(({ camera }) => {
    if (!animating.current || !ref.current) return;
    camera.position.lerp(targetPos.current, 0.1);
    ref.current.target.lerp(targetLook.current, 0.1);
    ref.current.update();
    if (camera.position.distanceTo(targetPos.current) < 0.08) animating.current = false;
  });

  return (
    <OrbitControls
      ref={ref}
      target={[-1.3, 0.2, 0.0]}
      enableDamping
      dampingFactor={0.07}
      minDistance={3.0}
      maxDistance={36}
      onStart={() => { animating.current = false; }}
    />
  );
}

export function FlatPlateSensorScene({
  data,
  slicesData,
  loading,
  error,
  colorBy,
  planeFilter,
  highlightOutliers,
  pointSize,
  showSlices,
  showIrFootprint,
  showFlowArrows,
  showLabels,
  cutawayPlate,
  holeInclinationDeg,
  selectedPoint,
  resetSignal,
  onSelectPoint,
}: FlatPlateSensorSceneProps) {
  if (loading && !data) {
    return (
      <div className="assembly-loading">
        Loading real NASA flat-plate film-cooling rig &amp; Anemometry observations…
      </div>
    );
  }
  if (error || !data) {
    return (
      <div className="assembly-loading" style={{ flexDirection: "column", gap: 8, padding: 24, textAlign: "center" }}>
        <div style={{ color: "#fca5a5", fontWeight: 600 }}>
          Real NASA flat-plate sensor coordinates unavailable: {error || "No data loaded"}
        </div>
        <div style={{ color: "#94a3b8", fontSize: 12.5, maxWidth: 520 }}>
          No synthetic sensor coordinates are generated when <code>Anemometry_data.zip</code> is absent on the backend.
        </div>
      </div>
    );
  }

  return (
    <div className="assembly-canvas-wrap">
      <Canvas
        shadows
        dpr={[1, 2]}
        camera={{ position: [-11.4, 8.8, 20.4], fov: 36, near: 0.1, far: 120 }}
        gl={{ antialias: true, localClippingEnabled: true, toneMapping: THREE.ACESFilmicToneMapping, toneMappingExposure: 1.12, preserveDrawingBuffer: true }}
      >
        <color attach="background" args={["#060b14"]} />
        <fog attach="fog" args={["#060b14", 30, 62]} />

        <Environment resolution={256} frames={1}>
          <Lightformer form="rect" intensity={2.0} position={[0, 12, 8]} scale={[24, 10, 1]} rotation={[Math.PI / 2.5, 0, 0]} color="#e2e8f0" />
          <Lightformer form="rect" intensity={1.3} position={[-12, 6, 8]} scale={[14, 8, 1]} rotation={[0, Math.PI / 3, 0]} color="#93c5fd" />
          <Lightformer form="rect" intensity={1.0} position={[12, 4, -8]} scale={[14, 8, 1]} rotation={[0, -Math.PI / 1.5, 0]} color="#fed7aa" />
        </Environment>

        <ambientLight intensity={0.42} />
        <directionalLight position={[10, 16, 12]} intensity={1.8} castShadow color="#f8fafc" />
        <directionalLight position={[-12, 7, -8]} intensity={0.9} color="#7dd3fc" />

        {/* Subtle wind-tunnel floor reference beneath the plenum */}
        <gridHelper args={[32, 32, "#17253a", "#0d1624"]} position={[0, -3.45, 0]} />

        {/* 1. Physical NASA 3-hole flat-plate test rig */}
        <FilmCoolingRigAssembly
          holeInclinationDeg={holeInclinationDeg}
          cutawayPlate={cutawayPlate}
          showFlowArrows={showFlowArrows}
          showLabels={showLabels}
        />

        {/* 2. Optional real IR_data.zip wall film-cooling effectiveness footprint */}
        {showIrFootprint && slicesData?.ir_wall_footprint && (
          <IRWallFootprintMesh grid={slicesData.ir_wall_footprint} />
        )}

        {/* 3. Optional strictly non-extrapolating 2D Delaunay planar theta slices */}
        {showSlices && slicesData?.slices && (
          <group>
            {slicesData.slices
              .filter((sl) => planeFilter === "all" || (planeFilter === "centerline" ? sl.kind === "centerline" : sl.kind === "xplane"))
              .map((sl) => (
                <MeasuredPlaneSliceMesh key={sl.name} slice={sl} showLabels={showLabels} />
              ))}
          </group>
        )}

        {/* 4. Preserved real NASA Anemometry measured observation points */}
        <SensorPointCloud
          data={data}
          colorBy={colorBy}
          highlightOutliers={highlightOutliers}
          pointSize={pointSize}
          onSelectPoint={onSelectPoint}
        />

        {/* 5. Highlight ring around the currently inspected sensor measurement */}
        {selectedPoint && (
          <mesh position={[selectedPoint.X_piv + X_SHIFT, selectedPoint.Y_piv, selectedPoint.Z_piv]}>
            <sphereGeometry args={[Math.max(pointSize * 1.15, 0.14), 16, 16]} />
            <meshBasicMaterial color="#ffffff" wireframe transparent opacity={0.9} />
          </mesh>
        )}

        <RigCameraController resetSignal={resetSignal} />
      </Canvas>
    </div>
  );
}
