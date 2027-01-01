import { useEffect, useMemo, useRef } from "react";
import { Canvas, useFrame } from "@react-three/fiber";
import { Html, OrbitControls } from "@react-three/drei";
import type { OrbitControls as OrbitControlsImpl } from "three-stdlib";
import * as THREE from "three";
import type { AssemblyRowData } from "../types/aerotwin";

export interface CooledBladeSceneProps {
  rowName: string;
  rowData: AssemblyRowData | null;
  shellOpacity: number;
  showSerpentine: boolean;
  showShowerhead: boolean;
  showPsFilmHoles: boolean;
  showSsFilmHoles: boolean;
  showPinFins: boolean;
  showRibs: boolean;
  showCoolantFlow: boolean;
  showHeatPickup: boolean;
  showLabels: boolean;
  resetSignal: number;
}

interface AirfoilSlice {
  v: number;
  t: number; // normalized span [0..1]
  uMin: number;
  uMax: number;
  chord: number;
  sampleAt: (xi: number) => {
    u: number;
    wMid: number;
    wLower: number;
    wUpper: number;
    halfThick: number;
    tangent: THREE.Vector2; // (du, dw) unit vector along camber toward TE
    nUpper: THREE.Vector2;  // outward normal on upper (wUpper) wall
    nLower: THREE.Vector2;  // outward normal on lower (wLower) wall
  };
}

interface CylinderSpec {
  pos: THREE.Vector3;
  dir: THREE.Vector3;
  length: number;
  radius: number;
  color: string;
}

interface RibSpec {
  pos: THREE.Vector3;
  axis: THREE.Vector3;
  radius: number;
  tubeRadius: number;
}

interface FilmHoleSpec {
  borePos: THREE.Vector3;
  boreDir: THREE.Vector3;
  boreLen: number;
  boreRadius: number;
  exitPos: THREE.Vector3;
  color: string;
}

function heatPickupColor(t: number): THREE.Color {
  // Cold root coolant (blue) -> mid-pass (cyan/teal) -> heated exit (amber/orange)
  const u = Math.max(0, Math.min(1, t));
  const c = new THREE.Color();
  if (u < 0.35) {
    c.setRGB(0.08 + u * 0.14, 0.48 + u * 1.05, 0.99 - u * 0.10);
  } else if (u < 0.70) {
    const f = (u - 0.35) / 0.35;
    c.setRGB(0.13 + f * 0.30, 0.85 + f * 0.03, 0.95 - f * 0.52);
  } else {
    const f = (u - 0.70) / 0.30;
    c.setRGB(0.43 + f * 0.54, 0.88 - f * 0.35, 0.43 - f * 0.30);
  }
  return c;
}

/**
 * Least-squares quadratic fit y(t) = c0 + c1*t + c2*t^2.
 * Eliminates spanwise mesh discretization jitter while faithfully tracking
 * the real airfoil twist, lean, and bow from hub to tip.
 */
function fitQuadratic(ts: number[], ys: number[]): (t: number) => number {
  const n = ts.length;
  if (n < 3) {
    const avg = ys.reduce((a, b) => a + b, 0) / Math.max(1, n);
    return () => avg;
  }
  // Normal equations for 3x3 system A^T A c = A^T y
  const ata = [
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, 0],
  ];
  const aty = [0, 0, 0];
  for (let i = 0; i < n; i++) {
    const t = ts[i];
    const row = [1, t, t * t];
    for (let r = 0; r < 3; r++) {
      aty[r] += row[r] * ys[i];
      for (let c = 0; c < 3; c++) {
        ata[r][c] += row[r] * row[c];
      }
    }
  }
  // Gaussian elimination with partial pivoting
  const M = ata.map((row, i) => [...row, aty[i]]);
  for (let col = 0; col < 3; col++) {
    let pivot = col;
    for (let r = col + 1; r < 3; r++) {
      if (Math.abs(M[r][col]) > Math.abs(M[pivot][col])) pivot = r;
    }
    if (Math.abs(M[pivot][col]) < 1e-12) {
      const avg = ys.reduce((a, b) => a + b, 0) / n;
      return () => avg;
    }
    [M[col], M[pivot]] = [M[pivot], M[col]];
    const diag = M[col][col];
    for (let c = col; c < 4; c++) M[col][c] /= diag;
    for (let r = 0; r < 3; r++) {
      if (r === col) continue;
      const factor = M[r][col];
      for (let c = col; c < 4; c++) M[r][c] -= factor * M[col][c];
    }
  }
  const c0 = M[0][3];
  const c1 = M[1][3];
  const c2 = M[2][3];
  return (t: number) => c0 + c1 * t + c2 * t * t;
}

function extractAirfoilSlices(rowData: AssemblyRowData, nSlices = 14): {
  shellGeom: THREE.BufferGeometry;
  slices: AirfoilSlice[];
  vMin: number;
  vMax: number;
  span: number;
} {
  const nVerts = rowData.positions_mm.length / 3;
  const rawX = new Float64Array(nVerts);
  const rawR = new Float64Array(nVerts);
  const rawTh = new Float64Array(nVerts);

  let xSum = 0;
  let rSum = 0;
  let sinSum = 0;
  let cosSum = 0;
  for (let i = 0; i < nVerts; i++) {
    const x = rowData.positions_mm[3 * i];
    const y = rowData.positions_mm[3 * i + 1];
    const z = rowData.positions_mm[3 * i + 2];
    const r = Math.sqrt(y * y + z * z);
    const th = Math.atan2(y, z);
    rawX[i] = x;
    rawR[i] = r;
    rawTh[i] = th;
    xSum += x;
    rSum += r;
    sinSum += Math.sin(th);
    cosSum += Math.cos(th);
  }
  const xMean = xSum / nVerts;
  const rMean = rSum / nVerts;
  const thMean = Math.atan2(sinSum / nVerts, cosSum / nVerts);

  const pos = new Float32Array(nVerts * 3);
  const uArr = new Float64Array(nVerts);
  const vArr = new Float64Array(nVerts);
  const wArr = new Float64Array(nVerts);
  let vMin = Infinity;
  let vMax = -Infinity;
  for (let i = 0; i < nVerts; i++) {
    // Wrap-safe angular delta relative to blade mean azimuth
    let dTh = rawTh[i] - thMean;
    while (dTh > Math.PI) dTh -= 2 * Math.PI;
    while (dTh < -Math.PI) dTh += 2 * Math.PI;

    const u = rawX[i] - xMean;
    const v = rawR[i] - rMean;
    const w = rMean * dTh;
    uArr[i] = u;
    vArr[i] = v;
    wArr[i] = w;
    if (v < vMin) vMin = v;
    if (v > vMax) vMax = v;
    // Map (u axial, v span upright, w tangential) -> Three.js (X, Y, Z)
    pos[3 * i] = u;
    pos[3 * i + 1] = v;
    pos[3 * i + 2] = w;
  }

  const shellGeom = new THREE.BufferGeometry();
  shellGeom.setAttribute("position", new THREE.BufferAttribute(pos, 3));
  shellGeom.setIndex(rowData.indices);
  shellGeom.computeVertexNormals();

  const span = Math.max(vMax - vMin, 1e-3);
  const bandHalf = (span / nSlices) * 0.78;
  const slices: AirfoilSlice[] = [];

  for (let s = 0; s < nSlices; s++) {
    const vCenter = vMin + ((s + 0.5) / nSlices) * span;
    const pts: Array<{ u: number; w: number }> = [];
    let uMin = Infinity;
    let uMax = -Infinity;
    for (let i = 0; i < nVerts; i++) {
      if (Math.abs(vArr[i] - vCenter) <= bandHalf) {
        const u = uArr[i];
        const w = wArr[i];
        pts.push({ u, w });
        if (u < uMin) uMin = u;
        if (u > uMax) uMax = u;
      }
    }
    if (pts.length < 16) continue;
    const chord = Math.max(uMax - uMin, 1e-3);

    // Direct tangential wall envelope w(xi) — NEVER flips sign on cambered blades!
    const rawEnvelope = (xi: number): { u: number; wLower: number; wUpper: number } => {
      const target = Math.max(0.0, Math.min(1.0, xi));
      const u = uMin + target * chord;
      const ws: number[] = [];
      let win = 0.055;
      for (let attempt = 0; attempt < 4 && ws.length < 6; attempt++) {
        ws.length = 0;
        for (const p of pts) {
          const xn = (p.u - uMin) / chord;
          if (Math.abs(xn - target) <= win) ws.push(p.w);
        }
        win += 0.035;
      }
      if (ws.length === 0) {
        return { u, wLower: -0.5, wUpper: 0.5 };
      }
      ws.sort((a, b) => a - b);
      // Slight percentile guard against single isolated outlier vertex
      const loIdx = ws.length >= 12 ? 1 : 0;
      const hiIdx = ws.length >= 12 ? ws.length - 2 : ws.length - 1;
      const wLower = ws[loIdx];
      const wUpper = ws[hiIdx];
      return { u, wLower, wUpper: Math.max(wUpper, wLower + 0.35) };
    };

    const sampleAt = (xi: number) => {
      const env = rawEnvelope(xi);
      const wMid = 0.5 * (env.wLower + env.wUpper);
      const halfThick = Math.max(0.28, 0.5 * (env.wUpper - env.wLower));

      // Local camber tangent & wall outward normals by central difference
      const ePrev = rawEnvelope(Math.max(0.0, xi - 0.045));
      const eNext = rawEnvelope(Math.min(1.0, xi + 0.045));
      const mPrevW = 0.5 * (ePrev.wLower + ePrev.wUpper);
      const mNextW = 0.5 * (eNext.wLower + eNext.wUpper);
      const tangent = new THREE.Vector2(eNext.u - ePrev.u, mNextW - mPrevW);
      if (tangent.lengthSq() < 1e-8) tangent.set(1, 0);
      else tangent.normalize();

      // Upper wall normal points toward +w; lower wall normal points toward -w
      let nUpper = new THREE.Vector2(-tangent.y, tangent.x);
      if (nUpper.y < 0) nUpper.negate();
      const nLower = nUpper.clone().negate();

      return {
        u: env.u,
        wMid,
        wLower: env.wLower,
        wUpper: env.wUpper,
        halfThick,
        tangent,
        nUpper,
        nLower,
      };
    };

    slices.push({ v: vCenter, t: (vCenter - vMin) / span, uMin, uMax, chord, sampleAt });
  }

  return { shellGeom, slices, vMin, vMax, span };
}

function buildColoredTube(
  curve: THREE.CatmullRomCurve3,
  radius: number,
  tubularSegments: number,
  radialSegments: number,
  heatStart: number,
  heatEnd: number,
  showHeatPickup: boolean,
): THREE.BufferGeometry {
  const geom = new THREE.TubeGeometry(curve, tubularSegments, radius, radialSegments, false);
  const posAttr = geom.attributes.position;
  const colors = new Float32Array(posAttr.count * 3);
  const ringSize = radialSegments + 1;
  for (let i = 0; i <= tubularSegments; i++) {
    const f = i / tubularSegments;
    const col = showHeatPickup
      ? heatPickupColor(heatStart + f * (heatEnd - heatStart))
      : new THREE.Color("#22d3ee");
    for (let j = 0; j < ringSize; j++) {
      const idx = i * ringSize + j;
      if (idx < posAttr.count) {
        colors[3 * idx] = col.r;
        colors[3 * idx + 1] = col.g;
        colors[3 * idx + 2] = col.b;
      }
    }
  }
  geom.setAttribute("color", new THREE.BufferAttribute(colors, 3));
  return geom;
}

function OrientedCylinder({ spec, emissive }: { spec: CylinderSpec; emissive?: string }) {
  const quat = useMemo(() => {
    const q = new THREE.Quaternion();
    q.setFromUnitVectors(new THREE.Vector3(0, 1, 0), spec.dir.clone().normalize());
    return q;
  }, [spec.dir]);
  return (
    <mesh position={spec.pos} quaternion={quat}>
      <cylinderGeometry args={[spec.radius, spec.radius, spec.length, 10]} />
      <meshStandardMaterial
        color={spec.color}
        emissive={emissive ?? spec.color}
        emissiveIntensity={0.35}
        roughness={0.3}
        metalness={0.4}
      />
    </mesh>
  );
}

function RibRing({ spec }: { spec: RibSpec }) {
  const quat = useMemo(() => {
    const q = new THREE.Quaternion();
    q.setFromUnitVectors(new THREE.Vector3(0, 0, 1), spec.axis.clone().normalize());
    return q;
  }, [spec.axis]);
  return (
    <mesh position={spec.pos} quaternion={quat}>
      <torusGeometry args={[spec.radius, spec.tubeRadius, 8, 18]} />
      <meshStandardMaterial
        color="#e2e8f0"
        emissive="#64748b"
        emissiveIntensity={0.35}
        roughness={0.28}
        metalness={0.65}
      />
    </mesh>
  );
}

function FilmHole({ spec }: { spec: FilmHoleSpec }) {
  const quat = useMemo(() => {
    const q = new THREE.Quaternion();
    q.setFromUnitVectors(new THREE.Vector3(0, 1, 0), spec.boreDir.clone().normalize());
    return q;
  }, [spec.boreDir]);
  return (
    <group>
      {/* Drilled wall bore */}
      <mesh position={spec.borePos} quaternion={quat}>
        <cylinderGeometry args={[spec.boreRadius, spec.boreRadius, spec.boreLen, 10]} />
        <meshStandardMaterial
          color={spec.color}
          emissive={spec.color}
          emissiveIntensity={0.48}
          roughness={0.25}
          metalness={0.3}
        />
      </mesh>
      {/* Flush surface exit orifice ring */}
      <mesh position={spec.exitPos} quaternion={quat}>
        <cylinderGeometry args={[spec.boreRadius * 1.48, spec.boreRadius * 1.48, 0.24, 12]} />
        <meshBasicMaterial color={spec.color} transparent opacity={0.92} />
      </mesh>
    </group>
  );
}

function CoolantFlowPulses({
  curve,
  count,
  speed,
  heatStart,
  heatEnd,
  showHeatPickup,
}: {
  curve: THREE.CatmullRomCurve3;
  count: number;
  speed: number;
  heatStart: number;
  heatEnd: number;
  showHeatPickup: boolean;
}) {
  const meshRef = useRef<THREE.InstancedMesh | null>(null);
  const dummy = useMemo(() => new THREE.Object3D(), []);
  const colorTmp = useMemo(() => new THREE.Color(), []);

  useFrame(({ clock }) => {
    const inst = meshRef.current;
    if (!inst) return;
    const tBase = clock.getElapsedTime() * speed;
    for (let i = 0; i < count; i++) {
      const u = (tBase + i / count) % 1.0;
      const p = curve.getPointAt(u);
      dummy.position.copy(p);
      dummy.scale.setScalar(0.75);
      dummy.updateMatrix();
      inst.setMatrixAt(i, dummy.matrix);
      const col = showHeatPickup
        ? heatPickupColor(heatStart + u * (heatEnd - heatStart))
        : colorTmp.set("#bae6fd");
      inst.setColorAt(i, col);
    }
    inst.instanceMatrix.needsUpdate = true;
    if (inst.instanceColor) inst.instanceColor.needsUpdate = true;
  });

  return (
    <instancedMesh ref={meshRef} args={[undefined, undefined, count]}>
      <sphereGeometry args={[0.5, 10, 10]} />
      <meshBasicMaterial toneMapped={false} />
    </instancedMesh>
  );
}

function CooledBladeContent(props: Omit<CooledBladeSceneProps, "resetSignal">) {
  const built = useMemo(() => {
    if (!props.rowData) return null;
    const { shellGeom, slices, vMin, vMax, span } = extractAirfoilSlices(props.rowData, 14);
    if (slices.length < 6) return null;

    const midSlice = slices[Math.floor(slices.length / 2)];
    const rSerp = Math.max(0.78, Math.min(1.65, midSlice.sampleAt(0.36).halfThick * 0.44));
    const rLe = Math.max(0.62, Math.min(1.30, midSlice.sampleAt(0.09).halfThick * 0.42));

    // Fit smooth quadratic centerlines (u(t), w(t)) along span for each internal duct.
    // Zero zig-zag, tracks real blade twist & camber cleanly from hub to tip.
    const fitChannelCenter = (xi: number) => {
      const ts = slices.map((s) => s.t);
      const us = slices.map((s) => s.sampleAt(xi).u);
      const ws = slices.map((s) => s.sampleAt(xi).wMid);
      const uFit = fitQuadratic(ts, us);
      const wFit = fitQuadratic(ts, ws);
      return (t: number) => {
        const tc = Math.max(0.0, Math.min(1.0, t));
        return new THREE.Vector3(uFit(tc), vMin + tc * span, wFit(tc));
      };
    };

    const leFn = fitChannelCenter(0.095);
    const p1Fn = fitChannelCenter(0.27);
    const p2Fn = fitChannelCenter(0.47);
    const p3Fn = fitChannelCenter(0.66);

    // Build smooth leading-edge impingement feed channel (hub plenum -> 95% span)
    const lePts: THREE.Vector3[] = [];
    for (let i = 0; i <= 10; i++) {
      const t = 0.0 + (i / 10) * 0.94;
      lePts.push(leFn(t));
    }
    lePts.unshift(new THREE.Vector3(lePts[0].x, vMin - 2.4, lePts[0].z));
    const leCurve = new THREE.CatmullRomCurve3(lePts, false, "centripetal", 0.5);

    // Helper: smooth semicircular U-turn arc connecting two legs
    const makeTurnArc = (a: THREE.Vector3, b: THREE.Vector3, ySign: 1 | -1, steps = 5): THREE.Vector3[] => {
      const mid = new THREE.Vector3().addVectors(a, b).multiplyScalar(0.5);
      const halfSpan = a.distanceTo(b) * 0.5;
      const rx = (b.x - a.x) * 0.5;
      const rz = (b.z - a.z) * 0.5;
      const ry = Math.max(1.2, Math.min(3.4, halfSpan * 0.72));
      const pts: THREE.Vector3[] = [];
      for (let i = 1; i < steps; i++) {
        const ang = (Math.PI * i) / steps; // 0 -> pi
        const cosA = Math.cos(ang);
        const sinA = Math.sin(ang);
        pts.push(new THREE.Vector3(mid.x - rx * cosA, mid.y + ySign * ry * sinA, mid.z - rz * cosA));
      }
      return pts;
    };

    // Build smooth 3-pass serpentine duct:
    // Pass 1 (hub -> tip) -> Tip U-turn -> Pass 2 (tip -> hub) -> Hub U-turn -> Pass 3 (hub -> tip)
    const legSteps = 9;
    const tLow = 0.14;
    const tHigh = 0.85;
    const p1Pts: THREE.Vector3[] = [];
    for (let i = 0; i <= legSteps; i++) p1Pts.push(p1Fn(0.0 + (i / legSteps) * tHigh));
    const p2Pts: THREE.Vector3[] = [];
    for (let i = 0; i <= legSteps; i++) p2Pts.push(p2Fn(tHigh - (i / legSteps) * (tHigh - tLow)));
    const p3Pts: THREE.Vector3[] = [];
    for (let i = 0; i <= legSteps; i++) p3Pts.push(p3Fn(tLow + (i / legSteps) * (0.90 - tLow)));

    const tipTurnPts = makeTurnArc(p1Pts[p1Pts.length - 1], p2Pts[0], 1, 6);
    const hubTurnPts = makeTurnArc(p2Pts[p2Pts.length - 1], p3Pts[0], -1, 6);

    const serpPts = [
      new THREE.Vector3(p1Pts[0].x, vMin - 2.4, p1Pts[0].z),
      ...p1Pts,
      ...tipTurnPts,
      ...p2Pts,
      ...hubTurnPts,
      ...p3Pts,
    ];
    const serpCurve = new THREE.CatmullRomCurve3(serpPts, false, "centripetal", 0.5);

    // Turbulator trip ribs wrapping smoothly around each of the 3 serpentine legs
    const ribs: RibSpec[] = [];
    const ribFns = [p1Fn, p2Fn, p3Fn];
    const ribTs = [0.22, 0.34, 0.46, 0.58, 0.70, 0.80];
    for (const fn of ribFns) {
      for (const t of ribTs) {
        const p = fn(t);
        const tangent = fn(Math.min(1, t + 0.03)).sub(fn(Math.max(0, t - 0.03))).normalize();
        // Tilt rib axis slightly (~20 deg) like classic angled HPT trip strips
        const axis = tangent.clone().add(new THREE.Vector3(0.32, 0, 0.08)).normalize();
        ribs.push({ pos: p, axis, radius: rSerp * 1.03, tubeRadius: 0.14 });
      }
    }

    // Leading-edge showerhead cooling holes (3 staggered rows, flush bores)
    const showerhead: FilmHoleSpec[] = [];
    for (let sIdx = 1; sIdx < slices.length - 1; sIdx++) {
      const sl = slices[sIdx];
      const rows = [
        { xi: 0.012, side: "mid" as const, normalBias: 0.0 },
        { xi: 0.055, side: "upper" as const, normalBias: 0.55 },
        { xi: 0.055, side: "lower" as const, normalBias: -0.55 },
      ];
      for (let ri = 0; ri < rows.length; ri++) {
        if (ri > 0 && (sIdx + ri) % 2 === 1) continue;
        const row = rows[ri];
        const sv = sl.sampleAt(row.xi);
        const surfW = row.side === "mid" ? sv.wMid : row.side === "upper" ? sv.wUpper : sv.wLower;
        const out2 = sv.tangent
          .clone()
          .multiplyScalar(-1.0)
          .addScaledVector(sv.nUpper, row.normalBias)
          .normalize();
        const dir3 = new THREE.Vector3(out2.x, 0.24, out2.y).normalize();
        const surfPt = new THREE.Vector3(sv.u, sl.v, surfW);
        showerhead.push({
          borePos: surfPt.clone().addScaledVector(dir3, -0.35),
          boreDir: dir3,
          boreLen: 1.5,
          boreRadius: 0.26,
          exitPos: surfPt.clone().addScaledVector(dir3, 0.18),
          color: "#38bdf8",
        });
      }
    }

    // Pressure-side & suction-side film-cooling rows (flush wall bores angled ~30 deg downstream)
    const psHoles: FilmHoleSpec[] = [];
    const ssHoles: FilmHoleSpec[] = [];
    const psRows = [0.24, 0.45, 0.65];
    const ssRows = [0.22, 0.44];
    for (let sIdx = 1; sIdx < slices.length - 1; sIdx++) {
      const sl = slices[sIdx];
      for (let ri = 0; ri < psRows.length; ri++) {
        if (sIdx % 2 !== ri % 2) continue;
        const sv = sl.sampleAt(psRows[ri]);
        const dir2 = sv.tangent.clone().multiplyScalar(0.84).addScaledVector(sv.nLower, 0.54).normalize();
        const dir3 = new THREE.Vector3(dir2.x, 0.12, dir2.y).normalize();
        const surfPt = new THREE.Vector3(sv.u, sl.v, sv.wLower);
        psHoles.push({
          borePos: surfPt.clone().addScaledVector(dir3, -0.4),
          boreDir: dir3,
          boreLen: 1.75,
          boreRadius: 0.25,
          exitPos: surfPt.clone().addScaledVector(dir3, 0.18),
          color: ri === 2 ? "#34d399" : "#22d3ee",
        });
      }
      for (let ri = 0; ri < ssRows.length; ri++) {
        if ((sIdx + ri) % 2 !== 0) continue;
        const sv = sl.sampleAt(ssRows[ri]);
        const dir2 = sv.tangent.clone().multiplyScalar(0.84).addScaledVector(sv.nUpper, 0.54).normalize();
        const dir3 = new THREE.Vector3(dir2.x, 0.10, dir2.y).normalize();
        const surfPt = new THREE.Vector3(sv.u, sl.v, sv.wUpper);
        ssHoles.push({
          borePos: surfPt.clone().addScaledVector(dir3, -0.4),
          boreDir: dir3,
          boreLen: 1.7,
          boreRadius: 0.25,
          exitPos: surfPt.clone().addScaledVector(dir3, 0.18),
          color: "#67e8f9",
        });
      }
    }

    // Trailing-edge staggered pin-fin bank seated EXACTLY between wLower and wUpper
    const pinFins: CylinderSpec[] = [];
    const teSlots: FilmHoleSpec[] = [];
    for (let sIdx = 1; sIdx < slices.length - 1; sIdx++) {
      const sl = slices[sIdx];
      for (const xi of [0.77, 0.84, 0.90]) {
        if (xi === 0.84 && sIdx >= slices.length - 2) continue;
        const sv = sl.sampleAt(xi);
        const vUse = xi === 0.84 ? sl.v + 0.5 * (span / slices.length) : sl.v;
        const thickness = Math.max(0.6, sv.wUpper - sv.wLower - 0.18);
        pinFins.push({
          pos: new THREE.Vector3(sv.u, vUse, sv.wMid),
          dir: new THREE.Vector3(0, 0, 1), // spans cleanly wall-to-wall across tangential thickness
          length: thickness,
          radius: 0.34,
          color: "#fb923c",
        });
      }
      // Trailing-edge ejection slot right at TE
      const svTe = sl.sampleAt(0.985);
      const dirTe = new THREE.Vector3(svTe.tangent.x, 0, svTe.tangent.y).normalize();
      const tePt = new THREE.Vector3(svTe.u, sl.v, svTe.wMid);
      teSlots.push({
        borePos: tePt.clone().addScaledVector(dirTe, -0.3),
        boreDir: dirTe,
        boreLen: 1.65,
        boreRadius: 0.27,
        exitPos: tePt.clone().addScaledVector(dirTe, 0.45),
        color: "#f97316",
      });
    }

    // Root coolant supply plenum box aligned cleanly under LE + Pass 1 inlets
    const leIn = leFn(0);
    const p1In = p1Fn(0);
    const p3In = p3Fn(0);
    const plenumX = 0.5 * (leIn.x + p3In.x);
    const plenumZ = (leIn.z + p1In.z + p3In.z) / 3;
    const plenumPos = new THREE.Vector3(plenumX, vMin - 3.6, plenumZ);
    const plenumWidth = Math.max(12, Math.abs(p3In.x - leIn.x) + rSerp * 3.8);
    const floorY = vMin - 5.6;

    // Clean non-overlapping callout label positions
    const tipMid = tipTurnPts[Math.floor(tipTurnPts.length / 2)];
    const lblTip = tipMid.clone().add(new THREE.Vector3(0, 4.8, 0));
    const lblLe = leFn(0.68).add(new THREE.Vector3(-12.5, 0, 0));
    const lblSerp = p2Fn(0.28).add(new THREE.Vector3(-1.5, -1.0, 9.5));
    const lblTe = new THREE.Vector3(midSlice.uMax + 11.5, midSlice.v, midSlice.sampleAt(0.95).wMid);

    return {
      shellGeom,
      leCurve,
      serpCurve,
      rLe,
      rSerp,
      showerhead,
      psHoles,
      ssHoles,
      pinFins,
      teSlots,
      ribs,
      plenumPos,
      plenumWidth,
      floorY,
      lblLe,
      lblSerp,
      lblTe,
      lblTip,
      vMax,
    };
  }, [props.rowData]);

  const serpTubeGeom = useMemo(() => {
    if (!built) return null;
    return buildColoredTube(built.serpCurve, built.rSerp, 140, 14, 0.05, 0.90, props.showHeatPickup);
  }, [built, props.showHeatPickup]);

  const leTubeGeom = useMemo(() => {
    if (!built) return null;
    return buildColoredTube(built.leCurve, built.rLe, 42, 12, 0.0, 0.25, props.showHeatPickup);
  }, [built, props.showHeatPickup]);

  useEffect(() => {
    return () => {
      built?.shellGeom.dispose();
      serpTubeGeom?.dispose();
      leTubeGeom?.dispose();
    };
  }, [built, serpTubeGeom, leTubeGeom]);

  if (!built) return null;

  return (
    <group>
      {/* Real NASA outer airfoil shell rendered translucent / cutaway */}
      {props.shellOpacity > 0.01 && (
        <mesh geometry={built.shellGeom}>
          <meshStandardMaterial
            color="#94a3b8"
            metalness={0.58}
            roughness={0.30}
            transparent
            opacity={props.shellOpacity}
            depthWrite={props.shellOpacity > 0.72}
            side={THREE.DoubleSide}
          />
        </mesh>
      )}
      <mesh geometry={built.shellGeom}>
        <meshBasicMaterial color="#475569" wireframe transparent opacity={0.13} />
      </mesh>

      {/* Hub Coolant Supply Plenum */}
      <mesh position={built.plenumPos}>
        <boxGeometry args={[built.plenumWidth, 3.6, built.rSerp * 4.4]} />
        <meshStandardMaterial color="#0369a1" metalness={0.45} roughness={0.38} transparent opacity={0.78} />
      </mesh>

      {/* 3-Pass Serpentine Channels + LE Impingement Feed */}
      {props.showSerpentine && serpTubeGeom && leTubeGeom && (
        <>
          <mesh geometry={serpTubeGeom}>
            <meshStandardMaterial vertexColors roughness={0.28} metalness={0.18} transparent opacity={0.86} />
          </mesh>
          <mesh geometry={leTubeGeom}>
            <meshStandardMaterial vertexColors roughness={0.28} metalness={0.18} transparent opacity={0.88} />
          </mesh>
        </>
      )}

      {/* Angled Turbulator Trip Ribs wrapped cleanly around the serpentine legs */}
      {props.showRibs && props.showSerpentine && built.ribs.map((spec, i) => <RibRing key={`rb-${i}`} spec={spec} />)}

      {/* Animated Coolant Flow Particles */}
      {props.showCoolantFlow && props.showSerpentine && (
        <>
          <CoolantFlowPulses
            curve={built.serpCurve}
            count={24}
            speed={0.085}
            heatStart={0.05}
            heatEnd={0.95}
            showHeatPickup={props.showHeatPickup}
          />
          <CoolantFlowPulses
            curve={built.leCurve}
            count={8}
            speed={0.15}
            heatStart={0.0}
            heatEnd={0.28}
            showHeatPickup={props.showHeatPickup}
          />
        </>
      )}

      {/* Leading-Edge Showerhead Holes */}
      {props.showShowerhead && built.showerhead.map((spec, i) => <FilmHole key={`sh-${i}`} spec={spec} />)}

      {/* Pressure-Side Film-Cooling Holes */}
      {props.showPsFilmHoles && built.psHoles.map((spec, i) => <FilmHole key={`ps-${i}`} spec={spec} />)}

      {/* Suction-Side Film-Cooling Holes */}
      {props.showSsFilmHoles && built.ssHoles.map((spec, i) => <FilmHole key={`ss-${i}`} spec={spec} />)}

      {/* Trailing-Edge Pin-Fin Bank & Ejection Slots */}
      {props.showPinFins && (
        <>
          {built.pinFins.map((spec, i) => (
            <OrientedCylinder key={`pf-${i}`} spec={spec} emissive="#c2410c" />
          ))}
          {built.teSlots.map((spec, i) => (
            <FilmHole key={`te-${i}`} spec={spec} />
          ))}
        </>
      )}

      {/* Clean Floor Reference Grid anchored cleanly below plenum */}
      <gridHelper args={[120, 12, "#1e3a5f", "#132038"]} position={[0, built.floorY, 0]} />

      {/* Clean Fixed-Size Engineering Callout Labels */}
      {props.showLabels && (
        <>
          <Html position={built.lblLe} center>
            <div style={labelStyle("#38bdf8")}>LE Showerhead (3 rows)</div>
          </Html>
          <Html position={built.lblSerp} center>
            <div style={labelStyle("#22d3ee")}>3-Pass Serpentine + Ribs</div>
          </Html>
          <Html position={built.lblTe} center>
            <div style={labelStyle("#fb923c")}>TE Pin Fins &amp; Slots</div>
          </Html>
          <Html position={built.lblTip} center>
            <div style={labelStyle("#93c5fd")}>Tip U-Turn</div>
          </Html>
          <Html position={built.plenumPos.clone().add(new THREE.Vector3(0, -3.5, 0))} center>
            <div style={labelStyle("#0ea5e9")}>Root Coolant Inlet</div>
          </Html>
        </>
      )}
    </group>
  );
}

function labelStyle(borderColor: string): React.CSSProperties {
  return {
    background: "rgba(9, 15, 28, 0.88)",
    color: "#f1f5f9",
    border: `1px solid ${borderColor}`,
    borderRadius: 5,
    padding: "2px 6px",
    fontSize: 10,
    fontWeight: 600,
    whiteSpace: "nowrap",
    pointerEvents: "none",
  };
}

function ControlsReset({ resetSignal }: { resetSignal: number }) {
  const ref = useRef<OrbitControlsImpl | null>(null);
  useEffect(() => {
    if (ref.current) {
      ref.current.object.position.set(16, 10, 128);
      ref.current.target.set(0, -1, 0);
      ref.current.update();
    }
  }, [resetSignal]);
  return <OrbitControls ref={ref} enableDamping dampingFactor={0.08} />;
}

export function CooledBladeSchematicScene(props: CooledBladeSceneProps) {
  return (
    <div style={{ width: "100%", height: "100%", position: "relative" }}>
      <Canvas camera={{ position: [16, 10, 128], fov: 36, near: 0.5, far: 1000 }}>
        <color attach="background" args={["#070d19"]} />
        <ambientLight intensity={0.62} />
        <directionalLight position={[55, 75, 65]} intensity={1.25} />
        <directionalLight position={[-60, -25, -45]} intensity={0.55} />
        <CooledBladeContent
          rowName={props.rowName}
          rowData={props.rowData}
          shellOpacity={props.shellOpacity}
          showSerpentine={props.showSerpentine}
          showShowerhead={props.showShowerhead}
          showPsFilmHoles={props.showPsFilmHoles}
          showSsFilmHoles={props.showSsFilmHoles}
          showPinFins={props.showPinFins}
          showRibs={props.showRibs}
          showCoolantFlow={props.showCoolantFlow}
          showHeatPickup={props.showHeatPickup}
          showLabels={props.showLabels}
        />
        <ControlsReset resetSignal={props.resetSignal} />
      </Canvas>
    </div>
  );
}
