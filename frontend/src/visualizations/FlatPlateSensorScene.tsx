import { useEffect, useMemo, useRef } from "react";
import { Canvas } from "@react-three/fiber";
import { Html, OrbitControls } from "@react-three/drei";
import * as THREE from "three";
import type { Stage3SensorPointsResponse } from "../types/aerotwin";

export interface SelectedSensorPoint {
  index: number;
  X_piv: number;
  Y_piv: number;
  Z_piv: number;
  BR: number;
  theta: number;
  source_kind: string;
  is_theta_outlier: boolean;
}

interface FlatPlateSensorSceneProps {
  data: Stage3SensorPointsResponse | null;
  loading: boolean;
  error: string | null;
  colorBy: "theta" | "br" | "outlier";
  highlightOutliers: boolean;
  pointSize: number;
  onSelectPoint: (pt: SelectedSensorPoint) => void;
}

function thetaToRgb(t: number, tMin: number, tMax: number): [number, number, number] {
  const u = Math.max(0, Math.min(1, (t - tMin) / Math.max(tMax - tMin, 1e-6)));
  const stops: [number, number, number, number][] = [
    [0.0, 0.08, 0.22, 0.72],
    [0.25, 0.10, 0.62, 0.88],
    [0.5, 0.94, 0.88, 0.22],
    [0.75, 0.96, 0.45, 0.08],
    [1.0, 0.82, 0.10, 0.10],
  ];
  for (let i = 0; i < stops.length - 1; i++) {
    const a = stops[i];
    const b = stops[i + 1];
    if (u >= a[0] && u <= b[0]) {
      const f = (u - a[0]) / Math.max(b[0] - a[0], 1e-6);
      return [a[1] + f * (b[1] - a[1]), a[2] + f * (b[2] - a[2]), a[3] + f * (b[3] - a[3])];
    }
  }
  return [0.82, 0.1, 0.1];
}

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
    const [tLo, tHi] = data.bounds.theta;
    const tClampLo = Math.max(tLo, -0.05);
    const tClampHi = Math.min(tHi, 1.0);

    for (let i = 0; i < n; i++) {
      // Center X_piv around x=4.5 so the flat-plate measurement cloud frames cleanly
      positions[i * 3] = data.X_piv[i] - 4.5;
      positions[i * 3 + 1] = data.Y_piv[i];
      positions[i * 3 + 2] = data.Z_piv[i];

      const isOut = data.is_theta_outlier[i];
      let rgb: [number, number, number];
      if (highlightOutliers && isOut) {
        rgb = [0.98, 0.25, 0.72]; // vivid magenta for flagged MAD outliers
      } else if (colorBy === "br") {
        rgb = data.BR[i] === 2 ? [0.98, 0.56, 0.12] : [0.22, 0.74, 0.98];
      } else if (colorBy === "outlier") {
        rgb = isOut ? [0.98, 0.25, 0.72] : [0.25, 0.65, 0.75];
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
      is_theta_outlier: data.is_theta_outlier[idx],
    });
  };

  return (
    <points ref={pointsRef} geometry={geo} onClick={handleClick}>
      <pointsMaterial
        vertexColors
        size={pointSize}
        sizeAttenuation
        transparent
        opacity={0.92}
      />
    </points>
  );
}

export function FlatPlateSensorScene({
  data,
  loading,
  error,
  colorBy,
  highlightOutliers,
  pointSize,
  onSelectPoint,
}: FlatPlateSensorSceneProps) {
  if (loading && !data) {
    return (
      <div className="assembly-loading">
        Loading real NASA flat-plate Anemometry coordinates (Anemometry_data.zip)…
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
        dpr={[1, 2]}
        camera={{ position: [5.5, 4.8, 9.2], fov: 40, near: 0.1, far: 100 }}
        gl={{ antialias: true }}
      >
        <color attach="background" args={["#060911"]} />
        <ambientLight intensity={0.7} />
        <directionalLight position={[8, 12, 8]} intensity={0.9} />

        {/* Flat-plate reference floor at Y/D = 0 (dimensionless coordinates shifted by X-4.5) */}
        <mesh rotation={[-Math.PI / 2, 0, 0]} position={[0, 0, 0]}>
          <planeGeometry args={[14, 5.2]} />
          <meshStandardMaterial color="#0f172a" roughness={0.85} metalness={0.2} side={THREE.DoubleSide} />
        </mesh>
        <gridHelper args={[14, 14, "#1e3a5f", "#111c30"]} position={[0, 0.005, 0]} />

        {/* Schematic reference axes at flat-plate film-cooling hole line (X/D = 0 -> scene x = -4.5) */}
        <mesh position={[-4.5, 0.02, 0]} rotation={[-Math.PI / 2, 0, 0]}>
          <ringGeometry args={[0.18, 0.34, 24]} />
          <meshBasicMaterial color="#38bdf8" side={THREE.DoubleSide} />
        </mesh>
        <Html position={[-4.5, 0.55, 0]} center distanceFactor={14} style={{ pointerEvents: "none" }}>
          <div className="callout-badge" style={{ borderColor: "#38bdf8", padding: "2px 6px" }}>
            <div className="callout-meta" style={{ color: "#bae6fd" }}>X/D = 0 (Jet Injection)</div>
          </div>
        </Html>
        <Html position={[5.6, 0.45, 0]} center distanceFactor={14} style={{ pointerEvents: "none" }}>
          <div className="callout-badge" style={{ borderColor: "#475569", padding: "2px 6px" }}>
            <div className="callout-meta">X/D Streamwise &rarr;</div>
          </div>
        </Html>
        <Html position={[-4.5, 3.8, 0]} center distanceFactor={14} style={{ pointerEvents: "none" }}>
          <div className="callout-badge" style={{ borderColor: "#475569", padding: "2px 6px" }}>
            <div className="callout-meta">&uarr; Y/D Wall-Normal</div>
          </div>
        </Html>

        <SensorPointCloud
          data={data}
          colorBy={colorBy}
          highlightOutliers={highlightOutliers}
          pointSize={pointSize}
          onSelectPoint={onSelectPoint}
        />

        <OrbitControls enableDamping dampingFactor={0.08} minDistance={2.5} maxDistance={28} />
      </Canvas>
    </div>
  );
}
