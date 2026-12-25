import { useMemo } from "react";
import { Canvas } from "@react-three/fiber";
import { OrbitControls } from "@react-three/drei";
import * as THREE from "three";
import type { BladeRow, GeometryResponse } from "../types/aerotwin";

export interface InspectedPoint {
  blade_row: BladeRow;
  x_m: number;
  y_m: number;
  z_m: number;
  T_K: number;
}

interface TurbineSceneProps {
  geometry: GeometryResponse | null;
  visibleRows: Record<BladeRow, boolean>;
  onSelectPoint: (pt: InspectedPoint) => void;
}

function tempToColor(t: number, tMin: number, tMax: number): [number, number, number] {
  const norm = Math.max(0, Math.min(1, (t - tMin) / Math.max(tMax - tMin, 1e-6)));
  // Inferno-like scientific colormap: dark purple -> orange -> bright yellow
  const r = Math.min(1, 0.15 + 1.15 * norm);
  const g = Math.max(0, Math.min(1, 1.35 * (norm - 0.25)));
  const b = Math.max(0, 0.55 * (1 - norm));
  return [r, g, b];
}

function BladeRowPointCloud({
  rowName,
  x_m,
  y_m,
  z_m,
  T_K,
  centerMm,
  tMin,
  tMax,
  onSelectPoint,
}: {
  rowName: BladeRow;
  x_m: number[];
  y_m: number[];
  z_m: number[];
  T_K: number[];
  centerMm: [number, number, number];
  tMin: number;
  tMax: number;
  onSelectPoint: (pt: InspectedPoint) => void;
}) {
  const geom = useMemo(() => {
    const n = x_m.length;
    const positions = new Float32Array(n * 3);
    const colors = new Float32Array(n * 3);
    for (let i = 0; i < n; i++) {
      positions[i * 3] = x_m[i] * 1000 - centerMm[0];
      positions[i * 3 + 1] = z_m[i] * 1000 - centerMm[2];
      positions[i * 3 + 2] = y_m[i] * 1000 - centerMm[1];
      const [r, g, b] = tempToColor(T_K[i], tMin, tMax);
      colors[i * 3] = r;
      colors[i * 3 + 1] = g;
      colors[i * 3 + 2] = b;
    }
    const buffer = new THREE.BufferGeometry();
    buffer.setAttribute("position", new THREE.BufferAttribute(positions, 3));
    buffer.setAttribute("color", new THREE.BufferAttribute(colors, 3));
    return buffer;
  }, [x_m, y_m, z_m, T_K, centerMm, tMin, tMax]);

  return (
    <points
      geometry={geom}
      onClick={(e) => {
        e.stopPropagation();
        if (e.index !== undefined && e.index < x_m.length) {
          onSelectPoint({
            blade_row: rowName,
            x_m: x_m[e.index],
            y_m: y_m[e.index],
            z_m: z_m[e.index],
            T_K: T_K[e.index],
          });
        }
      }}
    >
      <pointsMaterial size={1.6} vertexColors sizeAttenuation />
    </points>
  );
}

export function TurbineScene({ geometry, visibleRows, onSelectPoint }: TurbineSceneProps) {
  const { centerMm, tMin, tMax } = useMemo(() => {
    if (!geometry) {
      return { centerMm: [6400, -15, 345] as [number, number, number], tMin: 1166, tMax: 1588 };
    }
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity, minZ = Infinity, maxZ = -Infinity;
    let minT = Infinity, maxT = -Infinity;
    for (const row of Object.values(geometry.rows)) {
      for (let i = 0; i < row.x_m.length; i++) {
        minX = Math.min(minX, row.x_m[i] * 1000);
        maxX = Math.max(maxX, row.x_m[i] * 1000);
        minY = Math.min(minY, row.y_m[i] * 1000);
        maxY = Math.max(maxY, row.y_m[i] * 1000);
        minZ = Math.min(minZ, row.z_m[i] * 1000);
        maxZ = Math.max(maxZ, row.z_m[i] * 1000);
        minT = Math.min(minT, row.T_K[i]);
        maxT = Math.max(maxT, row.T_K[i]);
      }
    }
    return {
      centerMm: [(minX + maxX) / 2, (minY + maxY) / 2, (minZ + maxZ) / 2] as [number, number, number],
      tMin: minT,
      tMax: maxT,
    };
  }, [geometry]);

  if (!geometry) {
    return (
      <div className="canvas-placeholder">
        Loading actual NASA EEE 2-Stage HPT airfoil surface geometry from backend...
      </div>
    );
  }

  return (
    <div className="canvas-container">
      <Canvas camera={{ position: [0, 35, 190], fov: 45 }}>
        <color attach="background" args={["#070b14"]} />
        <ambientLight intensity={0.8} />
        <gridHelper args={[260, 26, "#1e293b", "#0f172a"]} position={[0, -45, 0]} />
        {(Object.keys(geometry.rows) as BladeRow[]).map((rname) =>
          visibleRows[rname] ? (
            <BladeRowPointCloud
              key={rname}
              rowName={rname}
              x_m={geometry.rows[rname].x_m}
              y_m={geometry.rows[rname].y_m}
              z_m={geometry.rows[rname].z_m}
              T_K={geometry.rows[rname].T_K}
              centerMm={centerMm}
              tMin={tMin}
              tMax={tMax}
              onSelectPoint={onSelectPoint}
            />
          ) : null
        )}
        <OrbitControls enableDamping dampingFactor={0.08} />
      </Canvas>
      <div className="colorbar-overlay">
        <span>{tMin.toFixed(0)} K</span>
        <div className="colorbar-gradient" />
        <span>{tMax.toFixed(0)} K</span>
      </div>
    </div>
  );
}
