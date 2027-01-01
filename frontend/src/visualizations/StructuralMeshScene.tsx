import { useEffect, useMemo, useRef } from "react";
import { Canvas } from "@react-three/fiber";
import { OrbitControls } from "@react-three/drei";
import type { OrbitControls as OrbitControlsImpl } from "three-stdlib";
import * as THREE from "three";
import type { Stage5FieldSurfaceResponse } from "../types/aerotwin";

interface StructuralMeshSceneProps {
  field: Stage5FieldSurfaceResponse | null;
  colorField: "von_mises" | "displacement";
  deformScale: number;
  showWireframe: boolean;
  showHubClamp: boolean;
  resetSignal: number;
}

function scalarToThermalRgb(val: number, vMin: number, vMax: number): [number, number, number] {
  const u = Math.max(0, Math.min(1, (val - vMin) / Math.max(vMax - vMin, 1e-9)));
  const stops: [number, number, number, number][] = [
    [0.0, 0.12, 0.24, 0.65],
    [0.25, 0.10, 0.62, 0.85],
    [0.50, 0.26, 0.82, 0.45],
    [0.75, 0.96, 0.78, 0.15],
    [1.0, 0.88, 0.14, 0.14],
  ];
  for (let i = 0; i < stops.length - 1; i++) {
    const a = stops[i];
    const b = stops[i + 1];
    if (u >= a[0] && u <= b[0]) {
      const f = (u - a[0]) / Math.max(b[0] - a[0], 1e-9);
      return [a[1] + f * (b[1] - a[1]), a[2] + f * (b[2] - a[2]), a[3] + f * (b[3] - a[3])];
    }
  }
  return [0.88, 0.14, 0.14];
}

function BladeTetSurface({
  field,
  colorField,
  deformScale,
  showWireframe,
  showHubClamp,
}: Omit<StructuralMeshSceneProps, "resetSignal">) {
  const { geometry, hubGeometry, range } = useMemo(() => {
    if (!field) {
      return { geometry: null, hubGeometry: null, range: [0, 1] as [number, number] };
    }
    const nVerts = field.boundary_vertex_count;
    const pos = new Float32Array(nVerts * 3);
    const col = new Float32Array(nVerts * 3);

    const vals = colorField === "von_mises" ? field.von_mises_mpa : field.displacement_mag_mm;
    let vMin = Infinity;
    let vMax = -Infinity;
    for (let i = 0; i < vals.length; i++) {
      if (vals[i] < vMin) vMin = vals[i];
      if (vals[i] > vMax) vMax = vals[i];
    }
    if (!Number.isFinite(vMin) || !Number.isFinite(vMax)) {
      vMin = 0;
      vMax = 1;
    }

    for (let i = 0; i < nVerts; i++) {
      const px = field.positions_mm[3 * i] + deformScale * field.displacement_vec_mm[3 * i];
      const py = field.positions_mm[3 * i + 1] + deformScale * field.displacement_vec_mm[3 * i + 1];
      const pz = field.positions_mm[3 * i + 2] + deformScale * field.displacement_vec_mm[3 * i + 2];
      pos[3 * i] = px;
      pos[3 * i + 1] = pz; // Map radial z to vertical screen Y for intuitive blade upright view
      pos[3 * i + 2] = -py;
      const [r, g, b] = scalarToThermalRgb(vals[i], vMin, vMax);
      col[3 * i] = r;
      col[3 * i + 1] = g;
      col[3 * i + 2] = b;
    }

    const geom = new THREE.BufferGeometry();
    geom.setAttribute("position", new THREE.BufferAttribute(pos, 3));
    geom.setAttribute("color", new THREE.BufferAttribute(col, 3));
    geom.setIndex(field.indices);
    geom.computeVertexNormals();

    const hubIdx = field.hub_constrained_vertex_indices;
    const hPos = new Float32Array(hubIdx.length * 3);
    for (let i = 0; i < hubIdx.length; i++) {
      const vi = hubIdx[i];
      hPos[3 * i] = pos[3 * vi];
      hPos[3 * i + 1] = pos[3 * vi + 1];
      hPos[3 * i + 2] = pos[3 * vi + 2];
    }
    const hGeom = new THREE.BufferGeometry();
    hGeom.setAttribute("position", new THREE.BufferAttribute(hPos, 3));

    return { geometry: geom, hubGeometry: hGeom, range: [vMin, vMax] as [number, number] };
  }, [field, colorField, deformScale]);

  useEffect(() => {
    return () => {
      geometry?.dispose();
      hubGeometry?.dispose();
    };
  }, [geometry, hubGeometry]);

  if (!geometry) return null;
  void range;

  return (
    <group>
      <mesh geometry={geometry}>
        <meshStandardMaterial
          vertexColors
          roughness={0.38}
          metalness={0.22}
          side={THREE.DoubleSide}
        />
      </mesh>
      {showWireframe && (
        <mesh geometry={geometry}>
          <meshBasicMaterial color="#0f172a" wireframe transparent opacity={0.35} />
        </mesh>
      )}
      {showHubClamp && hubGeometry && (
        <points geometry={hubGeometry}>
          <pointsMaterial color="#facc15" size={1.6} sizeAttenuation />
        </points>
      )}
    </group>
  );
}

function ControlsReset({ resetSignal }: { resetSignal: number }) {
  const ref = useRef<OrbitControlsImpl | null>(null);
  useEffect(() => {
    if (ref.current) {
      ref.current.object.position.set(62, 34, 68);
      ref.current.target.set(0, 0, 0);
      ref.current.update();
    }
  }, [resetSignal]);
  return <OrbitControls ref={ref} enableDamping dampingFactor={0.08} />;
}

export function StructuralMeshScene(props: StructuralMeshSceneProps) {
  const vals = props.field
    ? props.colorField === "von_mises"
      ? props.field.von_mises_mpa
      : props.field.displacement_mag_mm
    : [0, 1];
  const vMin = vals.length ? Math.min(...vals) : 0;
  const vMax = vals.length ? Math.max(...vals) : 1;
  const unit = props.colorField === "von_mises" ? "MPa" : "mm";

  return (
    <div
      style={{
        position: "relative",
        height: 410,
        borderRadius: 10,
        overflow: "hidden",
        border: "1px solid rgba(245, 158, 11, 0.45)",
        background: "radial-gradient(circle at 50% 35%, #162238 0%, #070d19 100%)",
      }}
    >
      {/* Loud Scientific Scope Watermark */}
      <div
        style={{
          position: "absolute",
          top: 10,
          left: 10,
          right: 10,
          zIndex: 4,
          display: "flex",
          justifyContent: "space-between",
          alignItems: "center",
          gap: 8,
          pointerEvents: "none",
        }}
      >
        <div
          style={{
            background: "rgba(180, 83, 9, 0.88)",
            color: "#fef3c7",
            padding: "4px 10px",
            borderRadius: 6,
            fontSize: 11,
            fontWeight: 700,
            letterSpacing: "0.03em",
            border: "1px solid rgba(251, 191, 36, 0.6)",
          }}
        >
          SYNTHETIC VERIFICATION ONLY — NOT NASA BLADE STRESS
        </div>
        {props.field && (
          <div
            style={{
              background: "rgba(15, 23, 42, 0.85)",
              color: "#cbd5e1",
              padding: "4px 8px",
              borderRadius: 6,
              fontSize: 11,
              border: "1px solid #334155",
            }}
          >
            {props.field.blade_row} · {props.field.element_count_total.toLocaleString()} tets ·{" "}
            {props.field.boundary_triangle_count.toLocaleString()} ext tris
          </div>
        )}
      </div>

      <Canvas camera={{ position: [62, 34, 68], fov: 38, near: 0.5, far: 1000 }}>
        <ambientLight intensity={0.62} />
        <directionalLight position={[60, 80, 60]} intensity={1.15} />
        <directionalLight position={[-60, -40, -50]} intensity={0.55} />
        <BladeTetSurface
          field={props.field}
          colorField={props.colorField}
          deformScale={props.deformScale}
          showWireframe={props.showWireframe}
          showHubClamp={props.showHubClamp}
        />
        <gridHelper args={[100, 10, "#1e3a5f", "#132038"]} position={[0, -36, 0]} />
        <ControlsReset resetSignal={props.resetSignal} />
      </Canvas>

      {/* Colorbar */}
      <div
        style={{
          position: "absolute",
          bottom: 10,
          left: "50%",
          transform: "translateX(-50%)",
          background: "rgba(9, 15, 28, 0.88)",
          border: "1px solid #334155",
          borderRadius: 8,
          padding: "6px 12px",
          minWidth: 270,
          pointerEvents: "none",
        }}
      >
        <div style={{ fontSize: 10.5, color: "#cbd5e1", textAlign: "center", marginBottom: 4 }}>
          {props.colorField === "von_mises"
            ? `Nodal von Mises Stress [${unit}] (Deform ×${props.deformScale})`
            : `Displacement Magnitude [${unit}] (Deform ×${props.deformScale})`}
        </div>
        <div
          style={{
            height: 8,
            borderRadius: 4,
            background: "linear-gradient(90deg, #1f3da6 0%, #1a9ed9 25%, #42d173 50%, #f5c726 75%, #e02424 100%)",
          }}
        />
        <div style={{ display: "flex", justifyContent: "space-between", fontSize: 10, color: "#94a3b8", marginTop: 2 }}>
          <span>{vMin.toFixed(3)} {unit}</span>
          <span>{((vMin + vMax) / 2).toFixed(3)} {unit}</span>
          <span>{vMax.toFixed(3)} {unit}</span>
        </div>
      </div>
    </div>
  );
}
