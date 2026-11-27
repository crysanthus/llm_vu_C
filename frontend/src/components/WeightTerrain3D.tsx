import { useEffect, useMemo } from "react";
import { Html, Line } from "@react-three/drei";
import * as THREE from "three";
import type { TensorStatsResponse, VisualNode } from "../types";

interface Props {
  node: VisualNode;
  baseY: number;
  statsData: TensorStatsResponse;
  isDeltaMode: boolean;
}

function terrainColor(v: number, isDelta: boolean): [number, number, number] {
  const c = Math.max(-1, Math.min(1, v));
  if (isDelta) {
    // Delta mode: cool violet-cyan (-ΔW) -> dark slate (0) -> blazing rose-amber (+ΔW)
    if (c < 0) {
      const t = -c;
      return [0.08 + t * 0.48, 0.1 + t * 0.25, 0.2 + t * 0.78];
    }
    return [0.08 + c * 0.9, 0.1 + c * 0.24, 0.2 + c * 0.18];
  }
  // Standard weight terrain: electric cyan (-1) -> midnight obsidian (0) -> luminous amber (+1)
  if (c < 0) {
    const t = -c;
    return [0.06 + t * 0.16, 0.09 + t * 0.66, 0.17 + t * 0.8];
  }
  return [0.06 + c * 0.92, 0.09 + c * 0.42, 0.17 - c * 0.09];
}

export function WeightTerrain3D({ node, baseY, statsData, isDeltaMode }: Props) {
  const { rows, cols, values, scale } = statsData.stats.heatmap;
  const [px, , pz] = node.position;
  const [nw, , nd] = node.size;

  const spanX = Math.max(nw * 1.55, 3.8);
  const spanZ = Math.max(nd * 1.45, 3.4);
  const deckY = baseY + 1.35;
  const ampY = 1.15;

  const geometry = useMemo(() => {
    const rCount = Math.max(rows, 2);
    const cCount = Math.max(cols, 2);
    const positions = new Float32Array(rCount * cCount * 3);
    const colors = new Float32Array(rCount * cCount * 3);

    for (let r = 0; r < rCount; r++) {
      const srcR = Math.min(r, Math.max(rows - 1, 0));
      const row = values[srcR] ?? [];
      for (let c = 0; c < cCount; c++) {
        const srcC = Math.min(c, Math.max(cols - 1, 0));
        const val = row[srcC] ?? 0;
        const idx = (r * cCount + c) * 3;
        const x = (c / (cCount - 1) - 0.5) * spanX;
        const z = (r / (rCount - 1) - 0.5) * spanZ;
        const y = val * ampY;

        positions[idx] = x;
        positions[idx + 1] = y;
        positions[idx + 2] = z;

        const [cr, cg, cb] = terrainColor(val, isDeltaMode);
        colors[idx] = cr;
        colors[idx + 1] = cg;
        colors[idx + 2] = cb;
      }
    }

    const indices: number[] = [];
    for (let r = 0; r < rCount - 1; r++) {
      for (let c = 0; c < cCount - 1; c++) {
        const a = r * cCount + c;
        const b = a + 1;
        const d = (r + 1) * cCount + c;
        const e = d + 1;
        indices.push(a, d, b, b, d, e);
      }
    }

    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.BufferAttribute(positions, 3));
    geo.setAttribute("color", new THREE.BufferAttribute(colors, 3));
    geo.setIndex(indices);
    geo.computeVertexNormals();
    return geo;
  }, [rows, cols, values, spanX, spanZ, isDeltaMode]);

  useEffect(() => {
    return () => geometry.dispose();
  }, [geometry]);

  const frameColor = isDeltaMode ? "#fb7185" : "#38bdf8";
  const hw = spanX * 0.52;
  const hd = spanZ * 0.52;
  const slabHw = nw * 0.45;
  const slabHd = nd * 0.45;

  const framePoints: [number, number, number][] = [
    [-hw, deckY, -hd],
    [hw, deckY, -hd],
    [hw, deckY, hd],
    [-hw, deckY, hd],
    [-hw, deckY, -hd],
  ];

  const corners: [number, number][] = [
    [-1, -1],
    [1, -1],
    [1, 1],
    [-1, 1],
  ];

  const shortName =
    statsData.tensor.name.length > 34
      ? `…${statsData.tensor.name.slice(-32)}`
      : statsData.tensor.name;

  return (
    <group position={[px, 0, pz]}>
      {/* Four holographic projection beams rising from slab corners */}
      {corners.map(([sx, sz], i) => (
        <Line
          key={i}
          points={[
            [sx * slabHw, baseY, sz * slabHd],
            [sx * hw, deckY, sz * hd],
          ]}
          color={frameColor}
          lineWidth={1.0}
          transparent
          opacity={0.42}
          dashed
          dashSize={0.22}
          gapSize={0.14}
        />
      ))}

      {/* Zero-plane holographic datum border */}
      <Line points={framePoints} color={frameColor} lineWidth={1.6} transparent opacity={0.72} />

      {/* Translucent datum glass plate */}
      <mesh position={[0, deckY - 0.02, 0]} rotation={[-Math.PI / 2, 0, 0]}>
        <planeGeometry args={[spanX * 1.04, spanZ * 1.04]} />
        <meshBasicMaterial color="#0b1326" transparent opacity={0.48} side={THREE.DoubleSide} />
      </mesh>

      {/* Solid vertex-colored weight relief surface */}
      <mesh position={[0, deckY, 0]} geometry={geometry}>
        <meshStandardMaterial
          vertexColors
          roughness={0.32}
          metalness={0.22}
          side={THREE.DoubleSide}
          transparent
          opacity={0.94}
        />
      </mesh>

      {/* Crisp topological contour wireframe */}
      <mesh position={[0, deckY + 0.014, 0]} geometry={geometry}>
        <meshBasicMaterial
          color={isDeltaMode ? "#fda4af" : "#bae6fd"}
          wireframe
          transparent
          opacity={0.22}
        />
      </mesh>

      {/* Floating Terrain HUD tag */}
      <Html position={[0, deckY + ampY + 0.45, 0]} center distanceFactor={20} zIndexRange={[12, 0]}>
        <div className="stage-3d-badge selected">
          <span className="stage-3d-title">
            {isDeltaMode ? "3D ΔW Shift Terrain" : "3D Weight Terrain"}
          </span>
          <span className="stage-3d-sub">
            {shortName} · {rows}×{cols} (±{(scale ?? 1).toFixed(3)})
          </span>
        </div>
      </Html>
    </group>
  );
}
