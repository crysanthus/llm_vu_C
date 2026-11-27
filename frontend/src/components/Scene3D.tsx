import { useEffect, useMemo, useRef, useState } from "react";
import { Canvas, useFrame, ThreeEvent } from "@react-three/fiber";
import { CameraControls, Grid, Html, Line, RoundedBox } from "@react-three/drei";
import { Bloom, EffectComposer } from "@react-three/postprocessing";
import * as THREE from "three";
import { formatParams, getNodeDisplayColor, getNodeTargetHeight } from "../api";
import type {
  CameraPreset,
  CheckpointDiffResponse,
  ColorMode,
  NeuronGraphResponse,
  ScaleMode,
  StageDiffEntry,
  StageInspect3DMode,
  SubBlockSpec,
  TensorStatsResponse,
  VisualEdge,
  VisualModelGraph,
  VisualNode,
} from "../types";
import { NeuronLattice3D } from "./NeuronLattice3D";
import { WeightTerrain3D } from "./WeightTerrain3D";

interface SceneProps {
  graph: VisualModelGraph;
  diffData: CheckpointDiffResponse | null;
  selectedNodeId: string | null;
  selectedSubblockId: string | null;
  onSelectNode: (id: string | null) => void;
  onSelectSubblock: (id: string | null) => void;
  onCycleInspectMode: () => void;
  colorMode: ColorMode;
  scaleMode: ScaleMode;
  showLabels: boolean;
  showPulses: boolean;
  inspect3DMode: StageInspect3DMode;
  activeTensorStats: TensorStatsResponse | null;
  activeNeuronGraph: NeuronGraphResponse | null;
  cameraPresetReq: { preset: CameraPreset; seq: number };
  focusNodeReq: { nodeId: string; seq: number; elevated?: boolean } | null;
}

const EDGE_COLORS: Record<VisualEdge["kind"], string> = {
  primary: "#38bdf8",
  skip: "#14b8a6",
  conditioning: "#f59e0b",
  refinement: "#f97316",
  residual: "#a855f7",
};

function usePrefersReducedMotion(): boolean {
  const [reduced, setReduced] = useState(false);
  useEffect(() => {
    const mq = window.matchMedia("(prefers-reduced-motion: reduce)");
    setReduced(mq.matches);
    const handler = (e: MediaQueryListEvent) => setReduced(e.matches);
    mq.addEventListener("change", handler);
    return () => mq.removeEventListener("change", handler);
  }, []);
  return reduced;
}

function ExplodedSubblocks({
  node,
  baseY,
  accentColor,
  selectedSubblockId,
  onSelectSubblock,
}: {
  node: VisualNode;
  baseY: number;
  accentColor: string;
  selectedSubblockId: string | null;
  onSelectSubblock: (id: string | null) => void;
}) {
  const subs = node.subblocks.slice(0, 32);
  if (subs.length <= 1) return null;

  const cols = Math.min(6, Math.ceil(Math.sqrt(subs.length)));
  const rows = Math.ceil(subs.length / cols);
  const maxSubParams = Math.max(...subs.map((s) => s.param_count), 1);
  const stepX = 1.05;
  const stepZ = 0.9;
  const hoverY = baseY + 1.85;

  return (
    <group position={[node.position[0], 0, node.position[2]]}>
      <Line
        points={[
          [0, baseY, 0],
          [0, hoverY - 0.35, 0],
        ]}
        color={accentColor}
        lineWidth={1.2}
        transparent
        opacity={0.55}
      />
      {subs.map((sub: SubBlockSpec, idx: number) => {
        const r = Math.floor(idx / cols);
        const c = idx % cols;
        const lx = (c - (cols - 1) / 2) * stepX;
        const lz = (r - (rows - 1) / 2) * stepZ;
        const rel = Math.max(0.25, Math.sqrt(sub.param_count / maxSubParams));
        const bh = 0.25 + rel * 0.65;
        const isSubSelected = selectedSubblockId === sub.id;

        return (
          <group key={sub.id} position={[lx, hoverY + bh / 2, lz]}>
            <RoundedBox
              args={[0.82, bh, 0.68]}
              radius={0.07}
              smoothness={3}
              onClick={(e: ThreeEvent<MouseEvent>) => {
                e.stopPropagation();
                onSelectSubblock(isSubSelected ? null : sub.id);
              }}
              onPointerOver={(e) => {
                e.stopPropagation();
                document.body.style.cursor = "pointer";
              }}
              onPointerOut={() => {
                document.body.style.cursor = "auto";
              }}
            >
              <meshPhysicalMaterial
                color={isSubSelected ? "#e0f2fe" : accentColor}
                emissive={accentColor}
                emissiveIntensity={isSubSelected ? 1.15 : 0.4}
                roughness={0.22}
                metalness={0.3}
                transparent
                opacity={isSubSelected ? 0.96 : 0.84}
              />
            </RoundedBox>
            {isSubSelected && (
              <Html position={[0, bh / 2 + 0.35, 0]} center distanceFactor={18}>
                <div className="stage-3d-badge selected">
                  <span className="stage-3d-title">{sub.label}</span>
                  <span className="stage-3d-sub">{formatParams(sub.param_count)}</span>
                </div>
              </Html>
            )}
          </group>
        );
      })}
    </group>
  );
}

function StageSculpture({
  node,
  stageDiff,
  displayColor,
  targetHeight,
  isSelected,
  isHovered,
  isConnected,
  hasSelection,
  showLabels,
  inspect3DMode,
  selectedSubblockId,
  activeTensorStats,
  activeNeuronGraph,
  isDiffMode,
  onSelect,
  onHover,
  onDoubleClick,
  onSelectSubblock,
  reducedMotion,
}: {
  node: VisualNode;
  stageDiff: StageDiffEntry | null;
  displayColor: string;
  targetHeight: number;
  isSelected: boolean;
  isHovered: boolean;
  isConnected: boolean;
  hasSelection: boolean;
  showLabels: boolean;
  inspect3DMode: StageInspect3DMode;
  selectedSubblockId: string | null;
  activeTensorStats: TensorStatsResponse | null;
  activeNeuronGraph: NeuronGraphResponse | null;
  isDiffMode: boolean;
  onSelect: () => void;
  onHover: (hovering: boolean) => void;
  onDoubleClick: () => void;
  onSelectSubblock: (id: string | null) => void;
  reducedMotion: boolean;
}) {
  const meshGroupRef = useRef<THREE.Group>(null);
  const currentHRef = useRef<number>(targetHeight);
  const [w, , d] = node.size;
  const [px, py, pz] = node.position;
  const isFloating = py > 1.0;

  useFrame((state, delta) => {
    const dt = Math.min(delta, 0.05);
    currentHRef.current = THREE.MathUtils.lerp(currentHRef.current, targetHeight, 1 - Math.exp(-8 * dt));
    if (meshGroupRef.current) {
      const h = currentHRef.current;
      const floatBob =
        !reducedMotion && isFloating ? Math.sin(state.clock.elapsedTime * 1.4 + px) * 0.08 : 0;
      meshGroupRef.current.position.y = py + h / 2 + floatBob;
      meshGroupRef.current.scale.y = h / Math.max(node.size[1], 0.01);
    }
  });

  const dimmed = hasSelection && !isSelected && !isConnected && !isHovered;
  const opacity = dimmed ? 0.28 : isSelected ? 0.94 : isHovered ? 0.9 : 0.84;

  // In Diff X-Ray mode, high-drift stages radiate stronger emissive energy so training hotspots pop!
  const driftGlow = stageDiff ? 0.06 + Math.pow(stageDiff.drift_score, 1.5) * 0.95 : 0.16;
  const emissiveIntensity = isSelected
    ? Math.max(0.85, driftGlow + 0.25)
    : isHovered
    ? Math.max(0.55, driftGlow + 0.15)
    : isConnected
    ? Math.max(0.3, driftGlow)
    : driftGlow;

  const ribCount = Math.min(10, Math.max(0, node.subblocks.length > 2 ? node.subblocks.length : 0));
  const ribOffsets = useMemo(() => {
    if (ribCount <= 1) return [];
    const arr: number[] = [];
    for (let i = 0; i < ribCount; i++) {
      const t = (i + 0.5) / ribCount - 0.5;
      arr.push(t * node.size[1] * 0.82);
    }
    return arr;
  }, [ribCount, node.size]);

  const topY = py + targetHeight;
  const hasHologramAbove =
    isSelected &&
    ((inspect3DMode === "explode" && node.subblocks.length > 1) ||
      (inspect3DMode === "terrain" && Boolean(activeTensorStats)) ||
      (inspect3DMode === "neurons" && Boolean(activeNeuronGraph)));

  const badgeSubText = stageDiff
    ? `Δ${(stageDiff.rel_l2_diff * 100).toFixed(1)}% · cos ${stageDiff.cosine_sim.toFixed(2)}`
    : node.param_count > 0
    ? formatParams(node.param_count)
    : node.sublabel;

  return (
    <group>
      {!isFloating && (
        <mesh position={[px, 0.015, pz]} rotation={[-Math.PI / 2, 0, 0]}>
          <planeGeometry args={[w + 0.36, d + 0.36]} />
          <meshBasicMaterial
            color={displayColor}
            transparent
            opacity={
              isSelected
                ? 0.36
                : isHovered
                ? 0.24
                : dimmed
                ? 0.04
                : stageDiff
                ? 0.08 + stageDiff.drift_score * 0.28
                : 0.1
            }
          />
        </mesh>
      )}

      <group ref={meshGroupRef} position={[px, py + targetHeight / 2, pz]}>
        <RoundedBox
          args={[w, node.size[1], d]}
          radius={0.14}
          smoothness={4}
          castShadow
          receiveShadow
          onClick={(e: ThreeEvent<MouseEvent>) => {
            e.stopPropagation();
            onSelect();
          }}
          onDoubleClick={(e: ThreeEvent<MouseEvent>) => {
            e.stopPropagation();
            onDoubleClick();
          }}
          onPointerOver={(e) => {
            e.stopPropagation();
            onHover(true);
            document.body.style.cursor = "pointer";
          }}
          onPointerOut={() => {
            onHover(false);
            document.body.style.cursor = "auto";
          }}
        >
          <meshPhysicalMaterial
            color={displayColor}
            emissive={displayColor}
            emissiveIntensity={emissiveIntensity}
            roughness={0.26}
            metalness={0.28}
            clearcoat={0.65}
            clearcoatRoughness={0.18}
            transparent
            opacity={opacity}
          />
        </RoundedBox>

        <mesh>
          <boxGeometry args={[w + 0.02, node.size[1] + 0.02, d + 0.02]} />
          <meshBasicMaterial
            color={isSelected ? "#e0f2fe" : displayColor}
            wireframe
            transparent
            opacity={isSelected ? 0.58 : isHovered ? 0.36 : dimmed ? 0.05 : 0.14}
          />
        </mesh>

        {ribOffsets.map((ry, idx) => (
          <mesh key={idx} position={[0, ry, 0]}>
            <boxGeometry args={[w * 0.94, 0.03, d * 0.94]} />
            <meshBasicMaterial
              color="#e2e8f0"
              transparent
              opacity={dimmed ? 0.06 : isSelected ? 0.42 : 0.2}
            />
          </mesh>
        ))}
      </group>

      {(showLabels || isSelected || isHovered) && !hasHologramAbove && (
        <Html position={[px, topY + 0.55, pz]} center distanceFactor={22} zIndexRange={[10, 0]}>
          <div className={`stage-3d-badge ${isSelected ? "selected" : ""} ${stageDiff && stageDiff.drift_score > 0.6 ? "hot-diff" : ""}`}>
            <span className="stage-3d-title">{node.label}</span>
            <span className="stage-3d-sub">{badgeSubText}</span>
          </div>
        </Html>
      )}

      {/* Mode 1: Exploded 3D Sub-blocks */}
      {isSelected && inspect3DMode === "explode" && (
        <ExplodedSubblocks
          node={node}
          baseY={topY}
          accentColor={displayColor}
          selectedSubblockId={selectedSubblockId}
          onSelectSubblock={onSelectSubblock}
        />
      )}

      {/* Mode 2: 3D Weight Terrain (or ΔW Shift Terrain in Diff Mode) */}
      {isSelected && inspect3DMode === "terrain" && activeTensorStats && (
        <WeightTerrain3D
          node={node}
          baseY={topY}
          statsData={activeTensorStats}
          isDeltaMode={isDiffMode && Boolean(activeTensorStats.diff_metrics)}
        />
      )}

      {/* Mode 3: 3D Neuron & Synapse Lattice */}
      {isSelected && inspect3DMode === "neurons" && activeNeuronGraph && (
        <NeuronLattice3D
          node={node}
          baseY={topY}
          neuronGraph={activeNeuronGraph}
          reducedMotion={reducedMotion}
        />
      )}
    </group>
  );
}

function FlowEdges({
  edges,
  nodeMap,
  heightMap,
  selectedNodeId,
  hoveredNodeId,
  showPulses,
  reducedMotion,
}: {
  edges: VisualEdge[];
  nodeMap: Map<string, VisualNode>;
  heightMap: Map<string, number>;
  selectedNodeId: string | null;
  hoveredNodeId: string | null;
  showPulses: boolean;
  reducedMotion: boolean;
}) {
  const activeId = selectedNodeId || hoveredNodeId;
  const pulseMeshRef = useRef<THREE.InstancedMesh>(null);
  const dummy = useMemo(() => new THREE.Object3D(), []);

  const curveData = useMemo(() => {
    return edges
      .map((edge, idx) => {
        const src = nodeMap.get(edge.source);
        const dst = nodeMap.get(edge.target);
        if (!src || !dst) return null;

        const sh = heightMap.get(src.id) ?? src.size[1];
        const dh = heightMap.get(dst.id) ?? dst.size[1];

        const p0 = new THREE.Vector3(src.position[0], src.position[1] + sh * 0.5, src.position[2]);
        const p2 = new THREE.Vector3(dst.position[0], dst.position[1] + dh * 0.5, dst.position[2]);
        const mid = p0.clone().add(p2).multiplyScalar(0.5);

        if (edge.kind === "residual") {
          mid.y = Math.max(p0.y, p2.y) + 1.85;
        } else if (edge.kind === "skip") {
          mid.y = Math.max(p0.y, p2.y) + 1.0;
        } else if (edge.kind === "conditioning") {
          mid.y = Math.max(p0.y, p2.y) + 0.65;
        } else if (edge.kind === "refinement") {
          mid.y = Math.max(p0.y, p2.y) + 1.4;
          mid.x += 1.2;
        } else {
          mid.y += 0.25;
        }

        const curve = new THREE.QuadraticBezierCurve3(p0, mid, p2);
        const pts = curve.getPoints(24).map((v) => [v.x, v.y, v.z] as [number, number, number]);
        const color = EDGE_COLORS[edge.kind] || "#38bdf8";
        return { edge, curve, pts, color, phase: (idx * 0.17) % 1.0 };
      })
      .filter((x): x is NonNullable<typeof x> => x !== null);
  }, [edges, nodeMap, heightMap]);

  useFrame((state) => {
    if (!pulseMeshRef.current) return;
    const tBase = state.clock.elapsedTime * 0.38;
    const show = showPulses && !reducedMotion;

    curveData.forEach((item, i) => {
      const isHighlighted =
        !activeId || item.edge.source === activeId || item.edge.target === activeId;
      if (!show || !isHighlighted) {
        dummy.scale.set(0, 0, 0);
        dummy.updateMatrix();
        pulseMeshRef.current!.setMatrixAt(i, dummy.matrix);
        return;
      }
      const u = (tBase + item.phase) % 1.0;
      const pt = item.curve.getPoint(u);
      dummy.position.copy(pt);
      const s = activeId ? 0.14 : 0.1;
      dummy.scale.set(s, s, s);
      dummy.updateMatrix();
      pulseMeshRef.current!.setMatrixAt(i, dummy.matrix);
    });
    pulseMeshRef.current.instanceMatrix.needsUpdate = true;
  });

  return (
    <group>
      {curveData.map(({ edge, pts, color }) => {
        const isHighlighted =
          !activeId || edge.source === activeId || edge.target === activeId;
        const opacity = isHighlighted ? (activeId ? 0.92 : 0.56) : 0.1;
        const lineWidth = isHighlighted ? (activeId ? 2.4 : 1.5) : 0.85;
        return (
          <Line
            key={edge.id}
            points={pts}
            color={color}
            lineWidth={lineWidth}
            transparent
            opacity={opacity}
            dashed={edge.kind === "conditioning" || edge.kind === "residual"}
            dashSize={0.45}
            gapSize={0.28}
          />
        );
      })}

      {curveData.length > 0 && (
        <instancedMesh ref={pulseMeshRef} args={[undefined, undefined, curveData.length]}>
          <sphereGeometry args={[1, 10, 10]} />
          <meshBasicMaterial color="#bae6fd" toneMapped={false} />
        </instancedMesh>
      )}
    </group>
  );
}

function CameraRig({
  graph,
  cameraPresetReq,
  focusNodeReq,
}: {
  graph: VisualModelGraph;
  cameraPresetReq: { preset: CameraPreset; seq: number };
  focusNodeReq: { nodeId: string; seq: number; elevated?: boolean } | null;
}) {
  const controlsRef = useRef<CameraControls | null>(null);
  const [cx, cy, cz] = graph.camera_hint.center;
  const dist = graph.camera_hint.distance;

  const applyPreset = (preset: CameraPreset, smooth: boolean) => {
    const ctrl = controlsRef.current;
    if (!ctrl) return;
    const viewportFactor = window.innerWidth < 1200 ? 1.56 : 1.34;
    const d = dist * viewportFactor;
    // Offset slightly in +X so the sculpture visually centers inside the gap between the narrower left rail and wider right inspector
    const tx = cx + 1.4;
    if (preset === "top") {
      ctrl.setLookAt(tx, cy + d * 1.12, cz + 0.1, tx, cy + 0.8, cz, smooth);
    } else if (preset === "front") {
      ctrl.setLookAt(tx, cy + d * 0.22, cz + d * 1.05, tx, cy + 1.0, cz, smooth);
    } else if (preset === "side") {
      ctrl.setLookAt(tx + d * 1.08, cy + d * 0.28, cz, tx, cy + 1.0, cz, smooth);
    } else {
      ctrl.setLookAt(
        tx - d * 0.56,
        cy + d * 0.62,
        cz + d * 0.88,
        tx,
        cy + 1.1,
        cz,
        smooth
      );
    }
  };

  useEffect(() => {
    const t = window.setTimeout(() => applyPreset("overview", true), 40);
    return () => window.clearTimeout(t);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [graph.summary.file_path, cx, cy, cz, dist]);

  useEffect(() => {
    if (cameraPresetReq.seq > 0) {
      applyPreset(cameraPresetReq.preset, true);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [cameraPresetReq.seq]);

  useEffect(() => {
    if (!focusNodeReq || !controlsRef.current) return;
    const node = graph.nodes.find((n) => n.id === focusNodeReq.nodeId);
    if (!node) return;
    const [nx, ny, nz] = node.position;
    const extraY = focusNodeReq.elevated ? 2.4 : 0.0;
    const extraDist = focusNodeReq.elevated ? 2.6 : 0.0;
    controlsRef.current.setLookAt(
      nx - (5.6 + extraDist * 0.5),
      ny + Math.max(node.size[1], 2.0) + 4.8 + extraY,
      nz + (8.6 + extraDist),
      nx,
      ny + node.size[1] * 0.55 + extraY * 0.72,
      nz,
      true
    );
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [focusNodeReq?.seq]);

  return (
    <CameraControls
      ref={controlsRef}
      makeDefault
      smoothTime={0.42}
      draggingSmoothTime={0.14}
      minDistance={3.5}
      maxDistance={98}
      maxPolarAngle={Math.PI * 0.485}
    />
  );
}

export function Scene3D(props: SceneProps) {
  const {
    graph,
    diffData,
    selectedNodeId,
    selectedSubblockId,
    onSelectNode,
    onSelectSubblock,
    onCycleInspectMode,
    colorMode,
    scaleMode,
    showLabels,
    showPulses,
    inspect3DMode,
    activeTensorStats,
    activeNeuronGraph,
    cameraPresetReq,
    focusNodeReq,
  } = props;

  const [hoveredNodeId, setHoveredNodeId] = useState<string | null>(null);
  const reducedMotion = usePrefersReducedMotion();

  const { nodeMap, maxParams, maxBytes, heightMap, connectedIds } = useMemo(() => {
    const nMap = new Map<string, VisualNode>();
    let mp = 1;
    let mb = 1;
    for (const n of graph.nodes) {
      nMap.set(n.id, n);
      if (n.param_count > mp) mp = n.param_count;
      if (n.byte_size > mb) mb = n.byte_size;
    }
    const hMap = new Map<string, number>();
    for (const n of graph.nodes) {
      const sdiff = diffData?.stage_diffs[n.id] ?? null;
      hMap.set(n.id, getNodeTargetHeight(n, scaleMode, mp, mb, sdiff));
    }
    const conn = new Set<string>();
    const active = selectedNodeId || hoveredNodeId;
    if (active) {
      for (const e of graph.edges) {
        if (e.source === active) conn.add(e.target);
        if (e.target === active) conn.add(e.source);
      }
    }
    return { nodeMap: nMap, maxParams: mp, maxBytes: mb, heightMap: hMap, connectedIds: conn };
  }, [graph, diffData, scaleMode, selectedNodeId, hoveredNodeId]);

  return (
    <Canvas
      dpr={[1, 2]}
      shadows
      camera={{ position: [-14, 15, 22], fov: 42, near: 0.1, far: 300 }}
      gl={{ antialias: true, powerPreference: "high-performance" }}
      onPointerMissed={() => onSelectNode(null)}
    >
      <color attach="background" args={["#060913"]} />
      <fog attach="fog" args={["#060913", 44, 125]} />

      <hemisphereLight args={["#93c5fd", "#0f172a", 0.72]} />
      <directionalLight
        position={[18, 28, 16]}
        intensity={1.38}
        color="#f8fafc"
        castShadow
        shadow-mapSize={[1024, 1024]}
      />
      <pointLight position={[-16, 12, -12]} intensity={0.9} color="#38bdf8" distance={60} />
      <pointLight position={[14, 10, 16]} intensity={0.78} color="#a855f7" distance={55} />

      <Grid
        position={[0, -0.02, 0]}
        args={[120, 120]}
        cellSize={1.5}
        cellThickness={0.5}
        cellColor="#121d36"
        sectionSize={7.5}
        sectionThickness={1.0}
        sectionColor={diffData ? "#3b1d45" : "#1e355e"}
        fadeDistance={65}
        fadeStrength={1.6}
        infiniteGrid
      />

      <FlowEdges
        edges={graph.edges}
        nodeMap={nodeMap}
        heightMap={heightMap}
        selectedNodeId={selectedNodeId}
        hoveredNodeId={hoveredNodeId}
        showPulses={showPulses}
        reducedMotion={reducedMotion}
      />

      {graph.nodes.map((node) => {
        const sdiff = diffData?.stage_diffs[node.id] ?? null;
        return (
          <StageSculpture
            key={node.id}
            node={node}
            stageDiff={sdiff}
            displayColor={getNodeDisplayColor(node, colorMode, maxParams, sdiff)}
            targetHeight={heightMap.get(node.id) ?? node.size[1]}
            isSelected={selectedNodeId === node.id}
            isHovered={hoveredNodeId === node.id}
            isConnected={connectedIds.has(node.id)}
            hasSelection={Boolean(selectedNodeId)}
            showLabels={showLabels}
            inspect3DMode={inspect3DMode}
            selectedSubblockId={selectedSubblockId}
            activeTensorStats={selectedNodeId === node.id ? activeTensorStats : null}
            activeNeuronGraph={selectedNodeId === node.id ? activeNeuronGraph : null}
            isDiffMode={Boolean(diffData)}
            onSelect={() => onSelectNode(node.id)}
            onHover={(h) => setHoveredNodeId(h ? node.id : null)}
            onDoubleClick={onCycleInspectMode}
            onSelectSubblock={onSelectSubblock}
            reducedMotion={reducedMotion}
          />
        );
      })}

      <CameraRig
        graph={graph}
        cameraPresetReq={cameraPresetReq}
        focusNodeReq={focusNodeReq}
      />

      <EffectComposer multisampling={0}>
        <Bloom
          mipmapBlur
          luminanceThreshold={0.9}
          luminanceSmoothing={0.25}
          intensity={diffData ? 0.52 : 0.4}
        />
      </EffectComposer>
    </Canvas>
  );
}
