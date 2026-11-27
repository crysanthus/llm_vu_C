import { useEffect, useMemo, useRef } from "react";
import { useFrame } from "@react-three/fiber";
import { Html, Line } from "@react-three/drei";
import * as THREE from "three";
import type { NeuronGraphResponse, VisualNode } from "../types";

interface Props {
  node: VisualNode;
  baseY: number;
  neuronGraph: NeuronGraphResponse;
  reducedMotion: boolean;
}

function layoutPlane(count: number, planeX: number, centerY: number): THREE.Vector3[] {
  if (count <= 0) return [];
  const cols = Math.min(4, Math.ceil(Math.sqrt(count)));
  const rows = Math.ceil(count / cols);
  const stepZ = 0.68;
  const stepY = 0.56;
  const pts: THREE.Vector3[] = [];
  for (let i = 0; i < count; i++) {
    const r = Math.floor(i / cols);
    const c = i % cols;
    const z = (c - (cols - 1) / 2) * stepZ;
    const y = centerY + ((rows - 1) / 2 - r) * stepY;
    pts.push(new THREE.Vector3(planeX, y, z));
  }
  return pts;
}

export function NeuronLattice3D({ node, baseY, neuronGraph, reducedMotion }: Props) {
  const [px, , pz] = node.position;
  const centerY = baseY + 2.55;
  const halfSpanX = 2.35;

  const inMeshRef = useRef<THREE.InstancedMesh>(null);
  const outMeshRef = useRef<THREE.InstancedMesh>(null);
  const pulseMeshRef = useRef<THREE.InstancedMesh>(null);
  const dummy = useMemo(() => new THREE.Object3D(), []);

  const inPositions = useMemo(
    () => layoutPlane(neuronGraph.in_neurons.length, -halfSpanX, centerY),
    [neuronGraph.in_neurons.length, centerY]
  );
  const outPositions = useMemo(
    () => layoutPlane(neuronGraph.out_neurons.length, halfSpanX, centerY),
    [neuronGraph.out_neurons.length, centerY]
  );

  // Position input/output instanced neuron spheres
  useEffect(() => {
    if (inMeshRef.current) {
      neuronGraph.in_neurons.forEach((n, i) => {
        const pos = inPositions[i];
        if (!pos) return;
        const r = 0.085 + n.strength * 0.09;
        dummy.position.copy(pos);
        dummy.scale.set(r, r, r);
        dummy.updateMatrix();
        inMeshRef.current!.setMatrixAt(i, dummy.matrix);
      });
      inMeshRef.current.instanceMatrix.needsUpdate = true;
    }
    if (outMeshRef.current) {
      neuronGraph.out_neurons.forEach((n, i) => {
        const pos = outPositions[i];
        if (!pos) return;
        const r = 0.085 + n.strength * 0.095;
        dummy.position.copy(pos);
        dummy.scale.set(r, r, r);
        dummy.updateMatrix();
        outMeshRef.current!.setMatrixAt(i, dummy.matrix);
      });
      outMeshRef.current.instanceMatrix.needsUpdate = true;
    }
  }, [neuronGraph, inPositions, outPositions, dummy]);

  // Batch all curved 3D synaptic filaments into a single high-FPS LineSegments BufferGeometry
  const { synapseGeo, pulseCurves } = useMemo(() => {
    const segsPerEdge = 6;
    const totalSegs = neuronGraph.synapses.length * segsPerEdge;
    const posArr = new Float32Array(totalSegs * 2 * 3);
    const colArr = new Float32Array(totalSegs * 2 * 3);
    const curves: { curve: THREE.QuadraticBezierCurve3; phase: number; sign: number }[] = [];

    let ptr = 0;
    neuronGraph.synapses.forEach((syn, idx) => {
      const p0 = inPositions[syn.src];
      const p2 = outPositions[syn.dst];
      if (!p0 || !p2) return;

      const mid = p0.clone().add(p2).multiplyScalar(0.5);
      // Gentle organic arch separating excitatory (upward) vs inhibitory (downward) bundles
      mid.y += syn.sign * (0.28 + (idx % 5) * 0.07);
      mid.z += ((syn.src - syn.dst) % 3) * 0.14;

      const curve = new THREE.QuadraticBezierCurve3(p0, mid, p2);
      if (idx < 36) {
        curves.push({ curve, phase: (idx * 0.13) % 1.0, sign: syn.sign });
      }

      const pts = curve.getPoints(segsPerEdge);
      // Excitatory: warm amber-gold | Inhibitory: electric cyan
      const intensity = 0.25 + syn.strength * 0.75;
      const r = syn.sign > 0 ? 0.98 * intensity : 0.18 * intensity;
      const g = syn.sign > 0 ? 0.64 * intensity : 0.76 * intensity;
      const b = syn.sign > 0 ? 0.14 * intensity : 0.98 * intensity;

      for (let s = 0; s < segsPerEdge; s++) {
        const a = pts[s];
        const bPt = pts[s + 1];
        posArr[ptr] = a.x;
        posArr[ptr + 1] = a.y;
        posArr[ptr + 2] = a.z;
        colArr[ptr] = r;
        colArr[ptr + 1] = g;
        colArr[ptr + 2] = b;
        ptr += 3;

        posArr[ptr] = bPt.x;
        posArr[ptr + 1] = bPt.y;
        posArr[ptr + 2] = bPt.z;
        colArr[ptr] = r;
        colArr[ptr + 1] = g;
        colArr[ptr + 2] = b;
        ptr += 3;
      }
    });

    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.BufferAttribute(posArr.subarray(0, ptr), 3));
    geo.setAttribute("color", new THREE.BufferAttribute(colArr.subarray(0, ptr), 3));
    return { synapseGeo: geo, pulseCurves: curves };
  }, [neuronGraph.synapses, inPositions, outPositions]);

  useEffect(() => {
    return () => synapseGeo.dispose();
  }, [synapseGeo]);

  // Animate light sparks firing across the strongest synapses
  useFrame((state) => {
    if (!pulseMeshRef.current) return;
    const tBase = state.clock.elapsedTime * 0.52;
    pulseCurves.forEach((item, i) => {
      if (reducedMotion) {
        dummy.scale.set(0, 0, 0);
        dummy.updateMatrix();
        pulseMeshRef.current!.setMatrixAt(i, dummy.matrix);
        return;
      }
      const u = (tBase + item.phase) % 1.0;
      const pt = item.curve.getPoint(u);
      dummy.position.copy(pt);
      dummy.scale.set(0.055, 0.055, 0.055);
      dummy.updateMatrix();
      pulseMeshRef.current!.setMatrixAt(i, dummy.matrix);
    });
    pulseMeshRef.current.instanceMatrix.needsUpdate = true;
  });

  const topY = centerY + 1.95;

  return (
    <group position={[px, 0, pz]}>
      {/* Twin projection pedestals connecting parent slab to In / Out neuron planes */}
      <Line
        points={[
          [-node.size[0] * 0.35, baseY, 0],
          [-halfSpanX, centerY - 1.35, 0],
        ]}
        color="#38bdf8"
        lineWidth={1.1}
        transparent
        opacity={0.45}
      />
      <Line
        points={[
          [node.size[0] * 0.35, baseY, 0],
          [halfSpanX, centerY - 1.35, 0],
        ]}
        color="#a855f7"
        lineWidth={1.1}
        transparent
        opacity={0.45}
      />

      {/* Input Neurons (Cyan) */}
      {neuronGraph.in_neurons.length > 0 && (
        <instancedMesh
          ref={inMeshRef}
          args={[undefined, undefined, neuronGraph.in_neurons.length]}
        >
          <sphereGeometry args={[1, 14, 14]} />
          <meshStandardMaterial
            color="#38bdf8"
            emissive="#38bdf8"
            emissiveIntensity={0.85}
            roughness={0.2}
            metalness={0.2}
            toneMapped={false}
          />
        </instancedMesh>
      )}

      {/* Output Neurons (Violet-Emerald) */}
      {neuronGraph.out_neurons.length > 0 && (
        <instancedMesh
          ref={outMeshRef}
          args={[undefined, undefined, neuronGraph.out_neurons.length]}
        >
          <sphereGeometry args={[1, 14, 14]} />
          <meshStandardMaterial
            color="#a855f7"
            emissive="#a855f7"
            emissiveIntensity={0.85}
            roughness={0.2}
            metalness={0.2}
            toneMapped={false}
          />
        </instancedMesh>
      )}

      {/* Batched 3D Synaptic Filaments */}
      <lineSegments geometry={synapseGeo}>
        <lineBasicMaterial vertexColors transparent opacity={0.78} />
      </lineSegments>

      {/* Synaptic firing pulses */}
      {pulseCurves.length > 0 && (
        <instancedMesh ref={pulseMeshRef} args={[undefined, undefined, pulseCurves.length]}>
          <sphereGeometry args={[1, 8, 8]} />
          <meshBasicMaterial color="#fef08a" toneMapped={false} />
        </instancedMesh>
      )}

      {/* Crisp floating header tag */}
      <Html position={[0, topY, 0]} center distanceFactor={20} zIndexRange={[12, 0]}>
        <div className="stage-3d-badge selected">
          <span className="stage-3d-title">
            3D Neuron Lattice ({neuronGraph.orig_in} → {neuronGraph.orig_out})
          </span>
          <span className="stage-3d-sub">
            {neuronGraph.coupling_kind} · top {neuronGraph.stats.shown_synapses} synapses (+
            {neuronGraph.stats.excitatory_count} / −{neuronGraph.stats.inhibitory_count})
          </span>
        </div>
      </Html>
    </group>
  );
}
