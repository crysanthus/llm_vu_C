import { useEffect, useRef } from "react";
import type { TensorStatsResponse } from "../types";

interface Props {
  data: TensorStatsResponse | null;
  loading: boolean;
  error: string | null;
}

function valueToRgb(v: number, isDelta: boolean): [number, number, number] {
  const clamped = Math.max(-1, Math.min(1, v));
  if (isDelta) {
    if (clamped < 0) {
      const t = -clamped;
      return [
        Math.round(16 + t * (139 - 16)),
        Math.round(20 + t * (92 - 20)),
        Math.round(42 + t * (246 - 42)),
      ];
    }
    const t = clamped;
    return [
      Math.round(16 + t * (244 - 16)),
      Math.round(20 + t * (63 - 20)),
      Math.round(42 + t * (94 - 42)),
    ];
  }
  if (clamped < 0) {
    const t = -clamped;
    return [
      Math.round(13 + t * (56 - 13)),
      Math.round(20 + t * (189 - 20)),
      Math.round(38 + t * (248 - 38)),
    ];
  }
  const t = clamped;
  return [
    Math.round(13 + t * (249 - 13)),
    Math.round(20 + t * (115 - 20)),
    Math.round(38 + t * (22 - 38)),
  ];
}

export function WeightVisualizer({ data, loading, error }: Props) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const isDelta = Boolean(data?.diff_metrics);

  useEffect(() => {
    if (!data || !canvasRef.current) return;
    const { rows, cols, values } = data.stats.heatmap;
    if (rows === 0 || cols === 0) return;

    const canvas = canvasRef.current;
    canvas.width = cols;
    canvas.height = rows;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const img = ctx.createImageData(cols, rows);
    for (let r = 0; r < rows; r++) {
      const row = values[r];
      for (let c = 0; c < cols; c++) {
        const [cr, cg, cb] = valueToRgb(row[c] ?? 0, isDelta);
        const idx = (r * cols + c) * 4;
        img.data[idx] = cr;
        img.data[idx + 1] = cg;
        img.data[idx + 2] = cb;
        img.data[idx + 3] = 255;
      }
    }
    ctx.putImageData(img, 0, 0);
  }, [data, isDelta]);

  if (loading) {
    return (
      <div className="weight-box">
        <span style={{ fontSize: "0.78rem", color: "#94a3b8" }}>
          Sampling physical weight tensor slice from disk…
        </span>
      </div>
    );
  }

  if (error) {
    return (
      <div className="weight-box" style={{ borderColor: "rgba(244,63,94,0.45)" }}>
        <span style={{ fontSize: "0.78rem", color: "#fda4af" }}>{error}</span>
      </div>
    );
  }

  if (!data) return null;

  const { stats, tensor, diff_metrics } = data;
  const maxCount = Math.max(...stats.histogram.counts, 1);

  return (
    <div
      className="weight-box"
      style={isDelta ? { borderColor: "rgba(244, 63, 94, 0.45)" } : undefined}
    >
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
        <span
          className="mono truncate"
          style={{ fontSize: "0.74rem", fontWeight: 600, color: isDelta ? "#fda4af" : "#7dd3fc" }}
        >
          {tensor.name}
        </span>
        <span className="mono" style={{ fontSize: "0.7rem", color: "#94a3b8", flexShrink: 0 }}>
          [{tensor.shape.join("×")}]
        </span>
      </div>

      {stats.note && (
        <div style={{ fontSize: "0.71rem", color: isDelta ? "#fb7185" : "#fbbf24", lineHeight: 1.35 }}>
          {stats.note}
        </div>
      )}

      {diff_metrics && (
        <div className="stat-grid">
          <div className="stat-card">
            <span className="stat-card-label">Relative ΔL2</span>
            <span className="stat-card-val mono" style={{ fontSize: "0.78rem", color: "#fb7185" }}>
              {(diff_metrics.rel_l2_diff * 100).toFixed(2)}%
            </span>
          </div>
          <div className="stat-card">
            <span className="stat-card-label">Cosine Sim</span>
            <span className="stat-card-val mono" style={{ fontSize: "0.78rem" }}>
              {diff_metrics.cosine_sim.toFixed(4)}
            </span>
          </div>
        </div>
      )}

      <div>
        <div style={{ display: "flex", justifyContent: "space-between", fontSize: "0.68rem", color: "#94a3b8", marginBottom: 4 }}>
          <span>
            {isDelta ? "2D ΔW Slice" : "2D Weight Slice"} ({stats.heatmap.rows}×{stats.heatmap.cols})
          </span>
          <span className="mono">±{(stats.heatmap.scale ?? 1).toFixed(3)}</span>
        </div>
        <canvas
          ref={canvasRef}
          className="heatmap-canvas"
          role="img"
          aria-label={`${isDelta ? "Delta weight" : "Weight"} heatmap preview for ${tensor.name}`}
        />
        <div style={{ display: "flex", alignItems: "center", gap: 6, marginTop: 5 }}>
          <span className="mono" style={{ fontSize: "0.65rem", color: isDelta ? "#a855f7" : "#38bdf8" }}>
            −
          </span>
          <div className={`legend-gradient ${isDelta ? "delta" : ""}`} style={{ flex: 1 }} />
          <span className="mono" style={{ fontSize: "0.65rem", color: isDelta ? "#f43f5e" : "#f97316" }}>
            +
          </span>
        </div>
      </div>

      <div>
        <div style={{ display: "flex", justifyContent: "space-between", fontSize: "0.68rem", color: "#94a3b8", marginBottom: 4 }}>
          <span>Distribution (P1–P99)</span>
          <span className="mono">
            {stats.p01?.toFixed(3)} .. {stats.p99?.toFixed(3)}
          </span>
        </div>
        <svg
          viewBox="0 0 280 56"
          width="100%"
          height="56"
          role="img"
          aria-label={`Weight histogram for ${tensor.name}`}
          style={{ display: "block", background: "rgba(15,23,42,0.55)", borderRadius: 6 }}
        >
          {stats.histogram.counts.map((cnt, i) => {
            const h = (cnt / maxCount) * 46;
            const w = 280 / Math.max(stats.histogram.counts.length, 1);
            const t = i / Math.max(stats.histogram.counts.length - 1, 1);
            const fill = isDelta
              ? t < 0.45
                ? "#a855f7"
                : t > 0.55
                ? "#f43f5e"
                : "#64748b"
              : t < 0.45
              ? "#38bdf8"
              : t > 0.55
              ? "#f97316"
              : "#818cf8";
            return (
              <rect
                key={i}
                x={i * w + 1}
                y={52 - h}
                width={Math.max(1, w - 2)}
                height={Math.max(1, h)}
                rx={1.5}
                fill={fill}
                fillOpacity={0.85}
              />
            );
          })}
        </svg>
      </div>

      <div className="stat-grid">
        <div className="stat-card">
          <span className="stat-card-label">Mean / Std</span>
          <span className="stat-card-val mono" style={{ fontSize: "0.75rem" }}>
            {stats.mean.toFixed(4)} ± {stats.std.toFixed(4)}
          </span>
        </div>
        <div className="stat-card">
          <span className="stat-card-label">Min / Max</span>
          <span className="stat-card-val mono" style={{ fontSize: "0.75rem" }}>
            {stats.min.toFixed(3)} / {stats.max.toFixed(3)}
          </span>
        </div>
        <div className="stat-card">
          <span className="stat-card-label">L2 Norm</span>
          <span className="stat-card-val mono" style={{ fontSize: "0.75rem" }}>
            {stats.l2_norm.toFixed(2)}
          </span>
        </div>
        <div className="stat-card">
          <span className="stat-card-label">Sparsity (&lt;1e-3)</span>
          <span className="stat-card-val mono" style={{ fontSize: "0.75rem" }}>
            {(stats.sparsity_1e3 * 100).toFixed(1)}%
          </span>
        </div>
      </div>
    </div>
  );
}
