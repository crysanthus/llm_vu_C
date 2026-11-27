import { useEffect, useId, useRef, useState } from "react";
import { FolderOpen, Upload, X } from "lucide-react";

interface Props {
  open: boolean;
  onClose: () => void;
  onLoadPath: (path: string) => Promise<void>;
  onUploadFile: (file: File) => Promise<void>;
  busy: boolean;
  sampleDir: string;
}

export function FileLoaderDialog({
  open,
  onClose,
  onLoadPath,
  onUploadFile,
  busy,
  sampleDir,
}: Props) {
  const dialogRef = useRef<HTMLDialogElement | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [diskPath, setDiskPath] = useState("");
  const [dragging, setDragging] = useState(false);
  const [localError, setLocalError] = useState<string | null>(null);
  const titleId = useId();
  const pathInputId = useId();
  const pathHintId = useId();

  useEffect(() => {
    const dlg = dialogRef.current;
    if (!dlg) return;
    if (open && !dlg.open) {
      setLocalError(null);
      dlg.showModal();
    } else if (!open && dlg.open) {
      dlg.close();
    }
  }, [open]);

  const handleSubmitPath = async (e: React.FormEvent) => {
    e.preventDefault();
    const trimmed = diskPath.trim();
    if (!trimmed) {
      setLocalError("Enter a physical file path on disk.");
      return;
    }
    setLocalError(null);
    try {
      await onLoadPath(trimmed);
      setDiskPath("");
      onClose();
    } catch (err) {
      setLocalError(err instanceof Error ? err.message : "Could not open model path");
    }
  };

  const handlePickedFile = async (file: File | undefined) => {
    if (!file) return;
    setLocalError(null);
    try {
      await onUploadFile(file);
      onClose();
    } catch (err) {
      setLocalError(err instanceof Error ? err.message : "Could not upload model file");
    }
  };

  return (
    <dialog
      ref={dialogRef}
      className="loader-dialog"
      aria-labelledby={titleId}
      onCancel={(e) => {
        e.preventDefault();
        onClose();
      }}
      onClick={(e) => {
        if (e.target === dialogRef.current) onClose();
      }}
    >
      <div className="dialog-inner">
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
          <h2 id={titleId} style={{ margin: 0, fontSize: "1.05rem", fontWeight: 700 }}>
            Open Physical Model File
          </h2>
          <button
            type="button"
            className="btn btn-icon"
            onClick={onClose}
            aria-label="Close file loader dialog"
          >
            <X size={16} aria-hidden="true" />
          </button>
        </div>

        {/* Option 1: Direct Disk Path (zero-copy for huge .gguf / .pt files) */}
        <form onSubmit={handleSubmitPath} style={{ display: "flex", flexDirection: "column", gap: 8 }}>
          <label htmlFor={pathInputId} style={{ fontSize: "0.82rem", fontWeight: 600 }}>
            Load Directly From Local Disk Path (Recommended for large files)
          </label>
          <span id={pathHintId} style={{ fontSize: "0.74rem", color: "#94a3b8" }}>
            Reads only headers in milliseconds without copying gigabytes. Supports{" "}
            <span className="mono">.pt</span>, <span className="mono">.pth</span>,{" "}
            <span className="mono">.gguf</span>, <span className="mono">.safetensors</span>.
          </span>
          <div style={{ display: "flex", gap: 8 }}>
            <input
              id={pathInputId}
              type="text"
              className="search-input mono"
              aria-describedby={pathHintId}
              value={diskPath}
              onChange={(e) => setDiskPath(e.target.value)}
              placeholder={`${sampleDir}/my_model.gguf`}
              disabled={busy}
            />
            <button type="submit" className="btn btn-primary" disabled={busy}>
              <FolderOpen size={15} aria-hidden="true" />
              {busy ? "Loading…" : "Inspect"}
            </button>
          </div>
        </form>

        <div style={{ display: "flex", alignItems: "center", gap: 10, color: "#64748b", fontSize: "0.74rem" }}>
          <div style={{ flex: 1, height: 1, background: "rgba(148,163,184,0.18)" }} />
          <span>OR UPLOAD A FILE</span>
          <div style={{ flex: 1, height: 1, background: "rgba(148,163,184,0.18)" }} />
        </div>

        {/* Option 2: Drag & Drop / File Picker */}
        <div
          className={`dropzone ${dragging ? "dragging" : ""}`}
          onDragOver={(e) => {
            e.preventDefault();
            setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDragging(false);
            handlePickedFile(e.dataTransfer.files?.[0]);
          }}
        >
          <Upload size={24} color="#38bdf8" aria-hidden="true" />
          <p style={{ margin: 0, fontSize: "0.84rem", fontWeight: 500 }}>
            Drag &amp; drop a <span className="mono">.pt</span>, <span className="mono">.gguf</span>, or{" "}
            <span className="mono">.safetensors</span> file here
          </p>
          <button
            type="button"
            className="btn"
            onClick={() => fileInputRef.current?.click()}
            disabled={busy}
          >
            Choose File…
          </button>
          <input
            ref={fileInputRef}
            type="file"
            accept=".pt,.pth,.gguf,.safetensors"
            className="visually-hidden"
            aria-label="Choose model file to upload"
            onChange={(e) => handlePickedFile(e.target.files?.[0])}
          />
        </div>

        {localError && (
          <div
            role="alert"
            style={{
              padding: "8px 12px",
              borderRadius: 8,
              background: "rgba(127, 29, 29, 0.45)",
              border: "1px solid rgba(244, 63, 94, 0.55)",
              color: "#fecdd3",
              fontSize: "0.78rem",
            }}
          >
            {localError}
          </div>
        )}
      </div>
    </dialog>
  );
}
