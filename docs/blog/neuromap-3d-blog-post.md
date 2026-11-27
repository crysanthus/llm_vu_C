# Seeing Inside AI Models in 3D: Building NeuroMap 3D Without Loading PyTorch

*Published on [crysanthus.blogspot.com](https://crysanthus.blogspot.com/) • Labels: `AI/ML`, `3D Visualization`, `Three.js`, `Python`, `Docker`, `Open Source`, `vibe-coding`*

---

Have you ever stared at a 200 MB `.pt` checkpoint or a multi-gigabyte `.gguf` LLM file on disk and wondered what its architecture actually *looks* like? Most tools either print a flat wall of tensor names or require loading the entire model into PyTorch and VRAM just to poke around.

I wanted something different: a fast, browser-based **3D visual studio** that reads physical AI model files directly from disk and turns their layers, weights, and connections into an interactive 3D sculpture. That idea became **NeuroMap 3D**—now open-source on [GitHub (`crysanthus/llm_vu_C`)](https://github.com/crysanthus/llm_vu_C).

![NeuroMap 3D Multi-Branch Architecture Overview](../screenshots/01-architecture-overview.png)
*A 54.37M-parameter multi-branch PyTorch checkpoint (207.6 MB) parsed directly from disk in milliseconds and rendered in 3D.*

## 1. The Trick: Reading Physical Model Files With Zero PyTorch Bloat

Instead of pulling a multi-gigabyte PyTorch runtime just to inspect files, NeuroMap 3D reads physical model headers directly in pure Python + NumPy:

- **PyTorch (`.pt` / `.pth`):** Uses a safe, restricted ZIP + pickle header reader—mapping hundreds of tensors and embedded training metrics in ~10–30 ms without executing arbitrary pickle code or loading weights into RAM.
- **GGUF (`.gguf`) & Safetensors (`.safetensors`):** Reads binary/JSON headers directly via file seek and only streams a single tensor's byte slice on demand when you click it.

## 2. Beyond Static Boxes: Four Ways to Explore a Model

Drawing 50 million individual weights as lines melts any GPU. Instead, NeuroMap 3D uses **semantic level-of-detail** powered by React Three Fiber:

- **Architecture-Aware 3D Map:** Automatically lays out Vision+FPN pyramids, Graph Transformers, GGUF Transformer spines, and LoRA adapters with animated dataflow pulses.
- **3D Weight Terrain:** Projects a displaced 3D relief surface and 2D heatmap + histogram directly above any clicked layer.
- **3D Neuron & Synapse Lattice:** Renders volumetric input/output neuron planes linked by top-K excitatory (amber) and inhibitory (cyan) synapses with a live density slider.
- **3D Checkpoint Diff X-Ray:** Compares two checkpoints tensor-by-tensor so frozen backbone layers stay cool teal while heavily fine-tuned heads glow hot crimson.

![NeuroMap 3D Neuron and Synapse Lattice](../screenshots/05-neuron-lattice-3d.png)
*3D Neuron & Synapse Lattice floating above Block 0 of a Q8_0 GGUF Transformer, showing top-120 excitatory and inhibitory weights.*

## 3. Try It in 60 Seconds With Docker

The repository ships with three compact sample models (`.gguf` and paired `.pt` checkpoints for instant Diff X-Ray) and a ready-to-run Docker Compose stack:

```bash
git clone https://github.com/crysanthus/llm_vu_C.git
cd llm_vu_C
docker compose up -d --build
```

Then open `http://localhost:5173` and drop in your own `.pt`, `.gguf`, or `.safetensors` files.

**Source Code & Documentation:** https://github.com/crysanthus/llm_vu_C

---

*What would you want to visualize next inside an AI model—live inference activations, LoRA overlays, or attention head heatmaps? Drop your thoughts in the comments!*
