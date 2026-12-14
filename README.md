# ComfyUI-Basalt

**Basalt Chat** — a ComfyUI node that runs [Basalt](https://basalt.jgulfo.com), a local LLM inference engine, right inside your ComfyUI workflow. The engine, its API server, and the Python dependencies are all bundled in this package: drop a `.basalt` model pack into `models/`, press **R**, and run. No manual configuration.

## What you get

- One node, **Basalt Chat**: send a system prompt and a text, get the model's reply.
- **Image questions**: connect an image (e.g. *LoadImage*) to the optional `image` input and ask about it; every frame of the batch is sent to the engine as a PNG part. Needs a model pack that carries a vision projector; text-only packs answer text-only.
- **Automatic model discovery**: every `.basalt` file in the package's `models/` folder shows up in the node's model dropdown. Drop or remove a file, press R (or reload), and the list refreshes.
- **Self-configuring**: a per-model config is generated on first run — the attention-cache format follows the model's architecture, vision is detected from the pack, and a 2 GiB RAM reserve is imposed. Nothing to tune.
- **Self-healing runs**: when the engine reports a fixable problem (a tuning argument the model does not support, a context window that does not fit), the node applies the fix and retries instead of failing.
- **Frees memory after every run**: the `unload` toggle (on by default) stops the engine once the reply is in, giving RAM and VRAM back to ComfyUI.
- **Optional external server**: set `base_url` to point the node at any Basalt server (for example a standalone Basalt install) instead of the bundled one.
- While the bundled engine runs, it also serves an OpenAI- and Anthropic-compatible API on `127.0.0.1:8090` for other local tools.

## Privacy

Everything stays on your machine: no telemetry, no accounts, no network calls except to the local engine. The node's log (`basalt.log`) keeps only the current run's startup and engine lines, with the home directory masked (`~` instead of a full user path), and never records prompt or reply content. The engine's own internal log goes to `~/.cache/basalt/<id>/engine.log` (load and kernel details, no chat content). Conversation content is not written to disk by default.

## Requirements

- Windows 10 1903+ x64 (the bundled engine is a Windows x64 binary).
- An NVIDIA Blackwell GPU (RTX 50 series, compute capability 12.0) — Basalt's hardware target. See Basalt's [platform notes](docs/platforms.md).
- Enough system RAM for the parts of a model that do not fit in VRAM (Basalt keeps mixture-of-experts weights in RAM). Model packs range from a few GB to tens of GB.
- ComfyUI — tested with the v0.48.0 Windows portable.

## Installation

### ComfyUI Manager (recommended)

Search for **Basalt Chat** in Manager, or use *Install via Git URL* with:

```
https://github.com/10skro/ComfyUI-Basalt
```

### Manual

The engine binary (`bin/basalt.exe`, ~198 MB) is stored with **Git LFS**:

```sh
cd ComfyUI/custom_nodes
git clone https://github.com/10skro/ComfyUI-Basalt
cd ComfyUI-Basalt
git lfs install
git lfs pull
```

Or download the repository as a **ZIP** (GitHub serves LFS files resolved inside the ZIP) and extract it into `custom_nodes/ComfyUI-Basalt`.

If `bin/basalt.exe` is only ~130 bytes, it is an LFS pointer: run `git lfs pull` inside the node's folder. The node reports this clearly on the first run if it happens.

Restart ComfyUI after installing.

## Quick start

1. Put a Basalt model pack (`.basalt`) into `ComfyUI/custom_nodes/ComfyUI-Basalt/models/`.
2. Press **R** (or reload the page): the model appears in the Basalt Chat node's dropdown.
3. Add the **Basalt Chat** node. Connect a text primitive (e.g. *PrimitiveStringMultiline*) to `text`, and optionally to `system_prompt`. To ask about an image, connect *LoadImage* to the optional `image` input (the model pack must carry a vision projector).
4. Connect the node's `text` output to a display node (e.g. *PreviewAny* or *SaveText*) so you can read the reply.
5. Queue the prompt. The first run starts the engine and loads the model (seconds to minutes depending on your memory); later runs are faster, and the engine unloads after each run by default.

An example workflow is bundled: `example_workflows/basalt_image_qa.json` shows up under *Browse Templates* → *Extensions* → *comfyui-basalt* — an image question (LoadImage + text → Basalt Chat → preview) ready to run.

## The node

| Setting | Default | What it does |
| --- | --- | --- |
| `image` (optional) | empty | Frames of an IMAGE tensor (e.g. from *LoadImage*) sent as PNG parts; needs a pack with a vision projector. |
| `model` | first pack | The `.basalt` pack to answer with. |
| `max_context` | 16384 | Context window written to the model's config; also guards the prompt client-side. |
| `max_tokens` | 0 | Maximum tokens to generate; 0 means the rest of the context. |
| `temperature` | 0.7 | Sampling temperature; 0 is greedy. |
| `seed` | 100 | Fixed seed for reproducible replies. |
| `reasoning_effort` | none | Reasoning effort, when the model supports one. |
| `unload` | on | Stop the engine after the reply so ComfyUI gets the memory back. |
| `base_url` (advanced) | empty | Use an external Basalt server instead of the bundled one. |
| `vision` (advanced) | auto | Follow the pack (dynamic when it carries a vision projector); `off` forces text-only. |
| `kv` (advanced) | auto | Attention-cache format; auto picks the format Basalt defaults to for the architecture. |

## Where to get model packs

Basalt model packs (`.basalt` files) come from the Basalt project: [basalt.jgulfo.com](https://basalt.jgulfo.com) and its [releases](https://github.com/jesdga95/basalt/releases). The engine reads the packs in place; nothing is unpacked.

## Troubleshooting

- **"Prompt has no outputs"** — the node's reply has nowhere to go: connect its `text` output to a display node.
- **Engine start errors about memory** — close other GPU-heavy applications; the engine needs VRAM for weights plus RAM for the experts. The node shrinks the context and retries automatically when the engine reports a shortfall.
- **`basalt.exe` missing or ~130 bytes** — Git LFS was not fetched: run `git lfs pull` in the node's folder, or re-download the ZIP.
- **Model missing from the dropdown** — check the file is in the package's `models/` folder, then press R.

## Credits and license

- The Basalt engine, server, and data are by [Jesǧs Gulfo](https://github.com/jesdga95/basalt), MIT licensed (bundled version: 0.7.3, Windows x64). See [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES) for the components Basalt itself builds on. Basalt's own documentation is included under [docs/](docs).
- This node package is MIT licensed — see [LICENSE](LICENSE).
- Not affiliated with ComfyUI.