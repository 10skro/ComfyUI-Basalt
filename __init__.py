import asyncio
import atexit
import base64
import importlib.util
import json
import os
import re
import subprocess
import sys
import threading
import time
from io import BytesIO
from pathlib import Path

import aiohttp
import numpy as np
from PIL import Image as PILImage

from comfy_api.latest import ComfyExtension, io, ui

PACKAGE_ROOT = Path(__file__).resolve().parent
CONFIG_PATH = PACKAGE_ROOT / "basalt_config.json"
ENGINE_BIN = PACKAGE_ROOT / "bin" / "basalt.exe"
LIBS_PATH = PACKAGE_ROOT / "libs"
ENGINE_LOG_PATH = PACKAGE_ROOT / "basalt.log"

STARTUP_TIMEOUT_SECONDS = 600
POLL_INTERVAL_SECONDS = 2
SOCK_READ_TIMEOUT_SECONDS = 1800

ENGINE_DEFAULTS = {"max-context": 131072, "kv": "int8", "resident-experts": False,
                   "ram-reserve-mib": 2048, "vram-reserve-mib": 700, "vram-elastic": False}

# Attention-cache (kv) formats per architecture, from Basalt's docs/models/index.md (--kv row):
# the first entry is the format new configs default to. int8 exists only for the Qwen families
# and Inkling 2; DeepSeek, Hy4, ERNIE and Gemma 4 take fp8 or fp16; GLM takes fp16 only.
KV_BY_ARCH = {"qwen4exp": ("int8", "fp16", "nvfp4", "q4_0", "k8v4", "k8v5"),
              "qwen35": ("int8", "fp16", "nvfp4", "k8v5"),
              "qwen35moe": ("int8", "fp16", "nvfp4", "k8v5"),
              "inkling2": ("int8", "fp16", "fp8", "nvfp4"),
              "deepseek41": ("fp8", "fp16"),
              "hy4flash": ("fp8", "fp16"),
              "ernie55": ("fp8", "fp16"),
              "gemma4": ("fp8", "fp16"),
              "glm5next": ("fp16",)}

# Architectures with an n-gram table — the only models Basalt's --ple-io applies to (docs
# configuration/index.md, ple-io row: "Qwen4-35B-A3B, DeepSeek and Hy4-flash"). On any other model
# the engine refuses the argument; the node drops it from configs and lets the engine defaults stand.
PLE_ARCHS = frozenset({"qwen4exp", "deepseek41", "hy4flash"})

# The engine's memory-shortfall line, e.g. "gemma4: --max-context 8192 needs 2103 MiB beside the
# weights for one conversation of the whole context, 440 MiB are free (...)". The node uses its own
# numbers to shrink max_context once instead of dying on a card that cannot hold the window.
_MEMORY_SHORTFALL = re.compile(r"needs (\d+) MiB beside the weights for one conversation of the "
                               r"whole context, (\d+) MiB are free")


def _kv_shortfall(message):
    """(needed, free) MiB from an engine memory-shortfall error, or None for any other failure."""
    match = _MEMORY_SHORTFALL.search(message)
    return (int(match.group(1)), int(match.group(2))) if match else None


# The engine's per-model argument check, e.g. "model 'Gemma 4 12B': ...: unknown argument: --ple-io".
# Some tuning arguments are personal to an architecture; the node drops the one the engine does not
# know for this model and retries instead of dying on it.
_UNKNOWN_ARGUMENT = re.compile(r"unknown argument: --([\w-]+)")

# Engine lines quote absolute paths (C:\Users\<name>\...); the log that ships with the package
# keeps the account name out of them.
_HOME_RE = re.compile(re.escape(str(Path.home())) + r"(?=$|[\\/])", re.IGNORECASE)


def _pump_log(pipe, log):
    """Copy the engine server's stdout into basalt.log, masking home paths. Runs as a daemon
    thread and ends when the engine closes the pipe."""
    try:
        for raw in iter(pipe.readline, b""):
            log.write(_HOME_RE.sub("~", raw.decode("utf-8", errors="replace")).encode("utf-8"))
            log.flush()
    finally:
        pipe.close()
        log.close()


class ManagedBasaltServer:
    """The Basalt engine bundled in this package, launched on first use with one model's config."""

    def __init__(self):
        self.lock = threading.Lock()
        self.process = None
        self.running_config = None
        self.config_mtime = None
        atexit.register(self.stop)

    def stop(self):
        process = self.process
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()

    @staticmethod
    def _log_tail():
        """The engine's own error lines from the last part of basalt.log, reported inline so a
        failed run explains itself without opening the log."""
        try:
            lines = ENGINE_LOG_PATH.read_text(encoding="utf-8", errors="replace").splitlines()[-40:]
        except OSError:
            return f"see {ENGINE_LOG_PATH}"
        errors = [line.strip() for line in lines if "error" in line.lower()]
        return " | ".join(errors[-5:]) if errors else f"see {ENGINE_LOG_PATH}"

    async def ensure(self, config_path):
        with self.lock:
            if self.process is not None and self.process.poll() is not None:
                self.process = None                      # the previous run's engine died; a retry starts fresh
                self.running_config = None
            if self.process is not None and self.process.poll() is None:
                if self.running_config == str(config_path) and self._config_mtime(config_path) == self.config_mtime:
                    if await self._ready(config_path):
                        return self._url(config_path)
                else:
                    self.stop()
                    self.process = None
                    self.running_config = None
            if self.process is None:
                self._launch(config_path)
            deadline = time.monotonic() + STARTUP_TIMEOUT_SECONDS
            while time.monotonic() < deadline:
                if await self._ready(config_path):
                    return self._url(config_path)
                if self.process.poll() is not None:
                    raise RuntimeError(
                        f"The bundled Basalt engine exited with code {self.process.returncode}; "
                        f"{self._log_tail()}"
                    )
                await asyncio.sleep(POLL_INTERVAL_SECONDS)
            raise RuntimeError(
                f"The bundled Basalt engine did not become ready within {STARTUP_TIMEOUT_SECONDS}s; see {ENGINE_LOG_PATH}"
            )

    def _url(self, config_path):
        config = _read_json(config_path)
        server = config.get("server")
        if not isinstance(server, dict) or "port" not in server:
            raise ValueError(f"{config_path}: missing the server.port section Basalt needs; "
                             f"it is rebuilt on the next config sync")
        return f"http://127.0.0.1:{server['port']}"

    def _config_mtime(self, config_path):
        return Path(config_path).stat().st_mtime_ns

    def _launch(self, config_path):
        if not ENGINE_BIN.exists() or ENGINE_BIN.stat().st_size < 1_000_000:
            raise RuntimeError(
                f"{ENGINE_BIN} is missing or is a Git LFS pointer (~130 bytes): install Git LFS "
                f"and run 'git lfs pull' inside the node's folder, or re-download the repository "
                f"as a ZIP and replace the folder"
            )
        log = ENGINE_LOG_PATH.open("wb")             # one run's log; stale lines do not outlive a fix
        self.running_config = str(config_path)
        self.process = subprocess.Popen(
            [sys.executable, str(PACKAGE_ROOT / "server_boot.py"),
             "--engine-bin", str(ENGINE_BIN), "--config", str(config_path),
             "--totals-file", "none"],
            cwd=str(PACKAGE_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        threading.Thread(target=_pump_log, args=(self.process.stdout, log), daemon=True).start()
        self.config_mtime = self._config_mtime(config_path)

    async def _ready(self, config_path):
        timeout = aiohttp.ClientTimeout(total=5, sock_connect=5, sock_read=5)
        try:
            async with aiohttp.ClientSession(timeout=timeout) as session:
                async with session.get(f"{self._url(config_path)}/health") as response:
                    if response.status != 200:
                        return False
                    return bool((await response.json()).get("loaded"))
        except (aiohttp.ClientError, TimeoutError):
            return False


async def _model_ids(base_url):
    """Model ids served by a Basalt server; None when the server is unreachable."""
    timeout = aiohttp.ClientTimeout(total=10, sock_connect=10, sock_read=10)
    try:
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.get(f"{base_url}/v1/models") as response:
                if response.status != 200:
                    return None
                return [entry["id"] for entry in (await response.json())["data"]]
    except (aiohttp.ClientError, TimeoutError):
        return None


def _discover_models():
    """[(alias, path, arch, has_vision)] for every .basalt file in models/: the alias from the file's
    meta name, the arch from its meta (the embedded GGUF header when the meta omits it), and whether
    the pack carries a vision projector.

    Two files sharing a meta name would be indistinguishable to the router, so the later one
    falls back to its file stem. A partially copied file has no readable header and is skipped.
    """
    spec = importlib.util.spec_from_file_location("basalt_model_file", PACKAGE_ROOT / "tools" / "model_file.py")
    model_file_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(model_file_module)
    discovered = []
    seen = set()
    for path in sorted((PACKAGE_ROOT / "models").glob("*.basalt")):
        try:
            model_file = model_file_module.ModelFile(str(path))
            meta = json.loads(model_file.read("meta"))
            alias = meta.get("name") or path.stem
            gguf_kv = meta.get("gguf_kv")
            arch = meta.get("arch") or (gguf_kv.get("general.architecture")
                                        if isinstance(gguf_kv, dict) else None)
            has_vision = "vision/mmproj" in model_file.names()
        except (OSError, ValueError, KeyError):
            continue
        if alias in seen:
            alias = path.stem
        seen.add(alias)
        discovered.append((alias, path, arch, has_vision))
    return discovered


def _slug(name):
    return "".join(c if c.isalnum() or c in ".-" else "_" for c in name.lower())


def _model_config_path(alias):
    """The per-model Basalt config file, named after the model like the installed panel's profiles."""
    return PACKAGE_ROOT / f"basalt_config.{_slug(alias)}.json"


def _read_json(path):
    try:
        with path.open() as handle:
            value = json.load(handle)
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def _sync_model_configs():
    """Create or refresh one Basalt config file per .basalt file in models/, and return their aliases.

    models/ is the source of truth. Each file keeps its model's tuning (from the previous per-model
    file, the old single basalt_config.json or a sibling model's config) so the bundled engine can
    be launched per model with --config <that file>; a model with no tuning history starts from the
    engine's own defaults. The engine window is written per run by the node, so max-context is not
    carried over, and every config gets an attention-cache format its architecture supports.
    """
    legacy = _read_json(CONFIG_PATH)
    legacy_entries = {Path(str(e["model"])).name: e for e in legacy.get("models", [])
                      if isinstance(e, dict) and e.get("model")}
    legacy_template = {k: v for k, v in next(iter(legacy_entries.values()), {}).items()
                       if k not in ("model", "alias")}
    legacy_engine = {k: v for k, v in legacy.get("engine", {}).items() if k != "max-context"} \
        if isinstance(legacy.get("engine"), dict) else {}
    found = _discover_models()
    keep = set()
    for alias, path, arch, has_vision in found:
        cfg_path = _model_config_path(alias)
        old = _read_json(cfg_path)
        entry_old = next((e for e in old.get("models", []) if isinstance(e, dict)), {})
        tuning = ({k: v for k, v in entry_old.items() if k not in ("model", "alias")}
                  or {k: v for k, v in legacy_entries.get(path.name, {}).items()
                      if k not in ("model", "alias")}
                  or legacy_template)
        if not tuning:
            for other_alias, _, _, _ in found:
                if other_alias == alias:
                    continue
                other = next((e for e in _read_json(_model_config_path(other_alias)).get("models", [])
                              if isinstance(e, dict)), {})
                tuning = {k: v for k, v in other.items() if k not in ("model", "alias")}
                if tuning:
                    break
        if not tuning:
            tuning = {}   # engine defaults: per-model arguments are personal, a new model starts clean
        if has_vision:
            tuning.setdefault("vision", "dynamic")
        else:
            tuning = {k: v for k, v in tuning.items() if k != "vision"}   # text-only pack: the engine refuses --vision
        if arch not in PLE_ARCHS:
            tuning.pop("ple-io", None)   # no n-gram table: the engine refuses --ple-io on this model
        engine = dict(ENGINE_DEFAULTS)
        engine.update(legacy_engine)
        if isinstance(old.get("engine"), dict):
            engine.update({k: v for k, v in old["engine"].items() if k != "max-context"})
        supported = KV_BY_ARCH.get(arch, ("fp16",))
        if engine.get("kv") not in supported:
            engine["kv"] = supported[0]
        server = {"host": "127.0.0.1", "port": 8090, "debug": False, "request-lines": False, "lazy": False}
        if isinstance(old.get("server"), dict):
            server.update(old["server"])
        config = {"version": 2,
                  "models": [{"model": f"models/{path.name}", "alias": alias, **tuning}],
                  "server": server,
                  "engine": engine}
        text = json.dumps(config, indent=2) + "\n"
        if not cfg_path.exists() or cfg_path.read_text() != text:
            cfg_path.write_text(text)
        keep.add(cfg_path)
    for stale in PACKAGE_ROOT.glob("basalt_config.*.json"):
        if stale not in keep:
            stale.unlink()
    if CONFIG_PATH.exists():
        CONFIG_PATH.unlink()
    return [alias for alias, _, _, _ in found]


def _drop_tuning_key(alias, key):
    """Remove one tuning key the engine does not know for this model; True when a key was removed."""
    cfg_path = _model_config_path(alias)
    config = _read_json(cfg_path)
    entry = next((e for e in config.get("models", []) if isinstance(e, dict)), None)
    if entry is None or key not in entry:
        return False
    entry.pop(key)
    cfg_path.write_text(json.dumps(config, indent=2) + "\n")
    return True


def _apply_run_settings(alias, max_context, vision, kv):
    """Point the selected model's config at this request: the engine window, the vision mode and the
    attention-cache format. All three are fixed at engine launch, so a changed value also trips the
    mtime check that restarts a running engine."""
    cfg_path = _model_config_path(alias)
    config = _read_json(cfg_path)
    if not config.get("models") or not isinstance(config.get("server"), dict):
        _sync_model_configs()          # trimmed or damaged file: rebuild the full structure first
        config = _read_json(cfg_path)
    arch, has_vision = next(((arch, has_vision) for found_alias, _, arch, has_vision
                             in _discover_models() if found_alias == alias), (None, False))
    supported = KV_BY_ARCH.get(arch, ("fp16",))
    if kv == "auto":
        wanted_kv = supported[0]
    elif kv in supported:
        wanted_kv = kv
    else:
        raise ValueError(f"The {arch or 'model'} architecture supports "
                         f"{' or '.join(supported)} attention caches; 'kv' is set to {kv!r}, "
                         f"which the engine would refuse for this model.")
    before = json.dumps(config, indent=2) + "\n"
    engine = config.setdefault("engine", dict(ENGINE_DEFAULTS))
    if engine.get("max-context") != max_context:
        engine["max-context"] = max_context
    if engine.get("kv") != wanted_kv:
        engine["kv"] = wanted_kv
    entry = next((e for e in config.get("models", []) if isinstance(e, dict)), None)
    if entry is not None:
        if vision == "off" or (vision == "auto" and not has_vision):
            entry.pop("vision", None)
        elif vision == "auto" and has_vision:
            entry.setdefault("vision", "dynamic")
    text = json.dumps(config, indent=2) + "\n"
    if text != before:
        cfg_path.write_text(text)


async def _prompt_tokens(base_url, prompt_text):
    """Token count of the prompt via Basalt /tokenize; None when the endpoint is unavailable."""
    timeout = aiohttp.ClientTimeout(total=60, sock_connect=30, sock_read=60)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        async with session.post(f"{base_url}/tokenize",
                                json={"content": prompt_text, "parse_special": False}) as response:
            if response.status != 200:
                return None
            return len((await response.json())["tokens"])


def _message_text(message):
    """A message's text for the token guard; image parts contribute none."""
    content = message["content"]
    if isinstance(content, str):
        return content
    return "\n".join(part.get("text", "") for part in content if part.get("type") == "text")


def _image_parts(image):
    """One OpenAI image_url part per frame of a ComfyUI IMAGE tensor ([B,H,W,C], 0..1), as PNG data URLs:
    the engine's image policy accepts data: URLs from any client."""
    frames = (image.cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
    parts = []
    for frame in frames:
        buffer = BytesIO()
        PILImage.fromarray(frame).save(buffer, format="PNG")
        data = base64.b64encode(buffer.getvalue()).decode()
        parts.append({"type": "image_url", "image_url": {"url": "data:image/png;base64," + data}})
    return parts


_MODEL_ALIASES = _sync_model_configs()
_SERVER = ManagedBasaltServer()


class BasaltChat(io.ComfyNode):
    """Single-shot chat completion against the Basalt engine bundled in this package."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        discovered = [alias for alias, _, _, _ in _discover_models()]
        return io.Schema(
            node_id="BasaltChat",
            display_name="Basalt Chat",
            category="basalt",
            description="Send a system prompt, a text and optionally an image to the Basalt engine bundled "
                        "in this package and return the LLM reply.",
            search_aliases=["basalt", "llm", "chat", "text generation", "openai"],
            inputs=[
                io.Custom("STRING").Input("system_prompt",
                                          tooltip="System prompt as a string input (e.g. from PrimitiveStringMultiline). "
                                                  "Connect an empty primitive when no system message is needed."),
                io.Custom("STRING").Input("text",
                                          tooltip="User message as a string input (e.g. from PrimitiveStringMultiline)."),
                io.Image.Input("image", optional=True,
                               tooltip="Optional image for the question: every frame of the IMAGE batch is sent to "
                                       "the engine as a PNG content part. Needs a model pack that carries a vision "
                                       "projector; a text-only pack has no image encoder."),
                io.Float.Input("temperature", default=0.7, min=0.0, max=2.0, step=0.05,
                               tooltip="Sampling temperature. 0 is greedy."),
                io.Int.Input("seed", default=100, min=0, max=0xFFFFFFFFFFFFFFFF,
                             control_after_generate=io.ControlAfterGenerate.fixed,
                             tooltip="Seed for a reproducible sampled reply. Fixed: every run uses this value."),
                io.Combo.Input("model",
                               options=discovered,
                               default=discovered[0] if discovered else "",
                               tooltip="The model to answer: one entry per .basalt file in the package's models/ "
                                       "folder, named from the file's metadata (its filename when two files share "
                                       "the same name). The list rescans models/ on every schema fetch: drop or "
                                       "remove a file, then press R or reload to refresh it. With an external "
                                       "base_url, Basalt resolves any name to the server's model."),
                 io.Int.Input("max_context", default=16384, min=256, max=1048576,
                               tooltip="Context window in tokens. For the bundled engine it is written to "
                                       "the selected model's config file and applied when the engine starts; a running engine "
                                       "is restarted to apply a change. It also guards the prompt client-side: "
                                       "the node errors when the prompt plus max_tokens exceeds it. When the card "
                                       "cannot hold the window, the engine's own free-memory report shrinks it "
                                       "once and the run proceeds at that size. With an external base_url it "
                                       "only guards."),
                io.Int.Input("max_tokens", default=0, min=0, max=1048576,
                             tooltip="Maximum tokens to generate. 0 means the rest of the context."),
                io.Combo.Input("reasoning_effort", default="none",
                               options=["none", "low", "medium", "high", "xhigh", "max"],
                               tooltip="Reasoning effort of the Basalt model. Efforts supported vary per model."),
                  io.Boolean.Input("unload", default=True,
                                   label_on="unload after run", label_off="keep engine",
                                   tooltip="On (default): stop the bundled engine once the reply is in, so ComfyUI "
                                           "gets the RAM and VRAM back. The next run starts a fresh engine that "
                                           "re-reads the selected model's config file, including this node's "
                                           "max_context. Off: keep the engine loaded between runs. Ignored with "
                                           "an external base_url."),
                io.String.Input("base_url", multiline=False, default="", advanced=True,
                                tooltip="Leave empty for the Basalt engine bundled in this package. "
                                        "Set e.g. http://127.0.0.1:8080 to use an external Basalt server."),
                 io.Combo.Input("vision", default="auto", advanced=True,
                                options=["auto", "off"],
                                tooltip="Vision for the selected model. 'auto' follows the pack: dynamic when "
                                        "it carries a vision projector, dropped for text-only packs (the engine "
                                        "refuses --vision there). 'off' forces text-only."),
                 io.Combo.Input("kv", default="auto", advanced=True,
                                options=["auto", "int8", "fp8", "fp16"],
                                tooltip="Attention-cache format for the selected model. 'auto' picks what Basalt "
                                        "defaults to for the model's architecture (int8 for the Qwen families, "
                                        "fp8 for DeepSeek, Hy4, ERNIE and Gemma 4, fp16 elsewhere). An explicit "
                                        "choice is refused when the architecture does not support it."),
            ],
            outputs=[io.String.Output(display_name="text")],
        )

    @classmethod
    async def execute(cls, system_prompt, text, temperature, seed, model, max_context,
                      base_url, max_tokens, reasoning_effort, vision, kv, unload, image=None) -> io.NodeOutput:
        global _MODEL_ALIASES
        if not text:
            raise ValueError("Connect a string input (e.g. PrimitiveStringMultiline) to 'text'.")
        if base_url:
            url = base_url.rstrip("/")
        else:
            _MODEL_ALIASES = _sync_model_configs()   # models/ dropped or removed shows up after R or a reload
            if not _MODEL_ALIASES:
                raise ValueError("No .basalt model found in models/ — drop one there, then press R or reload.")
            if model not in _MODEL_ALIASES:
                raise ValueError(f"Model {model!r} is not in models/ anymore; pick a model in the dropdown "
                                 f"(press R or reload to refresh the list).")
            _apply_run_settings(model, max_context, vision, kv)
            cfg_path = _model_config_path(model)
            for _ in range(4):   # the engine reports one fixable problem per run; each pass applies one
                try:
                    url = await _SERVER.ensure(cfg_path)
                    break
                except RuntimeError as failure:
                    message = str(failure)
                    shortfall = _kv_shortfall(message)
                    if shortfall is not None:
                        max_context = max(1024, int(max_context * shortfall[1] / shortfall[0]) // 1024 * 1024)
                        _apply_run_settings(model, max_context, vision, kv)   # take the room the engine reported
                        continue
                    unknown = _UNKNOWN_ARGUMENT.search(message)
                    if unknown is not None and _drop_tuning_key(model, unknown.group(1)):
                        continue
                    raise
            else:
                raise RuntimeError("The bundled Basalt engine kept failing after the node's automatic "
                                   f"retries; see {ENGINE_LOG_PATH}")

        try:
            messages = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            if image is not None:
                messages.append({"role": "user",
                                 "content": _image_parts(image) + [{"type": "text", "text": text}]})
            else:
                messages.append({"role": "user", "content": text})

            prompt_tokens = await _prompt_tokens(url, "\n".join(_message_text(message) for message in messages))
            budget = max_context - (max_tokens if max_tokens > 0 else 0)
            if prompt_tokens is not None and prompt_tokens > budget:
                raise ValueError(
                    f"Prompt is about {prompt_tokens} tokens but max_context {max_context} leaves {budget} "
                    f"tokens for it once max_tokens {max_tokens} is reserved. Lower the text or raise max_context."
                )

            payload = {
                "messages": messages,
                "temperature": temperature,
                "seed": seed,
                "max_tokens": max_tokens,
                "reasoning_effort": reasoning_effort,
                "max_context": max_context,
            }
            if model:
                payload["model"] = model

            timeout = aiohttp.ClientTimeout(total=None, sock_connect=30, sock_read=SOCK_READ_TIMEOUT_SECONDS)
            async with aiohttp.ClientSession(timeout=timeout) as session:
                async with session.post(f"{url}/v1/chat/completions", json=payload) as response:
                    body = await response.text()
            if response.status != 200:
                detail = body[:500]
                if response.status in (400, 404) and "model" in detail:
                    ids = await _model_ids(url)
                    if ids:
                        detail = f"{detail} Available models: {', '.join(ids)}."
                raise RuntimeError(f"Basalt returned HTTP {response.status}: {detail}")

            data = json.loads(body)
            try:
                reply = data["choices"][0]["message"]["content"]
            except (KeyError, IndexError, TypeError):
                raise RuntimeError(f"Unexpected Basalt response: {body[:500]}") from None
        finally:
            if unload and not base_url:
                _SERVER.stop()
        return io.NodeOutput(reply or "", ui=ui.PreviewText(reply or "", cls=cls))


class BasaltExtension(ComfyExtension):
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [BasaltChat]


async def comfy_entrypoint() -> BasaltExtension:
    return BasaltExtension()
