"""Run the four main GNM examples and optional video and animation extras in a private host.

Use the test host's Python with --host pointing to a clean source checkout and
--samples pointing to the licensed First-Take directory. No packages are installed.
Each run gets a separate copy of the host code and plugin, inputs, outputs and logs.
"""

import argparse
import ast
import asyncio
import csv
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path, PureWindowsPath
import re
import runpy
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid


# The host can run this script with -I and only the installed node pack.
# Do not put the developer's engine directory on the host import path.
def stream_sha256(file):
    h = hashlib.sha256()
    for block in iter(lambda: file.read(1024 * 1024), b""):
        h.update(block)
    return h.hexdigest()


ROOT = Path(__file__).resolve().parents[1]
HOST_DIRS = ("alembic_db", "api_server", "app", "blueprints", "comfy", "comfy_api",
             "comfy_api_nodes", "comfy_config", "comfy_execution", "comfy_extras", "middleware", "utils")
IGNORE = shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo", "*.log", ".git", "*.tmp", "*.part",
                                "*.nbc", "*.nbi", "roadmap.md", ".env", "studio.json", "diagnostics.txt")
ADDRESS = "127.0.0.1"
MEDIA_CASES = (("hd", 1920, 1080, 16), ("uhd", 3840, 2160, 8))
TENSOR_DEVICES = ("tensor", "tensor_exact")
CUDA_FP32_DEVICES = ("cuda", "cuda_base")
CUDA_DEVICES = ("cuda", *TENSOR_DEVICES, "cuda_base")


def check_prediction(meta, device, count):
    """A device choice alone never proves the backend that delivered the result."""
    if device not in TENSOR_DEVICES:
        expected = "CUDA FP32" if device in CUDA_FP32_DEVICES else {"gpu": "LiteRT WebGPU"}.get(device, "LiteRT CPU")
        assert meta["prediction"] == expected
        if device == "cuda_base":
            assert meta["cuda_fused_graph"] is False
        return None
    status = meta["tensor_core"]
    if "cuda_fused_graph" in meta and "fused_graph" in status:
        assert type(meta["cuda_fused_graph"]) is bool and meta["cuda_fused_graph"] == status["fused_graph"]
    tc, fp = status["tensor_frames"], status["fp32_frames"]
    assert status["requested"] == device and status["exact"] == (device == "tensor_exact")
    assert min(tc, fp) >= 0 and tc + fp == count == status["predicted_frames"]
    actual = ("CUDA Tensor Core + CUDA FP32" if tc and fp else "CUDA Tensor Core" if tc else "CUDA FP32")
    assert actual == meta["prediction"] == status["backend_name"]
    assert 0 <= status["checks"] <= count
    if not status.get("fallback_reason"):
        assert status["checks"] > 0
        if status["exact"]:
            assert status["checks"] == count
    return status


def local_only(event, args):
    if event in ("socket.connect", "socket.sendto", "socket.bind"):
        address = args[-1][0]
    elif event in ("socket.getaddrinfo", "socket.gethostbyname", "socket.gethostbyaddr"):
        address = args[0]
    else:
        return
    if address not in (ADDRESS, "::1", "localhost", None):
        print("External network denied by test guard", event, file=sys.stderr, flush=True)
        raise PermissionError("Only loopback is allowed in the local queue test")


def available_port():
    # A Windows outbound connection can take a port chosen by bind(0)
    # before the test host finishes importing torch. Prefer a local port
    # outside the normal Windows ephemeral range. Never stop other services.
    for _ in range(16):
        port = 27000 + uuid.uuid4().int % 16000
        try:
            with socket.socket() as sock:
                sock.bind((ADDRESS, port))
                sock.listen(1)
            return port
        except OSError:
            continue
    raise RuntimeError("No free local test port, specify --port")


def isolate(run):
    sys.addaudithook(local_only)
    cache = run / "cache"
    cache.mkdir(exist_ok=True)
    os.environ.update(
        HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", DO_NOT_TRACK="1",
        TRANSFORMERS_OFFLINE="1", GRADIO_ANALYTICS_ENABLED="False", OTEL_SDK_DISABLED="true",
        PIP_DISABLE_PIP_VERSION_CHECK="1", PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1",
        NO_PROXY="127.0.0.1,localhost,::1", OPENBLAS_NUM_THREADS="2", PYTHONUTF8="1",
        HTTP_PROXY="http://127.0.0.1:1", HTTPS_PROXY="http://127.0.0.1:1",
    )
    for name in ("TMPDIR", "TEMP", "TMP", "NUMBA_CACHE_DIR", "TORCH_HOME", "HF_HOME",
                 "XDG_CACHE_HOME", "MPLCONFIGDIR", "TORCHINDUCTOR_CACHE_DIR",
                 "CUDA_CACHE_PATH", "TRITON_CACHE_DIR", "CUPY_CACHE_DIR"):
        os.environ[name] = str(cache)
    tempfile.tempdir = str(cache)


def package_version(package):
    """Log the tested versions without importing plugins into the test driver."""
    package = node_root(package)
    tree = ast.parse((package / "__init__.py").read_text("utf-8-sig"))
    for statement in tree.body:
        if (isinstance(statement, ast.Assign) and isinstance(statement.value, ast.Constant)
                and any(isinstance(t, ast.Name) and t.id == "__version__" for t in statement.targets)):
            return statement.value.value
    return None


def node_root(package):
    """Registry keeps a root entry point. Release ZIP has a flattened node."""
    inner = package / "ComfyUI_GNM"
    return inner if (inner / "nodes.py").is_file() else package


def host_plugin(host):
    folder = host / "custom_nodes"
    return folder / ("gnm-t8" if (folder / "gnm-t8").is_dir() else "ComfyUI_GNM")


def prepare(args, run):
    host = args.host.resolve()
    copy = run / "host"
    copy.mkdir()
    for folder in HOST_DIRS:
        if (host / folder).is_dir():
            shutil.copytree(host / folder, copy / folder, ignore=IGNORE)
    for item in (*host.glob("*.py"), host / "requirements.txt", host / "LICENSE",
                 host / "alembic.ini", host / "default_workflow.json"):
        if item.is_file():
            shutil.copy2(item, copy)
    for folder in ("user", "input", "output", "models/gnm", "custom_nodes"):
        (copy / folder).mkdir(parents=True)
    nested = node_root(args.package) != args.package
    plugin = copy / "custom_nodes" / ("gnm-t8" if nested else "ComfyUI_GNM")
    shutil.copytree(args.package, plugin, ignore=IGNORE)
    if not (plugin / "gnmstudio").is_dir() and args.package.resolve() == ROOT / "ComfyUI_GNM":
        shutil.copytree(ROOT / "gnmstudio", plugin / "gnmstudio", ignore=IGNORE)
    if not (plugin / "gnmstudio/api.py").is_file():
        raise FileNotFoundError("Test plugin must have its own gnmstudio/api.py")
    # Pin the exact tested source and runtime without recording local paths.
    manifest = {}
    for path in sorted(plugin.rglob("*")):
        if path.is_file():
            with path.open("rb") as file:
                manifest[path.relative_to(plugin).as_posix()] = stream_sha256(file)
    (run / "plugin-sha256.json").write_text(json.dumps(manifest, indent=2), "utf8")
    versions = {"python": sys.version.split()[0], "ComfyUI_GNM": package_version(plugin),
                "gnmstudio": package_version(plugin / "gnmstudio")}
    for library in ("torch", "comfyui-frontend-package", "numpy", "scipy", "ai-edge-litert",
                    "av", "jax", "optax", "numba", "llvmlite"):
        try:
            versions[library] = importlib.metadata.version(library)
        except importlib.metadata.PackageNotFoundError:
            versions[library] = None
    (run / "environment.json").write_text(json.dumps(versions, indent=2), "utf8")
    if args.mixed or args.cuda_host:
        fixture = copy / "custom_nodes/GNMSamplerFixture"
        fixture.mkdir()
        source = "comfy_queue_cuda_fixture.py" if args.cuda_host else "comfy_sampler_fixture.py"
        shutil.copy2(Path(__file__).with_name(source), fixture / "__init__.py")
        if args.cuda_host:
            (run / "cuda-host").touch()
    shutil.copytree(plugin / "example_workflows", copy / "user/default/workflows")
    for path in (node_root(plugin) / "extras").glob("*.json"):
        dest = copy / "user/default/workflows" / path.name
        if dest.exists() and dest.read_bytes() != path.read_bytes():
            raise ValueError("Conflicting workflow " + path.name)
        shutil.copy2(path, dest)
    roots = [args.models.resolve()]
    fixture = run / "模型 副本"
    for group in ("v4_0/openxr/mapper", "v4_0/glr/edge_xxs"):
        folder = roots[0] / group
        if not all((folder / name).is_file() for name in ("model.tflite", "metadata.json")):
            continue
        # Never write to a shared model directory when checking reloads.
        local = fixture / group
        local.mkdir(parents=True)
        for name in ("model.tflite", "metadata.json"):
            shutil.copy2(folder / name, local / name)
        if group.endswith("edge_xxs"):
            (local / "000-other-export.tflite").write_bytes(b"test only: unrelated data")
            # The isolated model selection cannot borrow YuNet from "auto".
            # Exercise the same external layout as a clean Registry install.
            aux = Path("opencv/yunet/face_detection_yunet_2023mar.onnx")
            candidates = [roots[0] / aux, roots[0] / aux.name, roots[0] / "yunet" / aux.name,
                          roots[0].parent / aux if roots[0].name == "v4_0" else roots[0] / "GNM-Comfy" / aux]
            install = roots[0].parent
            if (roots[0].name.casefold() == "models" and (install / "gnm-release.json").is_file()
                    and (install / "GNM-Studio.exe").is_file()):
                candidates.append(install / "gnmstudio/yunet" / aux.name)
            original = next((p for p in candidates if p.is_file()), None)
            if original is not None:
                (fixture / aux).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(original, fixture / aux)
    if fixture.exists():
        roots.append(fixture)
    (copy / "extra_model_paths.yaml").write_text(json.dumps({
        "test_gnm": {"gnm": "\n".join(r.as_posix() for r in roots)}}), encoding="utf8")

    if args.practice is not None:
        copy_practice(args.practice, copy)
        return copy

    from PIL import Image
    with Image.open(args.samples / "portrait.jpg") as photo:
        photo.convert("RGB").save(copy / "input" / "portrait.png")
    video = args.samples / "source.mp4"
    shutil.copy2(video, copy / "input/silent.mp4")
    # A short burst followed by silence, repeated every second, permits timing checks.
    for target, copies in (("performance.mp4", 1), ("stress.mp4", args.loops)):
        if not copies:
            continue
        subprocess.run([args.ffmpeg, "-nostdin", "-loglevel", "error", "-stream_loop", str(copies - 1),
                        "-i", str(video), "-f", "lavfi", "-i",
                        f"sine=frequency=440:sample_rate=48000:duration={15 * copies}",
                        "-af", "volume=0:enable='gte(mod(t,1),0.24)'", "-map", "0:v", "-map", "1:a",
                        "-c:v", "copy", "-c:a", "aac", str(copy / "input" / target)], check=True)
    if args.media:
        make_media(args.ffmpeg, video, copy / "input")
    if args.repair or (args.serve and (node_root(plugin) / "extras/06_RepairShot.json").is_file()):
        # The two licensed synthetic people change sides at the cut. First
        # track the left face in both shots, then correct only the second.
        subprocess.run([args.ffmpeg, "-nostdin", "-loglevel", "error", "-i", str(video),
                        "-filter_complex", "[0:v]trim=start_frame=95:end_frame=105,setpts=PTS-STARTPTS,"
                        "split=2[left][back];[back]reverse[right];[left][right]hstack=inputs=2[v]",
                        "-map", "[v]", "-an", "-c:v", "libx264", "-threads:v", "1", "-crf", "16",
                        "-pix_fmt", "yuv420p", str(copy / "input/dual.mp4")], check=True)
    return copy


def copy_practice(practice, host):
    """Load only the packaged graphs and their public training media."""
    workflows = host / "user/default/workflows"
    graphs = {p.name: p for p in workflows.glob("*.json")}
    if len(graphs) not in (6, 8) or set(graphs) != {p.name for p in practice.glob("*.json")}:
        raise ValueError("Choose the matching example workflows folder")
    for name, path in graphs.items():
        if path.read_bytes() != (practice / name).read_bytes():
            raise ValueError("Different example workflow: " + name)
    for name in ("portrait.png", "performance.mp4", "audio-test.mp4", "dual.mp4"):
        src = practice / "素材" / name
        with src.open("rb") as f, (host / "input" / name).open("xb") as target:
            shutil.copyfileobj(f, target)


def make_media(ffmpeg, source, folder):
    """Local resolution, timestamps and audio fixtures, generated from the sample."""
    base = [ffmpeg, "-nostdin", "-loglevel", "error"]
    video = ["-c:v", "libx264", "-preset", "veryfast", "-threads:v", "4", "-pix_fmt", "yuv420p"]
    for label, width, height, length in MEDIA_CASES:
        filters = (f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
                   f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2")
        subprocess.run([*base, "-i", str(source), "-vf", filters, "-frames:v", str(length), "-an",
                        *video, str(folder / (label + ".mp4"))], check=True)
    # Matroska's millisecond audio timestamps cannot represent every PCM
    # packet boundary exactly. Use two distinct tones to detect channel swaps.
    subprocess.run([*base, "-t", "2", "-i", str(source), "-f", "lavfi", "-i",
                    "aevalsrc=0.125*sin(2*PI*997*t)|0.125*sin(2*PI*431*t):s=48000:d=2",
                    "-map", "0:v", "-map", "1:a", "-c:a", "pcm_s16le", *video,
                    str(folder / "pcm.mkv")], check=True)
    subprocess.run([*base, "-t", "2", "-i", str(source), "-f", "lavfi", "-i",
                    "sine=frequency=440:sample_rate=44100:duration=1.7", "-map", "0:v", "-map", "1:a",
                    "-af", "volume=0:enable='gte(mod(t,1),0.24)',asetpts=PTS+0.3/TB", "-ac", "2", "-c:a", "aac",
                    # The 180/20ms cadence creates duplicate frame numbers if a
                    # consumer reconstructs frame indices by rounding PTS * fps.
                    "-vf", "settb=1/1000,setpts='PTS+80*mod(N,2)'", "-vsync", "vfr",
                    "-enc_time_base:v", "1/1000", "-video_track_timescale", "90000", "-bf", "0",
                    *video, str(folder / "vfr.mp4")], check=True)


def serve(run, port):
    isolate(run)
    host = run / "host"
    os.chdir(host)
    sys.path.insert(0, str(host))
    sys.argv[:] = ["main.py", "--offline", "--disable-assets", "--disable-auto-launch",
                   "--disable-product-tips", "--listen", ADDRESS, "--port", str(port),
                   "--base-directory", str(host), "--user-directory", str(host / "user")]
    if not (run / "cuda-host").exists():
        sys.argv.append("--cpu")
    if (run / "deterministic").exists():
        sys.argv.append("--deterministic")
    sys.argv.append("--disable-all-custom-nodes")
    if not (run / "native-only").exists():
        sys.argv.extend(["--whitelist-custom-nodes", host_plugin(host).name])
        if (host / "custom_nodes/GNMSamplerFixture").is_dir():
            sys.argv.append("GNMSamplerFixture")
    runpy.run_path(str(host / "main.py"), run_name="__main__")


class Queue:
    def __init__(self, port, run, process=None):
        self.base = f"http://{ADDRESS}:{port}"
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self.run = run
        self.host = run / "host"
        self.plugin = host_plugin(self.host)
        self.files = self.host / "output/GNM"
        self.process = process
        self.client = str(uuid.uuid4())
        self.descriptions = {}
        self.measurements = {}
        self.worker = None
        self.peaks = {}

    def sample_memory(self):
        if self.process is None:
            return {}
        if self.worker is None:
            import psutil
            launcher = psutil.Process(self.process.pid)
            self.worker = next((p for p in launcher.children() if "_host" in p.cmdline()), launcher)
        mem = self.worker.memory_info()
        values = {}
        for key in ("rss", "private", "peak_wset"):
            if hasattr(mem, key):
                value = round(getattr(mem, key) / 2**20, 1)
                values[key + "_MiB"] = value
                if key != "peak_wset":
                    field = "sampled_max_" + key + "_MiB"
                    self.peaks[field] = max(self.peaks.get(field, 0), value)
        return values

    def record(self, name, **values):
        if self.process is not None:
            values.update(self.sample_memory())
            values.update(self.peaks)
            self.peaks.clear()
            if shutil.which("nvidia-smi"):
                result = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                        capture_output=True, timeout=15, text=True)
                if not result.returncode:
                    values["cards_MiB"] = [int(x) for x in result.stdout.splitlines() if x.isdecimal()]
        self.measurements[name] = values
        (self.run / "measurements.json").write_text(json.dumps(self.measurements, indent=2), "utf8")

    def request(self, path, data=None):
        req = urllib.request.Request(self.base + "/api" + path, data=json.dumps(data).encode() if data else None,
                                     headers={"Content-Type": "application/json"})
        try:
            with self.opener.open(req, timeout=30) as resp:
                body = resp.read()
        except urllib.error.HTTPError as err:
            raise RuntimeError(err.read().decode("utf8", "replace")[:2400]) from err
        return json.loads(body) if body else {}

    def connect(self):
        # Cold imports of torch+CUDA from a non-system disk can take over two minutes.
        deadline = time.monotonic() + 360
        while time.monotonic() < deadline:
            if self.process is not None and self.process.poll() is not None:
                break
            try:
                self.request("/system_stats")
                print("Loopback queue ready", self.base, flush=True)
                return
            except urllib.error.URLError:
                time.sleep(.25)
        raise RuntimeError(f"Host unavailable, inspect {self.run / 'host.log'}")

    def audit_offline(self):
        features = self.request("/features")
        with self.opener.open(self.base + "/", timeout=30) as response:
            csp = response.headers.get("Content-Security-Policy", "")
            response.read()
        directives = {part.split()[0]: part.split()[1:] for part in csp.split(";") if part.strip()}
        allowed = set(directives.get("connect-src", directives.get("default-src", [])))
        if features.get("enable_telemetry") or not allowed or allowed - {"'self'", "data:", "blob:"}:
            raise RuntimeError("The test host's offline front-end policy is not active")
        settings = dict(enable_telemetry=features.get("enable_telemetry"), connect_src=sorted(allowed))
        (self.run / "offline.json").write_text(json.dumps(settings, indent=2), "utf8")

    def schema(self, name):
        if name not in self.descriptions:
            data = self.request("/object_info/" + urllib.parse.quote(name))
            if name not in data:
                raise RuntimeError(f"Required host node missing: {name}")
            self.descriptions[name] = data[name]
        return self.descriptions[name]

    def workflow(self, number):
        path = next((self.plugin / "example_workflows").glob(f"{number:02d}_*.json"), None)
        if path is None:
            path = next((node_root(self.plugin) / "extras").glob(f"{number:02d}_*.json"))
        return json.loads(path.read_text("utf8"))

    def prompt(self, number):
        """Read widget order from the actual host and use the links saved in the example."""
        flow = self.workflow(number)
        links = {link[0]: [str(link[1]), link[2]] for link in flow["links"]}
        result = {}
        for node in flow["nodes"]:
            name = node["type"]
            if name == "Note":
                continue
            fields = self.schema(name)["input"]
            widgets = list(node["widgets_values"])
            values = {}
            if name == "SaveVideo":
                values = dict(zip(("filename_prefix", "format", "format.codec"), widgets, strict=True))
            elif name == "CreateCameraInfo":
                values = dict(node["widgets_values_named"])
                assert list(values.values()) == widgets
            else:
                for group in ("required", "optional"):
                    for key, spec in fields.get(group, {}).items():
                        if isinstance(spec[0], list) or spec[0] in (
                                "COMBO", "FLOAT", "INT", "BOOLEAN", "STRING", "LOAD_3D"):
                            if widgets:
                                values[key] = widgets.pop(0)
                if widgets and name != "LoadImage":
                    raise ValueError(f"Unknown serialized widget(s) for {name}: {widgets}")
            for port in node["inputs"]:
                if port.get("link") is not None:
                    values[port["name"]] = links[port["link"]]
            result[str(node["id"])] = {"class_type": name, "inputs": values}
        return result

    def submit(self, prompt):
        result = self.request("/prompt", {"client_id": self.client, "prompt": prompt})
        if result.get("node_errors"):
            raise RuntimeError(f"Partial queue rejected: {result['node_errors']}")
        return result["prompt_id"]

    def history(self, prompt_id, timeout=900):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            self.sample_memory()
            job = self.request("/history/" + prompt_id).get(prompt_id)
            if job:
                return job
            time.sleep(.15)
        raise TimeoutError(prompt_id)

    def execute(self, name, prompt, timeout=900):
        start = time.perf_counter()
        prompt_id = self.submit(prompt)
        history = self.history(prompt_id, timeout)
        elapsed = time.perf_counter() - start
        (self.run / (name + ".json")).write_text(json.dumps(history, ensure_ascii=False), "utf8")
        status = history["status"]
        if not status["completed"] or status["status_str"] != "success":
            raise RuntimeError(str(status)[:1800])
        cached = next((d["nodes"] for k, d in status["messages"] if k == "execution_cached"), [])
        self.record(name, seconds=round(elapsed, 3), cached=cached)
        print(f"{name} {elapsed:.2f}s", "cached", cached, "outputs", list(history["outputs"]), flush=True)
        return history["outputs"], set(cached)

    def expected_failure(self, name, prompt, node, reason):
        """Confirm an invalid selection stops the intended branch with a useful error."""
        start = time.perf_counter()
        history = self.history(self.submit(prompt))
        status = history["status"]
        (self.run / (name + ".json")).write_text(json.dumps(history, ensure_ascii=False), "utf8")
        error = next(v for k, v in status["messages"] if k == "execution_error")
        assert not status["completed"] and str(error["node_id"]) == node
        assert reason in error["exception_message"], error["exception_message"]
        self.record(name, seconds=round(time.perf_counter() - start, 3), expected_failure=True)
        print(name, "correctly rejected at", node, flush=True)

    async def interrupt_after(self, prompt, node, frame=2, *, label=None):
        """Target a live prompt after real progress, not a simulated callback."""
        import aiohttp
        async with aiohttp.ClientSession(trust_env=False) as session:
            async with session.ws_connect(f"{self.base}/ws?clientId={self.client}") as events:
                await asyncio.wait_for(events.receive_json(), timeout=10)
                prompt_id = self.submit(prompt)
                while True:
                    msg = await asyncio.wait_for(events.receive(), timeout=180)
                    if msg.type != aiohttp.WSMsgType.TEXT:
                        if msg.type == aiohttp.WSMsgType.BINARY:
                            continue
                        raise RuntimeError("Queue event stream closed before progress")
                    item = json.loads(msg.data)
                    d = item["data"]
                    if d.get("prompt_id") != prompt_id:
                        continue
                    if item["type"] in ("execution_success", "execution_error"):
                        raise RuntimeError("Requested interrupt point was not reached")
                    if item["type"] == "progress" and str(d["node"]) == node and d["value"] >= frame:
                        break
                start = time.monotonic()
                self.request("/interrupt", {"prompt_id": prompt_id})
                history = self.history(prompt_id, timeout=180)
                elapsed = time.monotonic() - start
                name = "cancel_" + (label or node)
                (self.run / (name + ".json")).write_text(json.dumps(history), "utf8")
                assert not history["status"]["completed"]
                interruption = next(data for key, data in history["status"]["messages"]
                                    if key == "execution_interrupted")
                assert str(interruption["node_id"]) == node
                self.record(name, seconds=round(elapsed, 3), value=d["value"], total=d["max"])
                print(f"Interrupted {node} at {d['value']}/{d['max']} in {elapsed:.2f}s", flush=True)
                return elapsed


def output_file(client, output, node, kind="images"):
    item = output[str(node)][kind][0]
    result = client.host / item["type"] / item["subfolder"] / item["filename"]
    assert result.is_file() and result.stat().st_size > 0, result
    return result


def check_metadata(root, expected=(".png", ".glb", ".mp4")):
    """Check the actual host's embedded prompts, including cache fingerprints."""
    import av
    from PIL import Image
    from safetensors import safe_open

    def check_strings(value):
        if isinstance(value, str):
            assert not (PureWindowsPath(value).is_absolute() or value.startswith("/")), "Absolute path in prompt"
        elif isinstance(value, list):
            for item in value:
                check_strings(item)
        elif isinstance(value, dict):
            for item in value.values():
                check_strings(item)

    counts = {}
    for path in root.rglob("*"):
        if path.suffix == ".png":
            with Image.open(path) as image:
                info = image.info
        elif path.suffix == ".glb":
            with path.open("rb") as stream:
                head = stream.read(20)
                assert head[:4] == b"glTF" and head[16:] == b"JSON"
                data = json.loads(stream.read(int.from_bytes(head[12:16], "little")))
                info = data["asset"].get("extras", {})
                if "prompt" not in info:
                    # GLBs from the local animation writer deliberately omit host metadata.
                    manifest = json.loads((path.parent / "manifest.json").read_text("utf-8"))
                    part, = [v for v in manifest["parts"] if v["file"] == path.name]
                    assert manifest["format"] == "glTF 2.0" and manifest["extension"]
                    with path.open("rb") as raw:
                        assert stream_sha256(raw) == part["sha256"]
                    check_strings(manifest)
                    continue
        elif path.suffix == ".mp4":
            with av.open(str(path)) as data:
                info = data.metadata
        elif path.suffix == ".latent":
            with safe_open(str(path), framework="numpy") as data:
                info = data.metadata()
        else:
            continue
        prompt = json.loads(info["prompt"])
        check_strings(prompt)
        for node in prompt.values():
            if node["class_type"] in ("GNMLoadAssets", "GNMLoadTake"):
                tokens = node.get("is_changed", [])
                assert tokens and all(isinstance(t, str) and re.fullmatch("[0-9a-f]{64}", t)
                                      for t in tokens), "Invalid GNM cache tag in prompt"
        counts[path.suffix] = counts.get(path.suffix, 0) + 1
    assert set(expected) <= set(counts)
    return counts


def check_take(path, count):
    import numpy as np
    manifest = json.loads((path.parent / "manifest.json").read_text("utf8"))
    assert manifest["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert manifest["frames"] == count and all(manifest["valid"])
    with np.load(path, allow_pickle=False) as archive:
        assert archive["valid"].shape == (count,) and archive["valid"].all()
        assert archive["points"].shape == (count, 729, 2)
        return {k: v for k, v in archive.items() if k != "manifest"}


def check_video(path, count, audio, pulse_offset=None, *, frame_times=None, duration=None):
    """Fully decode the short First-Take test clip, including AAC pulse timing."""
    import av
    import numpy as np
    with av.open(str(path)) as data:
        assert bool(data.streams.audio) == audio
        video = data.streams.video[0]
        if frame_times is None:
            assert abs(float(video.average_rate) - 10) < 1e-5
            frame_times = np.arange(count) / 10
        duration = duration if duration is not None else count / 10
        assert abs(float(video.duration * video.time_base) - duration) <= .001
        times = [f.time for f in data.decode(video=0)]
        assert len(times) == count and np.allclose(times, frame_times, rtol=0, atol=1 / 90000)
    report = dict(frames=count, audio=audio)
    if audio:
        with av.open(str(path)) as data:
            stream = data.streams.audio[0]
            assert stream.codec_context.sample_rate == 48000
            count_samples = round(48000 * duration)
            report["channels"] = len(stream.codec_context.layout.channels)
            samples = 0
            previous = False
            pending = np.empty(0, np.float32)
            peaks = []
            for frame in data.decode(stream):
                elapsed = samples - len(pending)
                chunk = frame.to_ndarray()[0]
                samples += len(chunk)
                if pulse_offset is None or elapsed >= count_samples:
                    continue
                signal = np.concatenate((pending, chunk))[:count_samples - elapsed]
                length = len(signal) // 480 * 480
                pending = signal[length:]
                if not length:
                    continue
                active = np.max(np.abs(signal[:length].reshape(-1, 480)), axis=1) > .05
                starts = np.flatnonzero(active & ~np.r_[previous, active[:-1]])
                peaks.extend(((starts + elapsed // 480) / 100).tolist())
                previous = active[-1]
            assert abs(samples - count_samples) <= 1024
            report["samples"] = samples
            if pulse_offset is not None:
                desired = np.arange(pulse_offset, duration)
                assert len(peaks) == len(desired) and np.max(np.abs(np.asarray(peaks) - desired)) <= .04, peaks
                report["pulses"] = peaks
    return report


def check_media(c, device):
    import av
    import numpy as np
    checks = {}
    for label, width, height, count in MEDIA_CASES:
        p = c.prompt(5)
        p["1"]["inputs"]["file"] = label + ".mp4"
        p["2"]["inputs"]["duration"] = 0.
        p["3"]["inputs"]["device"] = device
        p["4"]["inputs"]["chunk_size"] = 128
        p["7"]["inputs"].update(mode="overlay", width=768, height=432, chunk_size=128)
        output, _ = c.execute("05_" + label, p)
        analyze = json.loads(output["9"]["text"][0])
        render = json.loads(output["10"]["text"][0])
        assert (analyze["width"], analyze["height"]) == (width, height)
        assert analyze["valid"] == analyze["frames"] == count
        assert (render["width"], render["height"]) == (768, 432)
        expected = min(count, max(1, 256 * 1024**2 // (width * height * 12)))
        assert analyze["max_batch_frames"] == render["max_batch_frames"] == expected
        if analyze.get("decoder") == "host_iterator":
            assert analyze["decode_passes"] in (1, 2) and render["decode_passes"] == 1
        checks[label] = dict(analyze=analyze, render=render, video=check_video(output_file(c, output, 8),
                                                                             count, False))
    checks["pcm"] = check_pcm(c, device)
    p = c.prompt(5)
    p["1"]["inputs"]["file"] = "vfr.mp4"
    p["2"]["inputs"]["duration"] = 0.
    p["3"]["inputs"]["device"] = device
    p["4"]["inputs"]["chunk_size"] = 3
    p["7"]["inputs"].update(mode="overlay", chunk_size=3)
    output, _ = c.execute("05_vfr", p)
    with av.open(str(c.host / "input/vfr.mp4")) as src:
        stream = src.streams.video[0]
        duration = float(stream.duration * stream.time_base)
        times = np.asarray([f.time for f in src.decode(video=0)])
        assert len(times) == 20 and np.ptp(np.diff(times)) > .03
        assert src.streams.audio[0].codec_context.sample_rate == 44100
    take = check_take(c.host / "output" / output["11"]["text"][0] / "take.npz", len(times))
    assert np.allclose(take["times"], times, rtol=0, atol=1 / 90000)
    video = check_video(output_file(c, output, 8), len(times), True, .3, frame_times=times, duration=duration)
    assert video["channels"] == 2
    checks["vfr"] = dict(video=video, duration=duration, timestamps=times.tolist())
    assert len(np.unique(np.rint(times * len(times) / duration))) < len(times)

    # Reopen only part of the 05 take in 04. Keep parameters and curves in
    # one export and render a silent subclip without access to the VIDEO.
    start, stop = 1, 8
    sub = c.prompt(4)
    source_file = Path(output["11"]["text"][0]).name + "/take.npz"
    sub["2"]["inputs"].update(file=source_file, start=start, stop=stop)
    sub["4"]["inputs"].update(prefix="vfr_slice", params=["2", 0])
    sub.update({"20": p["6"], "21": p["7"], "22": p["8"]})
    sub["21"]["inputs"].update(mode="clay", assets=["20", 0], params=["2", 0])
    sub["21"]["inputs"].pop("source")
    sub["22"]["inputs"].update(filename_prefix="GNM/videos/slice", video=["21", 0])
    output, _ = c.execute("04_vfr_slice", sub)
    folder = c.host / "output" / output["5"]["text"][0]
    selected = check_take(folder / "take.npz", stop - start)
    assert np.array_equal(selected["times"], take["times"][start:stop])
    curves = json.loads((folder / "curves.json").read_text("utf8"))
    assert curves["frames"] == list(range(start, stop))
    assert np.array_equal(selected["times"], curves["times"])
    with (folder / "curves.csv").open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    assert [int(row["frame"]) for row in rows] == curves["frames"]
    assert np.array_equal([float(row["seconds"]) for row in rows], curves["times"])
    duration = float(times[stop] - times[start])
    video = check_video(output_file(c, output, 22), stop - start, False,
                        frame_times=times[start:stop] - times[start], duration=duration)
    checks["vfr_slice"] = dict(video=video, duration=duration, frame_numbers=curves["frames"],
                               timestamps=curves["times"])
    # Neighboring frames are only 20ms apart, less than half the nominal
    # frame time. A matching frame count alone would accept the wrong source.
    one = c.prompt(5)
    one["1"]["inputs"]["file"] = "vfr.mp4"
    one["2"]["inputs"].update(start_time=.20, duration=.16)
    one["4"] = dict(class_type="GNMLoadTake", inputs=dict(source="output/GNM", file=source_file, start=1, stop=2))
    one["7"]["inputs"].update(mode="overlay", keep_audio=False)
    one["8"]["inputs"].update(filename_prefix="GNM/videos/neighbor")
    one = {k: one[k] for k in ("1", "2", "4", "6", "7", "8", "10")}
    c.expected_failure("05_vfr_neighbor", one, "7", "入点")
    assert not list(c.files.rglob("neighbor*")) and not list((c.host / "temp").rglob("*.part"))
    one["2"]["inputs"].update(start_time=.18, duration=.02)
    output, _ = c.execute("05_vfr_correct", one)
    checks["vfr_correct"] = check_video(output_file(c, output, 8), 1, False, frame_times=[0.], duration=.02)
    return checks


def check_pcm(c, device):
    """Compare the native AAC export against the uncompressed stereo source."""
    import av
    import numpy as np
    p = c.prompt(5)
    p["1"]["inputs"]["file"] = "pcm.mkv"
    p["2"]["inputs"]["duration"] = 0.
    p["3"]["inputs"]["device"] = device
    p["4"]["inputs"]["chunk_size"] = 1
    p["7"]["inputs"].update(mode="overlay", chunk_size=1)
    output, _ = c.execute("05_pcm", p)
    path = output_file(c, output, 8)
    video = check_video(path, 20, True)
    assert video["channels"] == 2
    with av.open(str(c.host / "input/pcm.mkv")) as data:
        stream = data.streams.audio[0]
        assert str(stream.time_base) == "1/1000"
        samples = np.concatenate([f.to_ndarray().reshape(-1, 2).T for f in data.decode(stream)], axis=1)
        original = samples.astype(np.float32) / 32768.
    with av.open(str(path)) as data:
        signal = np.concatenate([f.to_ndarray() for f in data.decode(audio=0)], axis=1)
    assert original.shape == (2, 96000) and signal.shape[1] >= 96000
    # Ignore one AAC priming block at each end for the lossy waveform comparison.
    correlations = [float(np.corrcoef(x[1024:-1024], y[1024:96000-1024])[0, 1])
                    for x, y in zip(original, signal)]
    assert min(correlations) > .98, correlations
    return dict(video=video, channel_correlation=correlations,
                analyze=json.loads(output["9"]["text"][0]), render=json.loads(output["10"]["text"][0]))


def verify_latent_mask(latent, mask_path=None):
    """Compare sampled positions to the actual GNM noise mask of this graph."""
    import numpy as np
    from PIL import Image

    peak = np.max(np.abs(latent[0]), axis=0)
    # The last Euler step may leave near-zero rounding residuals outside
    # the noise mask. Count only positions above the numerical floor.
    active = peak > 1e-6
    result = dict(active_latents=int(active.sum()), nonzero_latents=int((peak > 0).sum()),
                  threshold=1e-6)
    if mask_path is None:
        assert active.all()
        return result
    with Image.open(mask_path) as image:
        mask = np.asarray(image.convert("L"))
    assert set(np.unique(mask)) == {0, 255}
    h, w = peak.shape
    sy, sx = mask.shape[0] // h, mask.shape[1] // w
    assert (h * sy, w * sx) == mask.shape and not (sy % 2 or sx % 2)
    # comfy.utils.reshape_mask uses bilinear interpolation with pixel-centre
    # alignment. For these even integer reductions exactly four native mask
    # samples contribute equally to each latent position.
    blocks = mask.reshape(h, sy, w, sx)
    expected = blocks[:, sy // 2 - 1:sy // 2 + 1, :, sx // 2 - 1:sx // 2 + 1].any(axis=(1, 3))
    assert np.array_equal(active, expected)
    result.update(mask_positions=int(expected.sum()), outside_max_abs=float(peak[~expected].max()),
                  inside_min_peak=float(peak[expected].min()))
    return result


def sampler_check(c, use_mask):
    import numpy as np
    from safetensors.numpy import load_file
    def node(kind, **params):
        return dict(class_type=kind, inputs=params)
    name = "masked" if use_mask else "unmasked"
    base = c.prompt(1)
    p = {n: base[n] for n in ("1", "2", "3", "5", "6", "7", "10", "12", "13")} if use_mask else {}
    p.update({
        "41": node("GNMSmokeUNet"),
        "42": node("EmptyLatentImage", width=128, height=160, batch_size=1),
        "44": node("KSampler", model=["41", 0], positive=["41", 1], negative=["41", 1],
                   latent_image=["43" if use_mask else "42", 0], seed=17, steps=2, cfg=1.,
                   sampler_name="euler", scheduler="normal", denoise=1.),
        "45": node("SaveLatent", samples=["44", 0], filename_prefix="GNM/" + name),
    })
    if use_mask:
        p["43"] = node("SetLatentNoiseMask", samples=["42", 0], mask=["10", 1])
    output, cached = c.execute("sampler_" + name, p)
    latent = load_file(str(output_file(c, output, 45, "latents")))["latent_tensor"]
    assert latent.shape == (1, 4, 20, 16) and np.isfinite(latent).all()
    details = verify_latent_mask(latent, output_file(c, output, 13) if use_mask else None)
    (c.run / f"latent-{name}.json").write_text(json.dumps(details, indent=2), "utf8")
    active = details["active_latents"]
    if use_mask:
        assert 0 < active < 320 and {"3", "6", "10"} <= cached
    else:
        assert active == 320
    return active


def check_cuda_host(c, device):
    """Exercise native ModelPatcher residency and KSampler in a private CUDA host."""
    import numpy as np
    from safetensors.numpy import load_file

    devices = c.request("/system_stats")["devices"]
    if not any(item.get("type") == "cuda" for item in devices):
        raise RuntimeError("--cuda-host requires an NVIDIA GPU host. No fallback to CPU is permitted.")
    report = dict(gnm_device=device, random_weights=True, trials={})

    def node(kind, **params):
        return dict(class_type=kind, inputs=params)

    def graph(label, profile="sd15", release=True, seed=17, steps=3, cache="reuse"):
        full = profile == "sd15"
        p = {k: v for k, v in c.prompt(1).items() if k in (
            "1", "2", "3", "5", "6", "7", "10", "12", "13")} if full else {}
        p["41"] = node("GNMProbeUNet", profile=profile)
        p["42"] = node("EmptyLatentImage", width=256 if full else 128, height=320 if full else 160, batch_size=1)
        p["46"] = node("GNMProbeBegin", model=["41", 0], trial=label)
        if full:
            p["5"]["inputs"].update(device=device, cache=cache)
            p["43"] = node("SetLatentNoiseMask", samples=["42", 0], mask=["10", 1])
            p["46"]["inputs"]["mask"] = ["10", 1]
            p["48"] = node("GNMSaveTake", params=["6", 0], prefix="cuda_driver", curve_format="both")
            p["49"] = node("PreviewAny", source=["48", 0])
        p["44"] = node("KSampler", model=["46", 0], positive=["41", 1], negative=["41", 1],
                       latent_image=["43" if full else "42", 0], seed=seed, steps=steps, cfg=1.,
                       sampler_name="euler", scheduler="normal", denoise=1.)
        p["47"] = node("GNMProbeEnd", model=["46", 0], samples=["44", 0], release=release)
        p["45"] = node("SaveLatent", samples=["47", 0], filename_prefix="GNM/" + label)
        return p

    def run(label, **options):
        p = graph(label, **options)
        output, cached = c.execute(label, p)
        stats = json.loads(output["47"]["text"][0])
        full = stats["profile"] == "sd15"
        shape = (1, 4, 40, 32) if full else (1, 4, 20, 16)
        latent = load_file(str(output_file(c, output, 45, "latents")))["latent_tensor"]
        assert latent.shape == shape and np.isfinite(latent).all()
        stats.update(verify_latent_mask(latent, output_file(c, output, 13) if full else None))
        active = stats["active_latents"]
        assert 0 < active < 1280 if full else active == 320
        assert stats["trial"] == label and stats["finished"] and stats["forwards"] >= 3
        assert all(stats[k].startswith("cuda") for k in ("input_device", "weight_device", "output_device"))
        assert stats["parameters"] > (800_000_000 if full else 100_000)
        assert stats["mask"] == ([1, 480, 384] if full else None)
        if full:
            path = c.host / "output" / output["49"]["text"][0] / "take.npz"
            check_take(path, 1)
            with np.load(path, allow_pickle=False) as take:
                meta = json.loads(str(take["manifest"]))["meta"]
            status = check_prediction(meta, device, 1)
            stats.update(gnm_prediction=meta["prediction"], tensor_core=status, gnm_cache=p["5"]["inputs"]["cache"])
        sampled = stats["after_sampling"]
        assert sampled["managed"] and sampled["model_cuda_bytes"] == stats["parameter_bytes"]
        if stats["release"]:
            offloaded = stats["offloaded"]
            assert not offloaded["managed"] and offloaded["model_cuda_bytes"] == 0
            assert offloaded["allocated"] < sampled["allocated"]
            assert stats["reallocated_bytes"] == 64 * 2**20
            assert stats["during_reallocation"]["allocated"] >= offloaded["allocated"] + 64 * 2**20
            assert stats["post_release"]["allocated"] < stats["during_reallocation"]["allocated"]
        stats.update(max_abs=float(np.max(np.abs(latent))),
                     latent_sha256=hashlib.sha256(np.ascontiguousarray(latent)).hexdigest())
        report["trials"][label] = stats
        (c.run / "cuda-trials.json").write_text(json.dumps(report, indent=2), "utf8")
        print("Native GPU", label, stats["parameters"], "parameters", stats["forwards"], "forwards",
              round(sampled["peak_allocated"] / 2**20, 1), "MiB peak", flush=True)
        return latent, cached

    run("cuda_tiny", profile="tiny")
    first, _ = run("cuda_mixed", release=False)
    _, cached = c.execute("cuda_cached", graph("cuda_mixed", release=False))
    assert {"3", "6", "10", "41", "44", "45", "47"} <= cached
    asyncio.run(c.interrupt_after(graph("cuda_abort", steps=100, seed=303), "44", 3, label="sampler"))
    assert not list(c.files.rglob("cuda_abort*"))
    retry, cached = run("cuda_retry")
    assert {"3", "6", "10", "41"} <= cached
    interrupted = report["trials"]["cuda_retry"]["previous_interruption"]
    assert interrupted["trial"] == "cuda_abort" and 0 < interrupted["forwards"] < 100
    report["same_seed_max_abs"] = float(np.max(np.abs(first - retry)))
    assert report["same_seed_max_abs"] < .01
    reloaded, _ = run("cuda_reload", seed=18, cache="low_memory")
    before_reload = report["trials"]["cuda_reload"]["before"]
    assert not before_reload["managed"] and not before_reload["model_cuda_bytes"]
    assert not np.array_equal(first, reloaded)
    run("cuda_tiny_after", profile="tiny", seed=19)
    p = c.prompt(1)
    p["5"]["inputs"].update(device=device, cache="low_memory")
    p["6"]["inputs"]["camera"] = "410,420,192,240"
    p["8"]["inputs"]["prefix"] = "cuda_after"
    p["10"]["inputs"].update(mode="normal", yaw=12.)
    output, cached = c.execute("cuda_gnm_after", p)
    assert {"6", "10", "8"}.isdisjoint(cached)
    path = c.host / "output" / output["9"]["text"][0] / "take.npz"
    check_take(path, 1)
    with np.load(path, allow_pickle=False) as take:
        prediction = json.loads(str(take["manifest"]))["meta"]["prediction"]
    assert prediction == report["trials"]["cuda_mixed"]["gnm_prediction"]
    report["gnm_after_release"] = True
    return report


def check_mesh(c):
    import numpy as np
    import trimesh
    output, _ = c.execute("03_mesh", c.prompt(3))
    results = [trimesh.load(output_file(c, output, n, "3d"), force="mesh", process=False)
               for n in (5, 6)]
    assert output["6"]["camera_info"][0]["cameraType"] == "perspective"
    assert results[0].vertices.shape == (17821, 3) and results[0].faces.shape == (35324, 3)
    assert np.array_equal(results[0].vertices, results[1].vertices)
    assert np.array_equal(results[0].faces, results[1].faces)


def fixture_alias(c):
    root = c.schema("GNMLoadAssets")["input"]["required"]["root"]
    aliases = root[0] if isinstance(root[0], list) else root[1]["options"]
    return next(item for item in aliases if item.endswith("模型 副本"))


def check_named_model(c, reference):
    """An unrelated file next to the checked model must never become a predictor."""
    from PIL import Image

    def match_overlay(output):
        with Image.open(output_file(c, output, 4)) as actual, Image.open(output_file(c, reference, 4)) as baseline:
            assert actual.size == baseline.size and actual.convert("RGB").tobytes() == baseline.convert("RGB").tobytes()

    decoy = c.run / "模型 副本/v4_0/glr/edge_xxs/000-other-export.tflite"
    if not decoy.exists():
        return
    p = {n: node for n, node in c.prompt(1).items() if n in ("1", "2", "3", "4")}
    p["2"]["inputs"].update(root=fixture_alias(c), verify=True)
    p["5"] = dict(class_type="PreviewAny", inputs=dict(source=["2", 1]))
    output, cached = c.execute("01_named_model", p)
    assert {"2", "3"}.isdisjoint(cached)
    text = output["5"]["text"][0]
    assert "✓ 小 GLR" in text and str(c.run) not in text
    match_overlay(output)
    decoy.write_bytes(b"test only: unrelated data changed")
    _, cached = c.execute("01_other_export", p)
    assert {"2", "3"} <= cached
    # Corrupt and restore the *copy* with otherwise valid JSON. Check that
    # neither the prompt cache nor an already-open backend bypasses integrity.
    metadata = decoy.with_name("metadata.json")
    assert metadata.resolve().is_relative_to(c.run.resolve()) and metadata.stat().st_nlink == 1
    original = metadata.read_bytes()
    stamp = metadata.stat()
    try:
        bad = bytearray(original)
        pos = next(i for i, b in enumerate(bad) if ord("a") <= b <= ord("z"))
        bad[pos] = ord("b") if bad[pos] != ord("b") else ord("c")
        metadata.write_bytes(bad)
        os.utime(metadata, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
        assert metadata.stat().st_size == stamp.st_size and metadata.stat().st_mtime_ns == stamp.st_mtime_ns
        c.expected_failure("01_integrity", p, "3", "校验失败")
    finally:
        metadata.write_bytes(original)
    restored, cached = c.execute("01_model_restored", p)
    assert {"2", "3"}.isdisjoint(cached)
    match_overlay(restored)


def check_curves(c, path, role):
    import numpy as np
    p = c.prompt(4)
    local = c.host / "input/角色 卡.npz"
    shutil.copy2(path, local)
    p["2"]["inputs"].update(source="input", file=local.name)
    output, _ = c.execute("04_openxr", p)
    folder = c.host / "output" / output["5"]["text"][0]
    values = json.loads((folder / "curves.json").read_text("utf8"))
    assert len(set(values["names"])) == 68 and np.shape(values["values"]) == (30, 68)
    with (folder / "curves.csv").open(encoding="utf-8-sig", newline="") as file:
        header, *rows = csv.reader(file)
    assert len(rows) == 30
    cols = [header.index(key) for key in values["names"]]
    assert np.allclose(np.array([[r[i] for i in cols] for r in rows], float), values["values"], atol=1e-6)
    p["4"]["inputs"]["curve_format"] = "csv"
    output, cached = c.execute("04_csv", p)
    assert "3" in cached
    folder = c.host / "output" / output["5"]["text"][0]
    assert (folder / "curves.csv").is_file() and not (folder / "curves.json").exists()
    shutil.copy2(role, local)
    output, cached = c.execute("04_replace", p)
    assert not {"2", "3"}.intersection(cached)
    assert len(json.loads(output["7"]["text"][0])["values"]) == 1
    test_mapper = c.run / "模型 副本/v4_0/openxr/mapper/metadata.json"
    if test_mapper.exists():
        p["1"]["inputs"].update(root=fixture_alias(c), verify=True)
        p["8"] = dict(class_type="PreviewAny", inputs=dict(source=["1", 1]))
        alternate, cached = c.execute("04_root", p)
        assert {"1", "3"}.isdisjoint(cached) and "2" in cached
        assert "✓ 表情映射" in alternate["8"]["text"][0]
        if version := package_version(c.plugin):
            assert f"ComfyUI_GNM {version}" in alternate["8"]["text"][0]
        assert str(c.run) not in alternate["8"]["text"][0]
        assert alternate["7"]["text"] == output["7"]["text"]
        test_mapper.touch()
        _, cached = c.execute("04_refresh", p)
        assert {"1", "3"}.isdisjoint(cached) and "2" in cached


def check_controls(c, device, models):
    import numpy as np
    p = c.prompt(1)
    p["5"]["inputs"]["device"] = device
    p["6"]["inputs"]["camera"] = "410,420,192,240"
    p["8"]["inputs"]["prefix"] = "intrinsics"
    p["10"]["inputs"].update(mode="normal", flip_y=True, supersample=2)
    c.execute("01_intrinsics", p)
    path = next(c.files.glob("intrinsics_*/take.npz"))
    take = check_take(path, 1)
    assert np.array_equal(take["K"][0], [[410, 0, 192], [0, 420, 240], [0, 0, 1]])
    p["6"]["inputs"].update(camera="", projection="direct")
    p["8"]["inputs"]["prefix"] = "direct"
    p["10"]["inputs"].update(mode="wire", line_width=1.8)
    _, cached = c.execute("01_direct", p)
    assert "3" in cached and "6" not in cached
    path = next(c.files.glob("direct_*/take.npz"))
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["manifest"]))["meta"]
        assert meta["signature"] == "inference"
        check_prediction(meta, device, 1)
    p["20"] = dict(class_type="GNMEditRetarget", inputs=dict(
        target=["6", 0], strength=1., smooth=0, pose=True, eyes=True, mirror=False,
        neutral=-1, gap=0, translation="driver", eye_strength=1.3, gaze_x=5.,
        gaze_y=-4., head_yaw=10., head_pitch=8., head_roll=-6.))
    p["8"]["inputs"].update(prefix="edit", params=["20", 0])
    p["10"]["inputs"].update(mode="points", params=["20", 0], images=["1", 0])
    _, cached = c.execute("01_edit", p)
    assert {"3", "6"} <= cached
    before = check_take(path, 1)
    after = check_take(next(c.files.glob("edit_*/take.npz")), 1)
    assert not np.array_equal(before["rotations"][:, 0], after["rotations"][:, 0])
    assert not np.array_equal(before["rotations"][:, 2:], after["rotations"][:, 2:])
    assert np.array_equal(before["identity"], after["identity"])
    assert np.array_equal(before["translation"], after["translation"])
    if (models / "v4_0/shape/gnm_openxr_head.npz").is_file():
        p["20"]["inputs"].update(assets=["7", 0], smile=.25, blink_left=.3, blink_right=.15,
                                 jaw=.22, brows=.17, pucker=.2, cheeks=.1)
        p["8"]["inputs"]["prefix"] = "express"
        _, cached = c.execute("01_express", p)
        assert {"3", "6"} <= cached
        edited = check_take(next(c.files.glob("express_*/take.npz")), 1)
        assert not np.array_equal(edited["expression"], after["expression"])
        assert np.array_equal(edited["identity"], after["identity"])
        assert np.array_equal(edited["rotations"], after["rotations"])


def check_legacy(c, p, reference):
    """Submit a prior-format prompt without any of the new optional controls."""
    import copy
    import numpy as np
    legacy = copy.deepcopy(p)
    for node, keep in (("5", set()), ("7", set()), ("9", {"driver"}), ("11", set())):
        schema = c.schema(legacy[node]["class_type"])["input"]
        for key in set(schema.get("optional", {})) - keep:
            legacy[node]["inputs"].pop(key, None)
    legacy["14"]["inputs"]["prefix"] = "legacy"
    legacy["13"]["inputs"]["filename_prefix"] = "GNM/videos/legacy"
    output, _ = c.execute("02_legacy", legacy)
    check_video(output_file(c, output, 13), 30, True, .5)
    actual = check_take(next(c.files.glob("legacy_*/take.npz")), 30)
    for key in reference:
        assert np.allclose(actual[key], reference[key], atol=1.e-5), key


def check_stream(c, device, reference, full, report, parallel=False):
    import numpy as np
    p = c.prompt(5)
    p["3"]["inputs"]["device"] = device
    p["2"]["inputs"]["start_time"] = 1.5
    output, _ = c.execute("05_stream", p)
    detail = json.loads(output["9"]["text"][0])
    assert detail["valid"] == detail["frames"] == 30 and detail["max_batch_frames"] <= 8
    check_prediction(detail, device, 30)
    take = check_take(c.host / "output" / output["11"]["text"][0] / "take.npz", 30)
    delta = {k: float(np.max(np.abs(take[k].astype(float) - v))) for k, v in reference.items()}
    print("Streaming vs. IMAGE max absolute differences", delta, flush=True)
    assert max(delta.values()) < .0001
    report["stream"] = dict(detail=detail, delta=delta, video=check_video(
        output_file(c, output, 8), 30, True, .5))
    if detail.get("decoder") == "host_iterator":
        assert detail["decode_passes"] == 2
    p["7"]["inputs"].update(mode="overlay", yaw=15., chunk_size=7, keep_audio=False)
    temp = c.host / "temp"
    before = set(temp.rglob("*.mp4"))
    asyncio.run(c.interrupt_after(p, "7", 32))
    assert before == set(temp.rglob("*.mp4")) and not list(temp.rglob("*.part"))
    output, cached = c.execute("05_overlay", p)
    assert "4" in cached
    report["overlay"] = json.loads(output["10"]["text"][0])
    assert report["overlay"]["max_batch_frames"] <= 7
    if detail.get("decoder") == "host_iterator":
        assert report["overlay"]["decode_passes"] == 1
    check_video(output_file(c, output, 8), 30, False)
    if device in (*CUDA_DEVICES, "gpu"):
        p = c.prompt(5)
        p["3"]["inputs"].update(device=device, cache="reuse")
        p["2"]["inputs"]["start_time"] = 1.5
        p["5"]["inputs"]["prefix"] = "pipeline"
        asyncio.run(c.interrupt_after(p, "4", 36))
        assert not list(c.files.glob("pipeline_*"))
        output, _ = c.execute("05_pipeline", p)
        actual = check_take(c.host / "output" / output["11"]["text"][0] / "take.npz", 30)
        detail = json.loads(output["9"]["text"][0])
        check_prediction(detail, device, 30)
        backend = {"CUDA FP32": "cuda", "CUDA Tensor Core": "tensor", "CUDA Tensor Core + CUDA FP32": "mixed",
                   "LiteRT WebGPU": "webgpu"}[detail["prediction"]]
        assert detail["pipeline"] == f"cpu_tracking_{backend}_prediction"
        if detail.get("decoder") == "host_iterator":
            assert detail["decode_passes"] == 1
        for key in take:
            assert np.array_equal(actual[key], take[key]), key
        report["pipeline"] = dict(detail=detail, video=check_video(output_file(c, output, 8), 30, True, .5))
    if full:
        p = c.prompt(5)
        p["3"]["inputs"]["device"] = device
        p["2"]["inputs"]["duration"] = 0.
        p["7"]["inputs"]["mode"] = "depth"
        output, _ = c.execute("05_full", p)
        detail = json.loads(output["9"]["text"][0])
        assert detail["valid"] == detail["frames"] == 150 and detail["max_batch_frames"] <= 8
        assert detail["shot_starts"] == [0, 100]
        report["full"] = dict(detail=detail, video=check_video(output_file(c, output, 8), 150, True, 0.))
        if parallel:
            p["6"]["inputs"].update(cache="reuse", threads=8)
            p["7"]["inputs"].update(mode="overlay", width=720, height=1280, chunk_size=3)
            p["8"]["inputs"]["filename_prefix"] = "GNM/videos/parallel"
            temp = c.host / "temp"
            before = set(temp.rglob("*.mp4"))
            asyncio.run(c.interrupt_after(p, "7", 158, label="parallel"))
            assert before == set(temp.rglob("*.mp4")) and not list(temp.rglob("*.part"))
            assert not list(c.files.rglob("parallel*"))
            output, cached = c.execute("05_parallel", p)
            assert "4" in cached
            detail = json.loads(output["10"]["text"][0])
            assert detail["render_workers"] in (2, 3) and detail["max_batch_frames"] <= 3
            assert detail["source_check"] == "content_and_timing"
            report["parallel"] = dict(detail=detail, video=check_video(output_file(c, output, 8), 150, True, 0.))


def check_review(c, device):
    """Run both image-batch and native video tracking on the same real three frames."""
    import numpy as np
    manifest = json.loads((c.plugin / "gnmstudio/assets.json").read_text("utf8"))
    expected = manifest["large"]["checks"]["model.tflite"]
    device = device if device in CUDA_DEVICES else "cpu"
    report = {}

    def load(name, detail, backend):
        path, = c.files.glob(name + "_*/take.npz")
        take = check_take(path, 3)
        with np.load(path, allow_pickle=False) as f:
            meta = json.loads(str(f["manifest"]))["meta"]
        review = detail.get("glr_review")
        assert meta.get("glr_review") == review
        if device in CUDA_DEVICES and name != "review_cpu":
            assert detail["tracking"] in ("CUDA FP32 + LiteRT CPU", "LiteRT CPU")
        else:
            assert detail["tracking"] == "LiteRT CPU"
        if backend is None:
            assert not review
        else:
            assert review["glr"] == expected and review["backend"] == backend
            assert review["accepted"] > 0 and review["accepted"] + review["fallback"] == 3
            assert np.isfinite(take["points"]).all() and np.isfinite(take["sigmas"]).all()
        report[name] = dict(tracking=detail["tracking"], prediction=meta["prediction"],
                            tensor_core=check_prediction(meta, device, 3),
                            tracking_acceleration=detail.get("tracking_acceleration"),
                            glr_review=review, decode_passes=detail.get("decode_passes"))
        return take

    def native(quality, cache, name):
        p = {k: v for k, v in c.prompt(5).items() if k in ("1", "2", "3", "4", "5", "9", "11")}
        p["2"]["inputs"].update(start_time=0., duration=.3)
        p["3"]["inputs"].update(quality=quality, device=device, cache=cache)
        p["4"]["inputs"]["chunk_size"] = 1
        p["5"]["inputs"]["prefix"] = name
        output, _ = c.execute(name, p)
        detail = json.loads(output["9"]["text"][0])
        assert detail["valid"] == detail["frames"] == 3
        if detail["decoder"] == "host_iterator":
            passes = 3 if cache == "low_memory" else (1 if device in CUDA_DEVICES else 2)
            assert detail["decode_passes"] == passes, detail
        backend = None if quality == "fast" else ("CUDA FP32" if device in CUDA_DEVICES else "LiteRT CPU")
        return load(name, detail, backend)

    raw = native("fast", "reuse", "review_baseline")
    warm = native("review", "reuse", "review_reuse")
    low = native("review", "low_memory", "review_low")
    for key in warm:
        assert np.array_equal(warm[key], low[key]), key

    # Test CPU GLR with the same GMR device. Submit only the branches used
    # for analysis, then re-open the real NPZ and check the node's JSON report.
    p = {k: v for k, v in c.prompt(2).items() if k in ("1", "2", "3", "4", "5", "6", "7")}
    p["2"]["inputs"].update(start_time=0., duration=.3)
    p["4"]["inputs"].update(quality="review", device="cpu")
    p["5"]["inputs"].update(include_points=True, preview=False)
    p["6"]["inputs"]["device"] = device
    p["8"] = dict(class_type="GNMSaveTake", inputs=dict(params=["7", 0], prefix="review_cpu", curve_format="both"))
    p["9"] = dict(class_type="PreviewAny", inputs=dict(source=["5", 2]))
    p["10"] = dict(class_type="PreviewAny", inputs=dict(source=["4", 1]))
    output, _ = c.execute("review_cpu", p)
    assert "大模型复核" in output["10"]["text"][0]
    detail = json.loads(output["9"]["text"][0])
    cpu = load("review_cpu", detail, "LiteRT CPU")
    assert np.array_equal(np.asarray(detail["points"], np.float32), cpu["points"].round(4))
    for sample in (warm, low, cpu):
        for key in raw:
            if key in ("points", "sigmas"):
                assert not np.array_equal(raw[key], sample[key]), key
            elif key == "times":
                assert np.allclose(raw[key], sample[key], atol=1e-12, rtol=0)
            else:
                assert np.array_equal(raw[key], sample[key]), key
    report["review_vs_cpu_points_max_px"] = float(np.abs(warm["points"] - cpu["points"]).max())
    report["review_vs_cpu_sigma_max"] = float(np.abs(warm["sigmas"] - cpu["sigmas"]).max())
    report["review_vs_small_points_max_px"] = float(np.abs(warm["points"] - raw["points"]).max())

    if (c.run / "模型 副本/v4_0/glr/edge_xxs/metadata.json").is_file():
        # The isolated fixture deliberately has only the small detector.
        p = {k: v for k, v in c.prompt(1).items() if k in ("1", "2", "3")}
        p["2"]["inputs"].update(root=fixture_alias(c), quality="review")
        p["4"] = dict(class_type="PreviewAny", inputs=dict(source=["3", 2]))
        c.expected_failure("review_missing_large", p, "3", "大 GLR")
        p["3"]["inputs"].update(mode="manual", box="40,12,330,420")
        output, _ = c.execute("review_fixed", p)
        result = json.loads(output["4"]["text"][0])
        assert result["tracking"] == "manual" and "glr_review" not in result
        report["manual_skips_glr"] = True
    return report


def check_dual(c):
    """Execute the unmodified 06 graph with the twin, switching-side fixture."""
    import numpy as np

    p = c.prompt(6)
    assert p["3"]["inputs"]["device"] == "auto"
    assert p["14"]["inputs"]["repair_take"] == ["4", 0]
    assert p["7"]["inputs"]["params"] == ["14", 0]
    output, _ = c.execute("06_repair_dual", p)
    source, corrected = [check_take(c.host / "output" / output[k]["text"][0] / "take.npz", 10)
                         for k in ("11", "17")]
    assert np.array_equal(source["shots"], [0] * 5 + [1] * 5)
    record = json.loads(output["16"]["text"][0])["shot_repair"]
    assert (record["first"], record["last"], record["anchor"]) == (5, 9, 7)
    assert record["tracking"] == record["prediction"] == "LiteRT CPU"
    for key in source:
        assert np.array_equal(source[key][:5], corrected[key][:5]), key
    centers = [d["boxes"][:, [0, 2]].mean(axis=1) for d in (source, corrected)]
    assert np.all(centers[0] < 384) and np.all(centers[1][:5] < 384) and np.all(centers[1][5:] > 384)
    return dict(first_shot_unchanged=True, before_x=centers[0].tolist(), after_x=centers[1].tolist(),
                video=check_video(output_file(c, output, 8), 10, False))


def check_cuts(c, device):
    """Verify explicit and suppressed shot changes with and without repair."""
    import numpy as np

    graph = {k: v for k, v in c.prompt(6).items() if k in ("1", "2", "3", "4", "9", "14", "16")}
    simple = {k: v for k, v in graph.items() if k not in ("14", "16")}
    graph["3"]["inputs"].update(device=device)
    graph["4"]["inputs"].update(cut_frames="none", fixed_box=True)
    output, cached = c.execute("06_join_shots", simple)
    joined = json.loads(output["9"]["text"][0])
    assert "4" not in cached and joined["cut_frames"] == [] and joined["shot_starts"] == [0]
    graph["4"]["inputs"].update(cut_frames="2,5", fixed_box=False)
    graph.update({k: v for k, v in c.prompt(6).items() if k in ("15", "17")})
    graph["15"]["inputs"]["prefix"] = "dual_explicit"
    output, cached = c.execute("06_add_cut", graph)
    assert {"4", "14"}.isdisjoint(cached)
    source, corrected = [json.loads(output[k]["text"][0]) for k in ("9", "16")]
    for record in (source, corrected):
        assert record["cut_frames"] == [2, 5] and record["shot_starts"] == [0, 2, 5]
    if device in CUDA_FP32_DEVICES:
        assert source["pipeline"] == "cpu_tracking_cuda_prediction"
    if device in CUDA_DEVICES:
        check_prediction(source, device, 10)
        check_prediction(corrected["shot_repair"], device, 5)
    if device in TENSOR_DEVICES:
        assert corrected["tensor_core"] == corrected["shot_repair"]["tensor_core"]
    assert corrected["shot_repair"]["first"] == 5 and corrected["shot_repair"]["last"] == 9
    path = c.host / "output" / output["17"]["text"][0] / "take.npz"
    complete = check_take(path, 10)
    graph["14"]["inputs"]["cut_frames"] = "none"
    c.expected_failure("06_repair_cut_conflict", graph, "14", "原始轨道")
    # Read the actual saved file through the public loader. A sub-range
    # retains its timestamps, while cuts and repair history become local.
    subset = {
        "1": dict(class_type="GNMLoadTake", inputs=dict(source="output/GNM", start=1, stop=7,
                                                        file=path.relative_to(c.files).as_posix())),
        "2": dict(class_type="GNMSaveTake", inputs=dict(prefix="cut_slice", curve_format="both",
                                                        params=["1", 0])),
        "3": dict(class_type="PreviewAny", inputs=dict(source=["2", 0])),
    }
    output, _ = c.execute("06_slice_cuts", subset)
    sliced = c.host / "output" / output["3"]["text"][0] / "take.npz"
    selected = check_take(sliced, 6)
    assert all(np.array_equal(value[1:7], selected[key]) for key, value in complete.items())
    with np.load(sliced, allow_pickle=False) as saved:
        meta = json.loads(str(saved["manifest"]))["meta"]
        assert meta["source_first_frame"] == 1 and meta["cut_frames"] == [1, 4]
        record = meta["shot_repairs"][-1]
        assert (record["first"], record["last"], record["anchor"], record["partial_source"]) == (4, 5, None, True)
    track = {k: v for k, v in c.prompt(2).items() if k in ("1", "2", "3", "4", "5")}
    track["2"]["inputs"].update(start_time=9.5, duration=1.)
    track["5"]["inputs"].update(cut_frames="2，5")
    track["6"] = dict(class_type="PreviewAny", inputs=dict(source=["5", 2]))
    output, _ = c.execute("02_add_cut", track)
    batch = json.loads(output["6"]["text"][0])
    assert batch["cut_frames"] == [2, 5] and np.array_equal(batch["shots"], [0] * 2 + [1] * 3 + [2] * 5)
    track["5"]["inputs"].update(cut_frames="5,5")
    c.expected_failure("02_invalid_cut", track, "5", "递增")
    return dict(manual=source["shot_starts"], inherited=corrected["shot_starts"], pipeline=source["pipeline"],
                merged=joined["shot_starts"], batch=batch["shots"], sliced=meta["cut_frames"])


def check_repair(c, device, review=False):
    """Repair only the second shot of a trim spanning the sample's real cut."""
    import numpy as np

    p = c.prompt(5)
    p["2"]["inputs"].update(start_time=9.5, duration=1.)
    p["3"]["inputs"]["device"] = device
    p["4"]["inputs"]["chunk_size"] = 2
    p["5"]["inputs"]["prefix"] = "repair_original"
    original = {k: v for k, v in p.items() if k in ("1", "2", "3", "4", "5", "9", "11")}
    output, _ = c.execute("05_repair_original", original)
    raw_file = c.host / "output" / output["11"]["text"][0] / "take.npz"
    before = check_take(raw_file, 10)
    digest = hashlib.sha256(raw_file.read_bytes()).hexdigest()
    assert np.array_equal(before["shots"], [0] * 5 + [1] * 5)
    detail = json.loads(output["9"]["text"][0])
    assert detail["start_seconds"] == 9.5
    anchor = 7
    box = np.clip(before["boxes"][anchor], 0, [detail["width"], detail["height"]] * 2)
    p["12"] = dict(class_type="GNMLoadTake", inputs=dict(source="output/GNM", start=0, stop=0,
                                                        file=raw_file.relative_to(c.files).as_posix()))
    p["3"]["inputs"].update(cache="reuse", quality="review" if review else "fast")
    p["4"]["inputs"].update(repair_take=["12", 0], anchor_frame=anchor,
                              box=",".join(f"{value:.3f}" for value in box))
    p["5"]["inputs"]["prefix"] = "repair_result"
    p["8"]["inputs"]["filename_prefix"] = "GNM/videos/repair"
    p["2"]["inputs"]["start_time"] = 9.4
    c.expected_failure("05_repair_wrong_start", p, "4", "入点")
    p["2"]["inputs"]["start_time"] = 9.5
    p["1"]["inputs"]["file"] = "silent.mp4"
    c.expected_failure("05_repair_wrong_source", p, "4", "视频内容")
    p["1"]["inputs"]["file"] = "performance.mp4"
    fitted = next(c.files.glob("refine_fast_video_*/take.npz"), None)
    if fitted is not None:
        p["12"]["inputs"]["file"] = fitted.relative_to(c.files).as_posix()
        c.expected_failure("05_repair_already_fitted", p, "4", "未精修")
        p["12"]["inputs"]["file"] = raw_file.relative_to(c.files).as_posix()
    # The repair branch starts at 1000/3000 after timestamp indexing.
    asyncio.run(c.interrupt_after(p, "4", 1150, label="repair"))
    assert hashlib.sha256(raw_file.read_bytes()).hexdigest() == digest
    assert not list(c.files.glob("repair_result_*")) and not list((c.files / "videos").glob("repair*"))
    output, _ = c.execute("05_repair", p)
    report = json.loads(output["9"]["text"][0])
    info = report["shot_repair"]
    assert report["pipeline"] == "shot_repair" and report["valid"] == 10
    assert (info["first"], info["last"], info["anchor"], info["valid"], info["refit_steps"]) == (5, 9, 7, 5, 0)
    if review:
        counts = info["glr_review"]
        assert counts == report["glr_review"] and counts["accepted"] + counts["fallback"] == 5
    fixed_file = c.host / "output" / output["11"]["text"][0] / "take.npz"
    after = check_take(fixed_file, 10)
    assert hashlib.sha256(raw_file.read_bytes()).hexdigest() == digest
    with np.load(fixed_file, allow_pickle=False) as saved:
        meta = json.loads(str(saved["manifest"]))["meta"]
        assert meta["shot_repairs"][-1] == info and meta["source_start_seconds"] == 9.5
        assert re.fullmatch(r"[a-f0-9]{64}", meta["source_sample_sha256"])
        with (c.host / "input/performance.mp4").open("rb") as movie:
            assert meta["source_content_sha256"] == stream_sha256(movie)
    for key in before:
        stop = 10 if key in ("times", "shots") else 5
        assert np.array_equal(after[key][:stop], before[key][:stop]), key
    updated = np.any(after["points"] != before["points"], axis=(1, 2))
    assert updated[5:7].any() and updated[7] and updated[8:].any()
    assert not np.array_equal(after["expression"][5:], before["expression"][5:])
    return dict(shot=info, preserved_arrays=len(before), changed_observations=np.flatnonzero(updated).tolist(),
                video=check_video(output_file(c, output, 8), 10, True, .5), dual=check_dual(c))


def check_fast_video(c, q, report):
    """Exercise the real fallback and two-shot accelerated solver in the host."""
    import numpy as np

    def run(name, count, steps, accelerated):
        q["5"]["inputs"]["prefix"] = name
        output, cached = c.execute(name, q, timeout=1200)
        assert "3" not in cached
        info = json.loads(output["4"]["text"][0])
        assert info["valid"] == info["frames"] == count
        diagnostic = info["diagnostics"]
        for result in (info, diagnostic):
            assert result["fast_video_requested"] is q["3"]["inputs"]["fast_video"]
            assert result["fast_video"] is accelerated
        assert diagnostic["backend"] == "cpu" and diagnostic["executed_steps"] == steps
        segments = diagnostic["segments"]
        assert sum(item["optimized"] for item in segments) == count and not diagnostic["unchanged_frames"]
        assert {item["solver"] for item in segments} == ({"compact_video"} if accelerated else {"full"})
        report[name] = info
        path, = c.files.glob(f"{name}_*/take.npz")
        return path.parent, check_take(path, count)

    assert c.schema("GNMRefine")["input"]["optional"]["fast_video"][1]["default"] is False
    assert not report["refine"]["fast_video_requested"] and not report["refine"]["fast_video"]
    q["3"]["inputs"]["fast_video"] = True
    _, still = run("refine_still_fallback", 1, 250, False)
    reference = check_take(next(c.files.glob("fitted_*/take.npz")), 1)
    for key in reference:
        assert np.allclose(still[key], reference[key], atol=1e-5, rtol=0), key
    history = json.loads((c.run / "05_full.json").read_text("utf8"))
    source = c.host / "output" / history["outputs"]["11"]["text"][0] / "take.npz"
    raw = check_take(source, 150)
    q["2"]["inputs"].update(source="output/GNM", file=source.relative_to(c.files).as_posix(), start=0, stop=0)
    curves = c.prompt(4)
    q["6"], q["7"] = curves["1"], curves["3"]
    q["7"]["inputs"].update(assets=["6", 0], params=["3", 0])
    q["5"]["inputs"]["curves"] = ["7", 0]
    q["2"]["inputs"]["stop"] = 3
    samples = []
    for enabled in (False, True):
        q["3"]["inputs"]["fast_video"] = enabled
        directory, take = run("refine_clip_" + ("fast" if enabled else "reference"), 3, 500, enabled)
        assert np.array_equal(take["times"], raw["times"][:3])
        values = np.asarray(json.loads((directory / "curves.json").read_text("utf8"))["values"])
        assert values.shape == (3, 68) and np.isfinite(values).all()
        samples.append(values)
    delta = float(np.abs(samples[1] - samples[0]).max())
    assert delta < .01, delta
    report["refine_clip_max_openxr_delta"] = delta
    q["2"]["inputs"]["stop"] = 0
    directory, refined = run("refine_fast_video", 150, 1250, True)
    for key in ("times", "shots", "valid"):
        assert np.array_equal(raw[key], refined[key]), key
    assert all(np.isfinite(v).all() for v in refined.values())
    assert not np.array_equal(raw["expression"], refined["expression"])
    result = json.loads((directory / "curves.json").read_text("utf8"))
    assert np.array_equal(result["times"], refined["times"])
    values = np.asarray(result["values"])
    assert values.shape == (150, 68) and np.isfinite(values).all()
    with (directory / "curves.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    assert np.array_equal([float(row["seconds"]) for row in rows], refined["times"])
    assert [int(row["frame"]) for row in rows] == result["frames"] == list(range(150))
    assert np.array_equal(result["valid"], refined["valid"])
    assert np.array_equal(result["shots"], refined["shots"])
    from_csv = np.array([[float(row[name]) for name in result["names"]] for row in rows])
    assert np.allclose(from_csv, values, rtol=0, atol=1e-6)


def check_animation(c, device, media):
    """Read every output from the actual 07/08 graphs and retry interrupted exports."""
    import numpy as np
    counts = c.request("/object_info")
    assert all(name in counts for name in ("GNMTakeRange", "GNMSaveLive2D", "GNMSaveAnimatedGLB"))
    result = {}

    def folder(output, key):
        relative = Path(output[str(key)]["text"][0])
        path = c.host / "output" / relative
        assert path.resolve().is_relative_to(c.files.resolve())
        return path, json.loads((path / "manifest.json").read_text("utf-8"))

    def animation_files(output, expected):
        directory, mesh = folder(output, 10)
        assert mesh["frames"] == len(expected) and mesh["valid"] == len(expected)
        np.testing.assert_array_equal(mesh["times_s"], expected)
        covered = []
        for part in mesh["parts"]:
            with (directory / part["file"]).open("rb") as file:
                head = file.read(20)
                assert head[:4] == b"glTF" and head[16:] == b"JSON"
                info = json.loads(file.read(int.from_bytes(head[12:16], "little")))
                with (directory / part["file"]).open("rb") as raw:
                    assert stream_sha256(raw) == part["sha256"]
                prim = info["meshes"][0]["primitives"][0]
                size = info["accessors"][prim["attributes"]["POSITION"]]["count"]
                assert size == 17821
                rows = list(range(part["start"], part["stop"]))
                covered.extend(rows)
                assert len(rows) == part["frames"] and len(prim.get("targets", [])) == len(rows) - 1
                if len(rows) == 1:
                    assert part["static"]
                    continue
                sampler = info["animations"][0]["samplers"][0]
                acc = info["accessors"][sampler["input"]]
                view = info["bufferViews"][acc["bufferView"]]
                file.seek(8 + view.get("byteOffset", 0) + acc.get("byteOffset", 0), 1)
                pts = np.frombuffer(file.read(acc["count"] * 4), dtype="<f4")
                np.testing.assert_allclose(pts, expected[rows] - expected[rows[0]], atol=1e-6)
        assert covered == list(range(len(expected)))
        directory, live = folder(output, 11)
        data = (directory / live["file"]).read_bytes()
        assert hashlib.sha256(data).hexdigest() == live["sha256"]
        doc = json.loads(data)
        assert doc["Version"] == 3 and doc["Meta"]["CurveCount"] == live["channels"] == 11
        assert len({curve["Id"] for curve in doc["Curves"]}) == 11
        with (directory / live["clock"]["file"]).open(encoding="utf-8", newline="") as file:
            clock = list(csv.DictReader(file))
        assert len(clock) == len(expected) + 1 and clock[-1]["event"] == "end"
        np.testing.assert_array_equal([float(r["elapsed_s"]) for r in clock[:-1]], expected - expected[0])
        assert abs(float(clock[-1]["elapsed_s"]) - doc["Meta"]["Duration"]) < 1.e-8
        return dict(glb_frames=covered, parts=mesh["files"], live_channels=live["channels"],
                    clock_count=len(clock), duration=doc["Meta"]["Duration"])

    p = c.prompt(7)
    p["3"]["inputs"]["device"] = device
    out, _ = c.execute("07_animation", p)
    src = folder(out, 9)[0] / "take.npz"
    original = check_take(src, 30)
    result["standard"] = animation_files(out, original["times"])
    assert result["standard"]["parts"] == 1
    q = c.prompt(8)
    out, _ = c.execute("08_resume", q)
    detail = json.loads(out["9"]["text"][0])
    assert detail["start"] == 5 and detail["stop"] == 25 and detail["valid"] == 20
    assert detail["source_linked"] and detail["source"]["identity_check"] == "content_and_timing"
    assert json.loads(out["10"]["text"][0])["source_check"] == "content_and_timing"
    edited = check_take(folder(out, 11)[0] / "take.npz", 20)
    for key in ("valid", "times", "identity", "boxes", "points", "sigmas", "K", "shots"):
        np.testing.assert_array_equal(edited[key], original[key][5:25])
    assert not np.array_equal(edited["expression"], original["expression"][5:25])
    result["resume"] = dict(selection=detail, video=check_video(output_file(c, out, 7), 20, True, .5))

    # No active source: animation is still available, without a VIDEO output consumer.
    s = {k: q[k] for k in ("1", "3", "4", "9")}
    s["4"]["inputs"].pop("source")
    s["4"]["inputs"].update(mode="valid_run", start=2, stop=22)
    s["12"] = dict(class_type="GNMSaveAnimatedGLB", inputs={**p["6"]["inputs"], "assets": ["3", 0],
                                                             "params": ["4", 0], "prefix": "glb_retry",
                                                             "part_frames": 8, "weights": "sparse"})
    s["13"] = dict(class_type="PreviewAny", inputs=dict(source=["12", 0]))
    asyncio.run(c.interrupt_after(s, "12", 2, label="glb"))
    assert not list(c.files.glob("*glb_retry*"))
    out, cached = c.execute("07_glb_retry", s)
    assert "4" in cached and not json.loads(out["9"]["text"][0])["source_linked"]
    record = folder(out, 13)[1]
    assert [item["frames"] for item in record["parts"]] == [8, 8, 4]
    result["retry"] = dict(parts=record["files"], weights=record["weights"])

    # A silent copy with exactly the same face frames has a different file identity.
    invalid = c.prompt(8)
    invalid["2"]["inputs"].update(file="silent.mp4")
    invalid = {k: invalid[k] for k in ("1", "2", "4", "9")}
    c.expected_failure("08_wrong_source", invalid, "4", "视频内容")
    invalid = c.prompt(8)
    invalid["4"]["inputs"].update(mode="shot", index=1)
    invalid = {k: invalid[k] for k in ("1", "2", "4", "9")}
    c.expected_failure("08_unavailable_shot", invalid, "4", "区间编号")
    invalid = {k: p[k] for k in ("1", "2", "3", "4", "7", "8", "11")}
    invalid["8"]["inputs"].update(prefix="live_bad", mapping='{"ParamAngleZ":{"id":"ParamAngleY"}}')
    c.expected_failure("07_duplicate_ids", invalid, "8", "重复")
    assert not list(c.files.glob("*live_bad*"))
    invalid["8"]["inputs"].update(prefix="live_custom", mapping='{"ParamAngleZ":{"enabled":false}}')
    out, _ = c.execute("07_custom_ids", invalid)
    location, custom = folder(out, 11)
    saved = json.loads((location / custom["file"]).read_text("utf-8"))
    assert custom["channels"] == saved["Meta"]["CurveCount"] == len(saved["Curves"]) == 10
    assert "ParamAngleZ" not in {row["Id"] for row in saved["Curves"]}
    result["custom_ids"] = custom["channels"]

    # Replace just the background with a same-length source. Overlay and audio branches
    # must check the file binding even if the preview looks identical.
    wrong = c.prompt(5)
    wrong["1"]["inputs"]["file"] = "silent.mp4"
    wrong["4"] = dict(class_type="GNMLoadTake", inputs=dict(source="output/GNM", file="@animation", start=0, stop=0))
    wrong["7"]["inputs"]["mode"] = "overlay"
    wrong = {k: wrong[k] for k in ("1", "2", "4", "6", "7", "10")}
    c.expected_failure("08_wrong_overlay", wrong, "7", "视频内容")
    assert not list((c.host / "temp").rglob("*.part"))

    if media:
        # Preserve both a crop and a previously trimmed start on a variable-time source.
        clip = c.prompt(7)
        clip["3"]["inputs"]["device"] = device
        clip["1"]["inputs"]["file"] = "vfr.mp4"
        clip["2"]["inputs"].update(start_time=.20, duration=1.46)
        crop = dict(x=8, y=8, width=368, height=464)
        clip["13"] = dict(class_type="VideoCrop", inputs=dict(video=["2", 0], crop={"crop": crop}))
        clip["4"]["inputs"]["video"] = ["13", 0]
        clip["5"]["inputs"]["prefix"] = "vfr_animation"
        clip["6"]["inputs"].update(part_frames=7, prefix="vfr_animation_glb")
        out, _ = c.execute("07_vfr_cropped", clip)
        location, header = folder(out, 9)
        count = header["frames"]
        assert count > 7
        take = check_take(location / "take.npz", count)
        report = animation_files(out, take["times"])
        assert report["parts"] >= 2
        select = c.prompt(8)
        select["1"]["inputs"].update(file=location.name + "/take.npz", start=1, stop=count - 1)
        select["2"]["inputs"]["file"] = "vfr.mp4"
        select["4"]["inputs"].update(start=1, stop=8)
        out, _ = c.execute("08_vfr_resume", select)
        detail = json.loads(out["9"]["text"][0])
        assert detail["first_frame"] == 2 and detail["source"]["crop"] == [8, 8, 368, 464]
        times = take["times"][2:9]
        first = times[0]
        np.testing.assert_array_equal(check_take(folder(out, 11)[0] / "take.npz", 7)["times"], times)
        check = check_video(output_file(c, out, 7), 7, True, frame_times=times - first,
                            duration=take["times"][9] - first)
        result["vfr"] = dict(animation=report, selection=detail, video=check)
    assert not list(c.files.glob(".*"))
    return result


def check_long_motion(c, path, count):
    """Re-open a long NPZ independently, without re-running GMR or decoding the source."""
    from csv import DictReader
    import math

    p = c.prompt(7)
    p = {k: p[k] for k in ("3", "7", "8", "11")}
    p["3"]["inputs"].update(scope="mapper", cache="low_memory")
    p["4"] = dict(class_type="GNMLoadTake", inputs=dict(
        source="output/GNM", file=path.relative_to(c.files).as_posix(), start=0, stop=0))
    p["8"]["inputs"]["prefix"] = "live_long"
    out, _ = c.execute("07_long_live", p, timeout=max(900, count))
    folder = c.host / "output" / out["11"]["text"][0]
    data = json.loads((folder / "manifest.json").read_text("utf8"))
    with (folder / data["file"]).open("rb") as f:
        assert stream_sha256(f) == data["sha256"]
    clock = data["clock"]
    assert data["frames"] == clock["frame_rows"] == count and data["channels"] == 11
    assert clock["segments"] == math.ceil(count / 450)
    assert abs(clock["end_s"] - count / 10) <= .001
    with (folder / clock["file"]).open("rt", encoding="utf8", newline="") as f:
        assert sum(1 for row in DictReader(f)) == count + 1
    for filename, expected in (("performance_segments/index.json", clock["segments"]),
                               (clock["sync"]["index"], clock["sync"]["segments"])):
        index = folder / filename
        parts = json.loads(index.read_text("utf8"))["segments"]
        assert len(parts) == expected > 0
        offset = 0
        for part in parts:
            doc = json.loads((index.parent / part["file"]).read_text("utf8"))
            assert doc["Meta"]["CurveCount"] == len(doc["Curves"]) == 11
            assert part["first_frame_1based"] == offset + 1
            assert abs(part["start_s"] - offset / 10) < .001
            offset = part["last_frame_1based"]
            assert abs(part["start_s"] + part["duration_s"] - offset / 10) < .001
        assert offset == count
    return dict(frames=count, channels=data["channels"], clock=clock, sha256=data["sha256"])


def verify(c, args):
    import numpy as np
    from PIL import Image
    c.record("idle")
    report = dict(device=args.device)
    if args.animation_only:
        report["animation"] = check_animation(c, args.device, args.media)
        report["metadata_checked"] = check_metadata(c.files, expected=(".mp4",))
        finish_checks(c, report)
        return
    if args.cuda_host:
        report["cuda_host"] = check_cuda_host(c, args.device)
        if args.sampler_only:
            report["metadata_checked"] = check_metadata(c.files, expected=(".png", ".latent"))
            finish_checks(c, report)
            return
    elif args.mixed:
        report["unmasked_latents"] = sampler_check(c, False)
    output, _ = c.execute("01_portrait", c.prompt(1))
    role = c.host / "output" / output["9"]["text"][0] / "take.npz"
    check_take(role, 1)
    for n in (4, 11, 13):
        with Image.open(output_file(c, output, n)) as image:
            assert image.size == (384, 480) and np.ptp(np.asarray(image)) > 0
    if args.mixed and not args.cuda_host:
        report["masked_latents"] = sampler_check(c, True)
    check_named_model(c, output)
    check_controls(c, args.device, args.models)
    check_mesh(c)
    p = c.prompt(2)
    p["2"]["inputs"]["start_time"] = 1.5
    for node in ("4", "6"):
        p[node]["inputs"]["device"] = args.device
    p["20"] = dict(class_type="GNMSaveTake", inputs=dict(params=["7", 0], prefix="driver", curve_format="both"))
    output, _ = c.execute("02_audio", p)
    report["audio"] = check_video(output_file(c, output, 13), 30, True, .5)
    driver = next(c.files.glob("driver_*/take.npz"))
    performance = next(c.files.glob("performance_*/take.npz"))
    ref = check_take(driver, 30)
    original = check_take(performance, 30)
    check_legacy(c, p, original)
    c.execute("02_restore", p)
    existing = set(c.files.glob("performance_*/take.npz"))
    p["11"]["inputs"]["yaw"] = 15.
    _, cached = c.execute("02_camera", p)
    assert {"5", "7", "9", "14"} <= cached
    assert existing == set(c.files.glob("performance_*/take.npz"))
    p["21"] = dict(class_type="GNMTemplate", inputs=dict(assets=["10", 0]))
    p["9"]["inputs"]["target"] = ["21", 0]
    p["14"]["inputs"]["prefix"] = "template"
    _, cached = c.execute("02_target", p)
    assert {"5", "7"} <= cached and "9" not in cached
    alternate = check_take(next(c.files.glob("template_*/take.npz")), 30)
    assert not np.array_equal(alternate["identity"], original["identity"])
    assert np.array_equal(alternate["expression"], original["expression"])
    p["1"]["inputs"]["file"] = "silent.mp4"
    output, _ = c.execute("02_silent", p)
    report["silent"] = check_video(output_file(c, output, 13), 30, False)
    for i in range(10):
        _, cached = c.execute(f"02_repeat_{i:02d}", p)
        assert {"5", "7", "9", "11", "13", "14"} <= cached
    p = c.prompt(2)
    p["2"]["inputs"].update(start_time=4.3, duration=1.)
    p["14"]["inputs"]["prefix"] = "interrupt_check"
    p["13"]["inputs"]["filename_prefix"] = "GNM/videos/interrupt_check"
    asyncio.run(c.interrupt_after(p, "5"))
    assert not list(c.files.rglob("interrupt_check*"))
    output, _ = c.execute("02_retry", p)
    check_video(output_file(c, output, 13), 10, True)
    check_curves(c, performance, role)
    check_stream(c, args.device, ref, args.long, report, args.parallel_render)
    if args.review:
        report["review"] = check_review(c, args.device)
    if args.media:
        report["media"] = check_media(c, args.device)
    if args.loops:
        p = c.prompt(5)
        p["1"]["inputs"]["file"] = "stress.mp4"
        p["2"]["inputs"]["duration"] = 0.
        p["3"]["inputs"]["device"] = args.device
        count = 150 * args.loops
        output, _ = c.execute("05_stress", p, timeout=max(900, 2 * count))
        detail = json.loads(output["9"]["text"][0])
        assert detail["valid"] == detail["frames"] == count and detail["max_batch_frames"] <= 8
        assert set(range(100, count, 150)) <= set(detail["shot_starts"])
        report["stress"] = dict(detail=detail, video=check_video(output_file(c, output, 8), count, True, 0.))
        if args.animation and count > 450:
            take = c.host / "output" / output["11"]["text"][0] / "take.npz"
            report["long_live"] = check_long_motion(c, take, count)
    if args.fit:
        q = c.prompt(3)
        q = {k: q[k] for k in ("1", "2")}
        q["3"] = dict(class_type="GNMRefine", inputs=dict(assets=["1", 0], params=["2", 0], steps=250))
        q["4"] = dict(class_type="PreviewAny", inputs=dict(source=["3", 1]))
        q["5"] = dict(class_type="GNMSaveTake", inputs=dict(prefix="fitted", params=["3", 0], curve_format="both"))
        asyncio.run(c.interrupt_after(q, "3", 3))
        assert not list(c.files.glob("fitted_*"))
        output, _ = c.execute("refine_250", q)
        report["refine"] = json.loads(output["4"]["text"][0])
        assert report["refine"]["diagnostics"]["executed_steps"] == 250
        check_take(next(c.files.glob("fitted_*/take.npz")), 1)
        if args.fast_video:
            check_fast_video(c, q, report)
    if args.repair:
        report["repair"] = check_repair(c, args.device, args.review)
        report["cuts"] = check_cuts(c, args.device)
    if args.animation:
        report["animation"] = check_animation(c, args.device, args.media)
    report["metadata_checked"] = check_metadata(c.files)
    finish_checks(c, report)


def finish_checks(c, report):
    assert "External network denied" not in (c.run / "host.log").read_text("utf8", errors="replace")
    (c.run / "verified.json").write_text(json.dumps(report, indent=2), "utf8")
    print("All selected isolated queue checks passed", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", type=Path, required=True, help="clean ComfyUI source checkout")
    parser.add_argument("--package", type=Path, default=ROOT / "ComfyUI_GNM")
    parser.add_argument("--models", type=Path, default=ROOT / "models")
    parser.add_argument("--samples", type=Path, default=ROOT / "examples/First-Take")
    parser.add_argument("--runs", type=Path, default=ROOT / "work/queue-tests")
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--device", choices=("cpu", "auto", "gpu", *CUDA_DEVICES), default="cpu")
    parser.add_argument("--fit", action="store_true", help="require optional JAX and test Refine")
    parser.add_argument("--fast-video", action="store_true",
                        help="also test Refine video acceleration and still-image fallback, implies --fit --long")
    parser.add_argument("--review", action="store_true",
                        help="require the large GLR and check landmark review on CPU or selected CUDA devices")
    parser.add_argument("--repair", action="store_true",
                        help="test shot correction, source checks, manual cuts and the 06 example")
    parser.add_argument("--long", action="store_true", help="also process the full First-Take sample")
    parser.add_argument("--parallel-render", action="store_true",
                        help="require Windows 2-3 frame parallel render, cancel and retry a 720p clip")
    parser.add_argument("--loops", type=int, default=0, help="also stress-test a repeated First-Take clip")
    parser.add_argument("--media", action="store_true",
                        help="exercise HD/UHD decoding, VFR cuts, delayed stereo and millisecond PCM timestamps")
    parser.add_argument("--mixed", action="store_true", help="exercise native KSampler with a test-only tiny U-Net")
    parser.add_argument("--animation", action="store_true", help="run examples 07 and 08 and verify animation files")
    parser.add_argument("--animation-only", action="store_true", help="test only clips, animations and source relinking")
    parser.add_argument("--cuda-host", action="store_true",
                        help="use a native NVIDIA torch host and test small and SD1.5-shaped random U-Nets")
    parser.add_argument("--sampler-only", action="store_true",
                        help="only run the CUDA KSampler and GNM coexistence suite (requires --cuda-host)")
    parser.add_argument("--serve", action="store_true", help="keep the private test host open until Ctrl+C")
    parser.add_argument("--practice", type=Path, help="with --serve, load the exact media from the supplied example folder")
    args = parser.parse_args()
    if args.parallel_render:
        args.long = True
    if args.practice is not None and not args.serve:
        parser.error("--practice requires --serve")
    if args.animation_only and any((args.fit, args.fast_video, args.repair, args.review, args.long, args.loops,
                                    args.mixed, args.cuda_host, args.sampler_only, args.serve)):
        parser.error("--animation-only supports --media but no unrelated suites")
    if args.fast_video:
        args.fit = args.long = True
    if args.sampler_only and not args.cuda_host:
        parser.error("--sampler-only requires --cuda-host")
    if args.sampler_only and any((args.media, args.repair, args.review, args.long, args.fit, args.loops, args.animation)):
        parser.error("--sampler-only cannot be combined with independent full-queue checks")
    if not __debug__:
        parser.error("Do not disable assertions with -O when running this acceptance test")
    if (not (args.package / "__init__.py").is_file() or
            not all((node_root(args.package) / name).is_file() for name in ("__init__.py", "nodes.py", "host.py"))):
        parser.error("--package must be the ComfyUI_GNM directory or an extracted Registry package")
    if node_root(args.package) != args.package and any(
            (args.package / name).exists() for name in ("models", "work", "release", "runtime", "data", ".venv")):
        parser.error("--package must be a clean package, not a development workspace")
    if args.runs.resolve().is_relative_to(args.package.resolve()):
        parser.error("--runs must be outside the plugin directory")
    if not 0 <= args.loops <= 200000 // 150:
        parser.error("Provide a nonnegative loop count totaling at most 200000 frames")
    if not 0 <= args.port <= 65535:
        parser.error("--port must be between 0 and 65535")
    if not (args.host / "main.py").is_file():
        parser.error("Provide a clean host checkout")
    if args.practice is None and not (args.samples / "source.mp4").is_file():
        parser.error("Provide First-Take samples or use --serve --practice with the example folder")
    args.runs.mkdir(exist_ok=True, parents=True)
    run = Path(tempfile.mkdtemp(prefix="queue-", dir=args.runs)).resolve()
    print("Run directory", run, flush=True)
    isolate(run)
    host = prepare(args, run)
    port = args.port or available_port()
    with (run / "host.log").open("wb") as log:
        process = subprocess.Popen([sys.executable, "-I", "-B", "-X", "utf8", "-u", str(Path(__file__).resolve()),
                                    "_host", str(run), str(port)], cwd=host,
                                   stdout=log, stderr=subprocess.STDOUT)
        try:
            (run / "server.json").write_text(json.dumps({"pid": process.pid, "port": port}), "utf8")
            client = Queue(port, run, process)
            client.connect()
            client.audit_offline()
            if args.serve:
                process.wait()
            else:
                verify(client, args)
        finally:
            if process.poll() is None:
                # On Windows a venv launcher may have spawned the real interpreter.
                import psutil
                children = psutil.Process(process.pid).children()
                for child in children:
                    if str(run) in child.cmdline() and "_host" in child.cmdline():
                        child.terminate()
                if not children:
                    process.terminate()
                process.wait(timeout=30)


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "_host":
        serve(Path(sys.argv[2]), int(sys.argv[3]))
    else:
        main()
