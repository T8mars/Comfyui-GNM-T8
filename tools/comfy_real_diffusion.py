"""Exercise a trained, local SD 1.5 pipeline in a disposable CUDA host.

No remote calls or installation. Supply the three unmodified safetensors from
stable-diffusion-v1-5/stable-diffusion-v1-5 revision
451f4fe16113bff5a5d2269ed5ad43b0592e9a14 in --weights (see WEIGHTS below).

Each run also starts a second clean, native-only host. It receives the exact
same image mask via LoadImageMask and must reproduce every latent and pixel.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import comfy_queue as queue

WEIGHTS = {
    "diffusion_models": ("unet/diffusion_pytorch_model.fp16.safetensors", 1719125304,
                         "c83908253f9a64d08c25fc90874c9c8aef9a329ce1ca5fb909d73b0c83d1ea21"),
    "text_encoders": ("text_encoder/model.fp16.safetensors", 246144864,
                      "77795e2023adcf39bc29a884661950380bd093cf0750a966d473d1718dc9ef4e"),
    "vae": ("vae/diffusion_pytorch_model.fp16.safetensors", 167335342,
            "4fbcf0ebe55a0984f5a5e00d8c4521d52359af7229bb4d81890039d2aa16dd7c"),
}


def verify_weights(directory):
    verified = {}
    for name, (remote, size, sha) in WEIGHTS.items():
        path = directory / name / ("sd15-" + name + ".safetensors")
        if path.stat().st_size != size:
            raise ValueError("Unexpected file size for " + remote)
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != sha:
                raise ValueError("Unexpected SHA-256 for " + remote)
        verified[name] = dict(source=remote, size=size, sha256=sha)
    return verified


def graph(c, job, device, *, masked, steps=12, seed=17, cache="reuse"):
    def node(name, **inputs):
        return dict(class_type=name, inputs=inputs)

    p = {}
    if masked and device == "native":
        p["1"] = node("LoadImageMask", image="mask.png", channel="red")
        p["43"] = node("SetLatentNoiseMask", samples=["42", 0], mask=["1", 0])
        p["12"] = node("MaskToImage", mask=["1", 0])
        p["13"] = node("PreviewImage", images=["12", 0])
    elif masked:
        base = c.prompt(1)
        p = {k: base[k] for k in ("1", "2", "3", "5", "6", "7", "10", "12", "13")}
        for key in ("2", "5"):
            p[key]["inputs"].update(device=device, cache=cache)
        p["43"] = node("SetLatentNoiseMask", samples=["42", 0], mask=["10", 1])
        p["48"] = node("GNMSaveTake", params=["6", 0], prefix=job + "_params", curve_format="both")
        p["49"] = node("PreviewAny", source=["48", 0])
    prefix = "GNM/trained/" + job
    p.update({
        "37": node("CLIPLoader", clip_name="sd15-text_encoders.safetensors", type="stable_diffusion",
                   device="default"),
        "38": node("CLIPTextEncode", clip=["37", 0], text=(
            "handmade turquoise ceramic theatrical mask with golden inlays on deep navy background, "
            "decorative object, catalog product photo, centered composition, studio light")),
        "39": node("CLIPTextEncode", clip=["37", 0],
                   text="letters, text, watermark, human, skin, hands, person, low quality, blurry"),
        "40": node("VAELoader", vae_name="sd15-vae.safetensors"),
        "41": node("UNETLoader", unet_name="sd15-diffusion_models.safetensors", weight_dtype="default"),
        "42": node("EmptyLatentImage", width=384, height=480, batch_size=1),
        "44": node("KSampler", model=["41", 0], positive=["38", 0], negative=["39", 0],
                   latent_image=["43" if masked else "42", 0], seed=seed, steps=steps, cfg=7.,
                   sampler_name="euler", scheduler="normal", denoise=1.),
        "45": node("SaveLatent", samples=["44", 0], filename_prefix=prefix),
        "46": node("VAEDecode", samples=["44", 0], vae=["40", 0]),
        "47": node("SaveImage", images=["46", 0], filename_prefix=prefix),
    })
    return p


def trial(c, job, device, *, masked, cache="reuse"):
    import numpy as np
    from PIL import Image
    from safetensors.numpy import load_file

    out, cached = c.execute(job, graph(c, job, device, masked=masked, cache=cache))
    if "44" in cached or "46" in cached:
        raise RuntimeError("Expected a fresh result from the trained sampler and VAE")
    latent = load_file(str(queue.output_file(c, out, 45, "latents")))["latent_tensor"]
    assert latent.shape == (1, 4, 60, 48) and np.isfinite(latent).all()
    mask_file = None
    if masked:
        mask_file = queue.output_file(c, out, 13)
    details = queue.verify_latent_mask(latent, mask_file)
    if masked:
        assert 0 < details["active_latents"] < 60 * 48
        with Image.open(mask_file) as source:
            mono = source.convert("L")
            details["mask_sha256"] = hashlib.sha256(mono.tobytes()).hexdigest()
            if device != "native" and job == "masked":
                # Keep RGB input for the same PyAV conversion path as PreviewImage.
                mono.convert("RGB").save(c.run / "mask.png")
    if masked and device != "native":
        take = c.host / "output" / out["49"]["text"][0] / "take.npz"
        queue.check_take(take, 1)
        with np.load(take, allow_pickle=False) as f:
            meta = json.loads(str(f["manifest"]))["meta"]
        status = queue.check_prediction(meta, device, 1)
        details.update(prediction=meta["prediction"], tracking=meta["tracking"],
                       tensor_core=status, tracking_acceleration=meta.get("tracking_acceleration"))
    with Image.open(queue.output_file(c, out, 47)) as image:
        rgb = np.asarray(image.convert("RGB"))
    assert rgb.shape == (480, 384, 3) and np.std(rgb) > 3
    details.update(steps=12, seed=17, size=[384, 480], image_std=float(rgb.std()),
                   latent_sha256=hashlib.sha256(latent.tobytes()).hexdigest(),
                   image_sha256=hashlib.sha256(rgb.tobytes()).hexdigest())
    return details, latent, rgb


def verify(c, device, weights):
    import numpy as np
    cards = c.request("/system_stats")["devices"]
    if not any(card.get("type") == "cuda" for card in cards):
        raise RuntimeError("CUDA host required")
    names = sorted(n for n in c.request("/object_info") if n.startswith("GNM"))
    assert len(names) == (0 if device == "native" else 16)
    c.record("idle")
    c.audit_offline()
    deterministic = (c.run / "deterministic").exists()
    result = dict(weights=weights, random_weights=False, host_device="cuda", gnm_device=device,
                  deterministic=deterministic, gnm_nodes=len(names), trials={})
    cases = result["trials"]
    cases["plain_before"], z0, p0 = trial(c, "plain_before", device, masked=False)
    # Establish a repeated plain host baseline across unload/reload before any
    # GNM code is executed. Compare using exact pixels if determinism permits.
    c.request("/free", {"unload_models": True, "free_memory": True})
    time.sleep(1)
    cases["plain_control"], zc, pc = trial(c, "plain_control", device, masked=False)
    cases["masked"], z1, p1 = trial(c, "masked", device, masked=True)
    assert cases["masked"]["active_latents"] < cases["plain_before"]["active_latents"]
    assert not np.array_equal(p0, p1)
    cancel = graph(c, "cancelled", device, masked=True, steps=20, seed=35)
    cancel.pop("48", None)
    cancel.pop("49", None)
    asyncio.run(c.interrupt_after(cancel, "44", 2, label="trained"))
    assert not list((c.files / "trained").glob("cancelled*"))
    c.request("/free", {"unload_models": True, "free_memory": True})
    time.sleep(1)
    cases["retry"], z2, p2 = trial(c, "retry", device, masked=True, cache="low_memory")
    cases["plain_after"], z3, p3 = trial(c, "plain_after", device, masked=False)
    for name, (za, zb, pa, pb) in {"control": (z0, zc, p0, pc), "without_gnm": (zc, z3, pc, p3),
                                   "with_gnm": (z1, z2, p1, p2)}.items():
        z, rgb = np.abs(za - zb), np.abs(pa.astype(np.int16) - pb)
        result[name] = dict(latent_max_abs=float(z.max()), latent_mean_abs=float(z.mean()),
                            rgb_max_abs=int(rgb.max()), rgb_mean_abs=float(rgb.mean()),
                            rgb_rms=float(np.sqrt(np.mean(np.square(rgb, dtype=np.float64)))))
        print(name, result[name], flush=True)
    (c.run / "comparison.json").write_text(json.dumps(result, indent=2), "utf8")
    # The host may change exact numerics across a mask/unmask transition,
    # including in deterministic mode. Keep the measured deltas and compare
    # each stage against the identical native-only sequence in a second process.
    assert cases["masked"]["mask_sha256"] == cases["retry"]["mask_sha256"]
    assert result["control"]["latent_max_abs"] == result["control"]["rgb_max_abs"] == 0
    result["metadata_checked"] = queue.check_metadata(c.files, expected=(".png", ".latent"))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("host", "models", "package", "weights", "runs"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "gpu", *queue.CUDA_DEVICES), default="cuda")
    parser.add_argument("--deterministic", action="store_true", help="request the host's deterministic torch mode")
    parser.add_argument("--samples", type=Path, default=TOOLS.parent / "examples/First-Take")
    parser.add_argument("--ffmpeg", default="ffmpeg")
    args = parser.parse_args()
    if not sys.flags.isolated or not __debug__:
        parser.error("Run with -I -B and without -O")
    root = args.runs.resolve()
    if any(root.is_relative_to(p.resolve()) for p in (args.host, args.package, args.models, args.weights)):
        parser.error("Choose a separate output directory")
    root.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix="trained-", dir=root)).resolve()
    print("Run", run, flush=True)
    queue.isolate(run)
    verified = verify_weights(args.weights)
    measured = sequence(args, run, verified)
    native = run / "native"
    native.mkdir()
    baseline = sequence(args, native, verified, run / "mask.png")
    comparisons = {}
    for name, trial in measured["trials"].items():
        ref = baseline["trials"][name]
        for key in ("latent_sha256", "image_sha256", "mask_sha256"):
            if key in trial or key in ref:
                assert trial[key] == ref[key], (name, key, trial[key], ref[key])
        comparisons[name] = {"latent_equal": True, "rgb_equal": True, "mask": "mask_sha256" in ref}
    measured.update(native=baseline, matched=comparisons)
    (run / "verified.json").write_text(json.dumps(measured, indent=2), "utf8")
    print("All five outputs match the native-only host exactly, including retry after interruption.")


def sequence(args, run, verified, reference_mask=None):
    args.mixed = args.cuda_host = args.repair = args.loops = args.media = args.serve = False
    args.practice = None
    host = queue.prepare(args, run)
    if reference_mask:
        (run / "native-only").touch()
        (host / "input/mask.png").write_bytes(reference_mask.read_bytes())
    (run / "cuda-host").touch()
    if args.deterministic:
        (run / "deterministic").touch()
    file = host / "extra_model_paths.yaml"
    cfg = json.loads(file.read_text("utf8"))
    cfg["local_sd"] = {kind: (args.weights / kind).resolve().as_posix() for kind in WEIGHTS}
    file.write_text(json.dumps(cfg, ensure_ascii=False), "utf8")
    port = queue.available_port()
    with (run / "host.log").open("xb") as log:
        proc = subprocess.Popen([sys.executable, "-I", "-B", "-X", "utf8", "-u", str(TOOLS / "comfy_queue.py"),
                                 "_host", str(run), str(port)], cwd=host, stdout=log, stderr=subprocess.STDOUT)
        try:
            client = queue.Queue(port, run, proc)
            client.connect()
            result = verify(client, "native" if reference_mask else args.device, verified)
            assert "External network denied" not in (run / "host.log").read_text("utf8", errors="replace")
            (run / "sequence.json").write_text(json.dumps(result, indent=2), "utf8")
            return result
        finally:
            if proc.poll() is None:
                import psutil
                children = psutil.Process(proc.pid).children()
                for child in children:
                    cmd = child.cmdline()
                    if str(run) in cmd and "_host" in cmd:
                        child.terminate()
                if not children:
                    proc.terminate()
                proc.wait(timeout=45)


if __name__ == "__main__":
    main()
