"""Read-only checkpoint and V2 checks. JSON goes to stdout."""
import argparse
import importlib
import importlib.metadata as metadata
import json
import platform
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from src import pipeline as pl


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def compare(reference, candidate):
    # Float32 convolution sums can be ordered differently across backends.
    # Compare restored probabilities, not logits. Report threshold flips separately.
    ref_score, ref_label, ref_mask, ref_map = reference
    score, label, mask, prob = candidate
    require(ref_map.shape == prob.shape and ref_mask.shape == mask.shape, "shape mismatch")
    require(np.isfinite(prob).all() and np.isfinite(ref_map).all(), "non-finite map")
    error = float(np.max(np.abs(ref_map - prob)))
    delta = abs(float(score) - float(ref_score))
    require(error <= 1e-4 and delta <= 1e-5 and ref_label == label,
            f"parity failure: map={error}, score={delta}, labels={ref_label}/{label}")
    return dict(max_abs=error, score_delta=delta, mask_flips=int(np.sum(ref_mask != mask)))


def gpu_probe():
    require(torch.cuda.is_available(), "PyTorch CUDA unavailable")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.reset_peak_memory_stats()
    x = torch.arange(16, device="cuda", dtype=torch.float32).reshape(4, 4)
    product = x @ x.T
    torch.testing.assert_close(product.cpu(), x.cpu() @ x.cpu().T)
    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(42)
        layer = torch.nn.Conv2d(1, 2, 3).cuda()
        sample = x.reshape(1, 1, 4, 4).requires_grad_()
        out = layer(sample)
        loss = out.square().mean()
        loss.backward()
        for tensor in (sample, layer.weight, layer.bias):
            require(tensor.grad is not None and torch.isfinite(tensor.grad).all()
                    and tensor.grad.abs().sum() > 0, "invalid gradient")
    torch.cuda.synchronize()
    return dict(name=torch.cuda.get_device_name(), runtime=torch.version.cuda,
                total_bytes=torch.cuda.get_device_properties(0).total_memory,
                matmul_sum=product.sum().item(), convolution=list(out.shape),
                loss=loss.item(), backward=True, synchronized=True,
                allocated_bytes=torch.cuda.memory_allocated(),
                peak_bytes=torch.cuda.max_memory_allocated())


def verify(profile):
    gpu = profile == "gpu"
    check = subprocess.check_output([sys.executable, "-m", "pip", "check"], text=True).strip()
    modules = ("numpy pandas PIL cv2 scipy scipy.io sklearn skimage matplotlib.pyplot "
               "seaborn tqdm yaml torch torchvision fastapi uvicorn httpx IPython ipykernel "
               "notebook jupyterlab src.inference src.sift_detector app.analysis_v2 app.api")
    for name in modules.split():
        importlib.import_module(name)
    import torchvision
    from fastapi.testclient import TestClient
    from app.api import app
    build = "+cu128" if gpu else "+cpu"
    require(torch.__version__ == "2.9.1" + build and torchvision.__version__ == "0.24.1" + build,
            "wrong torch/vision build")
    require(metadata.version("Pillow") == "12.3.0", "wrong Pillow")
    result = dict(profile=profile, python=sys.version, executable=sys.executable,
                  windows=platform.platform(), pip_check=check, imports=modules.split(),
                  versions={d.name: d.version for d in metadata.distributions()},
                  torch=torch.__version__, torchvision=torchvision.__version__,
                  cuda_available=torch.cuda.is_available(), runtime=torch.version.cuda)
    if gpu:
        result["gpu"] = gpu_probe()
    cpu = pl.load_pipeline(ROOT, torch.device("cpu"))
    device = pl.load_pipeline(ROOT, torch.device("cuda")) if gpu else cpu
    result["checkpoint_sha256"] = cpu[1]["checkpoint_sha256"]
    result["api_version"] = app.version
    require(app.version.startswith("2."), "V2 required")
    result["routes"] = {}
    result["images"] = {}
    with TestClient(app, base_url="http://localhost") as client:
        for route in ("/", "/api/health", "/api/metrics", "/api/science"):
            r = client.get(route)
            r.raise_for_status()
            result["routes"][route] = r.status_code
            if route == "/api/health":
                require(r.json()["unet_files_present"], "missing weights")
            elif route != "/":
                require(bool(r.json()), "empty response")
        for name in ("001_F.png", "001_O.png"):
            path = ROOT / "data/raw/comofod/CoMoFoD_small_v2" / name
            rgb = pl.read_rgb(path)
            ref = pl.infer(rgb, *cpu)
            actual = pl.infer(rgb, *device) if gpu else ref
            record = compare(ref, actual)
            r = client.post("/api/analyze?model=compare&details=true",
                            content=path.read_bytes(), headers={"Content-Type": "application/octet-stream"})
            r.raise_for_status()
            sift, unet = [m["report"] for m in r.json()["models"]]
            require(unet["device"] == ("cuda" if gpu else "cpu"), "wrong API device")
            require(abs(unet["score_image"] - actual[0]) <= 1e-5
                    and unet["prediction"] == actual[1], "API mismatch")
            record.update(cpu_score=float(ref[0]), api_score=unet["score_image"],
                          decision=unet["prediction"], sift=sift["score_correspondances"],
                          post_status=r.status_code)
            result["images"][name] = record
    if gpu:
        torch.cuda.synchronize()
        result["gpu"]["peak_with_inference_bytes"] = torch.cuda.max_memory_allocated()
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", required=True, choices=["cpu", "gpu"])
    print(json.dumps(verify(parser.parse_args().profile), indent=2, allow_nan=False))
