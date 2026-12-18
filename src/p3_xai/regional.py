"""Differentiable adapter for P2 v2/v3 regional heads, separate from the CLS-based D19.

No claim of validation: approve a revised D19 and run score-reproduction and
randomisation checks on real development images before reporting these maps.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

FULL_CROP = (0, 0, 512, 512)
TARGET = "mean_seed_max_region_logit"
INPUT = "full512_lungs_only_clahe_off"
PARITY_BUNDLE_FILES = ("bundle.json", "head.npz", "fusion.json")


class RegionalClassifier(nn.Module):
    tb_index = 0

    def __init__(self, backbone, processor, weights, bias):
        super().__init__()
        self.backbone = backbone
        self.processor = processor
        weights = torch.as_tensor(np.asarray(weights).copy(), dtype=torch.float32)
        bias = torch.as_tensor(np.asarray(bias).copy(), dtype=torch.float32)
        if weights.ndim != 3 or weights.shape[1] != 1 or bias.shape != weights.shape[:2]:
            raise ValueError("Expected seed weights [S,1,C] and bias [S,1]")
        self.head = nn.Linear(weights.shape[2], weights.shape[0])
        with torch.no_grad():
            self.head.weight.copy_(weights[:, 0])
            self.head.bias.copy_(bias[:, 0])
        self.input_size = int(backbone.config.image_size)
        self.class_names = ["tb"]

    def preprocess(self, image):
        image = np.asarray(image)
        rgb = np.repeat(image[:, :, None], 3, axis=2) if image.ndim == 2 else image
        return self.processor(images=[rgb], return_tensors="pt")["pixel_values"]

    def seed_region_logits(self, x):
        # No inference_mode: Grad-CAM needs gradients through the real score.
        dtype = next(self.backbone.parameters()).dtype
        tokens = self.backbone(pixel_values=x.to(dtype=dtype)).last_hidden_state
        g = self.backbone.config.image_size // self.backbone.config.patch_size
        patches = tokens[:, -g * g:, :].float()
        grid = patches.reshape(len(x), g, g, -1).permute(0, 3, 1, 2)
        regions = F.adaptive_avg_pool2d(grid, 12).permute(0, 2, 3, 1).reshape(len(x), 144, -1)
        regions = regions / regions.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        # P2's embed() and repool(12,12) each round to float16.
        regions = regions.to(torch.float16).float()
        regions = regions / regions.norm(dim=-1, keepdim=True).clamp_min(1e-9)
        regions = regions.to(torch.float16).float()
        return self.head(regions).permute(0, 2, 1)

    def forward(self, x):
        logits = self.seed_region_logits(x)
        # Ensemble score is mean(seed maxima), NOT max(mean region logits).
        return logits.max(dim=-1).values.mean(dim=-1, keepdim=True)


def from_bundle(bundle):
    from p2_cls import pipeline_v2 as p2
    embedder = p2._embedder(bundle)
    model = getattr(embedder, "model", None)
    processor = getattr(embedder, "proc", None)
    if model is None or processor is None:
        raise RuntimeError("P2 embedder must expose its model and proc; no substitute model is loaded")
    device = next(model.parameters()).device
    # Use the served encoder and processor, preserving revision and precision.
    return RegionalClassifier(model, processor, bundle["W"], bundle["b"]).to(device).eval()


class RegionalExplainer:
    """Reuse the served P2 model and apply its full-frame lung mask for every CAM."""

    def __init__(self, bundle):
        from p2_cls import pipeline_v2
        from .gradcam import GradCamExplainer

        self.bundle = bundle
        self.pipeline = pipeline_v2
        module = from_bundle(bundle)
        module.model_id = bundle["meta"]["model"]["model_id"]
        self.cam = GradCamExplainer(module)
        self.module = module
        self.spec = self.cam.spec

    def _mask(self, image512):
        image = np.asarray(image512)
        if image.shape != (512, 512) or image.dtype != np.uint8:
            raise ValueError("Regional Grad-CAM requires a full 512 × 512 uint8 image")
        return self.pipeline.lungs_only(image, self.bundle)[0]

    def __call__(self, image512):
        return self.cam(self._mask(image512), FULL_CROP)

    def score_parity(self, image512):
        """Compare the target score and seed peaks with the serving path."""
        masked = self._mask(image512)
        features = self.pipeline.regional_features(masked, self.bundle)
        served, displayed, served_peaks = self.pipeline.head(features, self.bundle)
        # The serving head exposes peak values. Recover the indices from the same
        # served features and linear heads, independently of the Grad-CAM adapter.
        weights, biases = self.bundle["W"], self.bundle["b"]
        served_logits = np.stack([features @ w[0] + b[0] for w, b in zip(weights, biases)])
        with torch.no_grad():
            x = self.spec.preprocess(masked).to(self.cam.device)
            logits = self.module.seed_region_logits(x)[0]
            peaks, regions = logits.max(dim=1)
            score = float(peaks.mean().item())
        if served_logits.shape != tuple(logits.shape) or np.shape(served_peaks) != (len(peaks),):
            raise ValueError("Serving and Grad-CAM seed/region layouts differ")
        if (not np.isfinite([served, score]).all() or not np.isfinite(displayed).all()
                or not np.isfinite(served_logits).all() or not np.isfinite(served_peaks).all()):
            raise ValueError("Non-finite regional classifier output")
        served_argmax = np.argmax(served_logits, axis=1).tolist()
        seed_argmax = regions.tolist()
        seed_errors = np.abs(np.asarray(served_peaks) - peaks.detach().cpu().numpy())
        return {"served_logit": float(served), "target_logit": score, "absolute_error": abs(score - served),
                "served_seed_argmax_regions": served_argmax, "seed_argmax_regions": seed_argmax,
                "seed_argmax_matches": seed_argmax == served_argmax,
                "max_seed_peak_absolute_error": float(seed_errors.max()),
                "displayed_argmax_region": int(np.argmax(displayed)),
                "seed_argmax_disagreement": len(set(served_argmax)) > 1}


def explain(image512, bundle):
    """Explain one full image using the provisional regional protocol."""
    return RegionalExplainer(bundle)(image512)


class ServedExplainer:
    """Use the same P2 V2 provider as the application, including its own lung mask."""

    def __init__(self, bundle_path):
        from p2_cls.api_v2 import classifier_module
        from .gradcam import GradCamExplainer

        self.module = classifier_module(bundle_path).to("cuda" if torch.cuda.is_available() else "cpu").eval()
        if self.module.W.shape != (5, 1, 768) or self.module.tb_index != 1:
            raise ValueError("Expected the five-seed V2 classifier with TB output 1")
        self.cam = GradCamExplainer(self.module)
        self.spec = self.cam.spec
        self.bundle_path = bundle_path

    def __call__(self, image512):
        return self.cam(image512, FULL_CROP)

    @torch.no_grad()
    def score_parity(self, image512):
        from p2_cls import api_v2, pipeline_v2

        bundle = api_v2.load(self.bundle_path)
        masked, _ = pipeline_v2.lungs_only(image512, bundle)
        features = pipeline_v2.regional_features(masked, bundle)
        served, displayed, peaks = pipeline_v2.head(features, bundle)
        reference = np.stack([features @ w[0] + b[0] for w, b in zip(bundle["W"], bundle["b"])])
        x = self.module.preprocess(image512).to(self.cam.device)
        outputs = []
        hook = self.module.backbone.register_forward_hook(
            lambda _, args, output: outputs.append(output.last_hidden_state))
        try:
            score = self.module(x)[0, self.module.tb_index].item()
        finally:
            hook.remove()
        scores = api_v2.regional_scores(outputs[0], self.module.W, self.module.b, self.module.grid)
        actual = scores[0].cpu().numpy()
        if reference.shape != actual.shape or not all(
                np.isfinite(a).all() for a in (reference, actual, served, score, peaks, displayed)):
            raise ValueError("Invalid regional parity outputs")
        wanted, got = reference.argmax(1).tolist(), actual.argmax(1).tolist()
        return {"served_logit": float(served), "target_logit": score, "absolute_error": abs(float(served) - score),
                "served_seed_argmax_regions": wanted, "seed_argmax_regions": got,
                "seed_argmax_matches": wanted == got, "seed_argmax_disagreement": len(set(wanted)) > 1,
                "max_seed_peak_absolute_error": float(np.max(np.abs(actual.max(1) - peaks))),
                "displayed_argmax_region": int(np.argmax(displayed))}


def load_approved(bundle_path: Path, model_id: str, *, decision_path: Path | None = None) -> ServedExplainer:
    """Require a reviewed regional D19 and the exact bundle before sealed inference."""
    from p3_det import decisions

    decision_path = decision_path or decisions.REPO / "decisions/p3_gradcam_config.json"
    problem = decisions.reviewed_lock_problem(decision_path)
    if problem:
        raise PermissionError(problem)
    record = json.loads(decision_path.read_text(encoding="utf-8"))
    value = record["value"]
    if (record.get("decision_id") != "D19" or record.get("guide_ack") is not True
            or (value.get("target"), value.get("input_mode"), value.get("model_id")) != (TARGET, INPUT, model_id)):
        raise PermissionError("Regional Grad-CAM requires reviewed D19 approval for this model, target and input")
    ordered, detail = decisions.verify_order(decision_path)
    if not ordered:
        raise PermissionError(f"Regional D19 history is unresolved: {detail}")
    files = ("bundle.json", "head.npz")
    digests = {name: hashlib.sha256((bundle_path / name).read_bytes()).hexdigest() for name in files}
    if value.get("bundle_sha256") != digests:
        raise PermissionError("Regional bundle checksums differ from the reviewed D19")

    explainer = ServedExplainer(bundle_path)
    if explainer.module.model_id != model_id or explainer.spec.target_layer_name != value.get("target_layer"):
        raise PermissionError("Loaded regional model or target layer differs from the reviewed D19")
    explainer.approval = {"decision_id": "D19", "evidence_git_sha": record["git_sha"], "bundle_sha256": digests,
                          "target": TARGET, "input_mode": INPUT}
    return explainer


def development_randomisation(bundle_path: Path, paths) -> dict:
    """Generate review evidence with the served full-frame mask and classifier."""
    from .sanity import run, sample_images

    if not torch.cuda.is_available():
        raise RuntimeError("Regional randomisation requires CUDA")
    explainer = ServedExplainer(bundle_path)
    result = run(explainer.module, sample_images(paths, full_frame=True))
    for row in result["per_image"]:
        for key, value in row.items():
            if isinstance(value, float) and not np.isfinite(value):
                row[key] = None
    return dict(result, split="development", status="provisional", model_id=explainer.module.model_id,
                target=TARGET, input_mode=INPUT,
                bundle_sha256={name: hashlib.sha256((bundle_path / name).read_bytes()).hexdigest()
                               for name in ("bundle.json", "head.npz")})


def export_development(bundle_path: Path, model_id: str, paths, out_root: Path) -> Path:
    from p3_det.metrics.stats import approved_bootstrap_settings
    from .export_c11 import development_items, export_maps, summarise

    approved_bootstrap_settings()
    explainer = load_approved(bundle_path, model_id)
    items = development_items(paths, full_frame=True)
    if not items:
        raise ValueError("No annotated development cases for regional C11")
    table = export_maps(model_id, lambda image, crop: explainer(image), items, out_root, role="full")
    summary = summarise({model_id: table}, require_approved=True)
    summary["c11_sha256"] = hashlib.sha256(table.read_bytes()).hexdigest()
    summary["approval"] = explainer.approval
    output = table.with_suffix(".summary.json")
    temporary = output.with_suffix(".tmp")
    temporary.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(output)
    return table


def check_head(bundle_path: Path, expected_hashes: dict) -> dict:
    """Compare the reviewed P2 head with P3 on deterministic synthetic patch tokens."""
    from types import SimpleNamespace
    from p2_cls.pipeline_v2 import head, load_bundle_v2

    hashes = {name: hashlib.sha256((bundle_path / name).read_bytes()).hexdigest()
              for name in PARITY_BUNDLE_FILES}
    if hashes != expected_hashes:
        raise ValueError("Bundle files differ from the P2 handoff SHA-256 hashes")
    bundle = load_bundle_v2(bundle_path)
    model = bundle["meta"]["model"]
    if (model["model_id"] != "radino_regional_g12_max_bin" or model["grid"] != 12
            or model["aggregator"] != "max" or model["weight_sha256"] != hashes["head.npz"]):
        raise ValueError("Unexpected regional model or head digest")
    with np.load(bundle_path / "head.npz") as z:
        if z["seeds"].tolist() != model["seeds"] or z["W"].shape != (5, 1, 768):
            raise ValueError("Unexpected head dimensions or seed order")

    class PatchFixture(nn.Module):
        config = SimpleNamespace(image_size=518, patch_size=14)

        def __init__(self):
            super().__init__()
            self.tokens = nn.Parameter(torch.randn(1, 1370, 768, generator=torch.Generator().manual_seed(42)))

        def forward(self, pixel_values):
            return SimpleNamespace(last_hidden_state=self.tokens)

    fixture = PatchFixture()
    adapter = RegionalClassifier(fixture, None, bundle["W"], bundle["b"])
    x = torch.zeros(1)
    # Capture exactly the inputs to the linear head to isolate scoring from feature extraction.
    features = []
    handle = adapter.head.register_forward_pre_hook(lambda _, args: features.append(args[0].detach().numpy()[0]))
    logits = adapter.seed_region_logits(x)
    handle.remove()
    reference, _, seeds = head(features[0], bundle)
    score = adapter(x)
    actual = logits.detach().amax(dim=2).numpy()[0]
    np.testing.assert_allclose(actual, seeds, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(score.item(), reference, rtol=1e-5, atol=1e-5)
    score.backward()
    grad = fixture.tokens.grad
    if grad is None or not torch.isfinite(grad).all() or not grad.count_nonzero():
        raise ValueError("Missing, zero or nonfinite patch gradients")
    return {"check": "synthetic_head_only", "model_id": model["model_id"], "seeds": model["seeds"],
            "max_seed_error": float(np.max(np.abs(actual - seeds))), "score_error": abs(score.item() - reference),
            "finite_nonzero_gradients": True, "bundle_sha256": hashes}


def development_parity(bundle_path: Path, *, paths=None, limit: int | None = None,
                       expected_hashes: dict | None = None) -> dict:
    """Audit the differentiable target on the C01 development split only."""
    from PIL import Image
    from p3_det.data.config import DataPaths
    from p3_det.export_c10 import split_images

    if limit is not None and limit < 1:
        raise ValueError("Development image limit must be positive")
    bundle_hashes = {name: hashlib.sha256((bundle_path / name).read_bytes()).hexdigest()
                     for name in PARITY_BUNDLE_FILES}
    if expected_hashes is not None:
        expected = {name: digest.lower() for name, digest in expected_hashes.items() if isinstance(digest, str)}
        if expected != bundle_hashes or expected.keys() != expected_hashes.keys():
            raise ValueError("Bundle files differ from the P2 handoff SHA-256 hashes")
    paths = paths or DataPaths.default(require_release=True)
    items, skipped = split_images(paths, "development", "tbx11k", None, False)
    if not items:
        raise ValueError("No readable C01 development images")
    explainer = ServedExplainer(bundle_path)
    rows = []
    for image_id, path, _ in items[:limit]:
        with Image.open(path) as image:
            report = explainer.score_parity(np.asarray(image.convert("L"), dtype=np.uint8))
        rows.append({"image_id": image_id, **report})
    return {"split": "development", "model_id": explainer.module.model_id, "status": "provisional",
            "bundle_sha256": bundle_hashes, "bundle_hashes_verified_against_handoff": expected_hashes is not None,
            "release_index_sha256": paths.release.sha256 if paths.release is not None else None,
            "n_images": len(rows), "n_available": len(items), "n_skipped_decode": skipped,
            "n_seed_argmax_mismatches": sum(not row["seed_argmax_matches"] for row in rows),
            "n_seed_disagreement_images": sum(row["seed_argmax_disagreement"] for row in rows),
            "max_seed_peak_absolute_error": max(row["max_seed_peak_absolute_error"] for row in rows),
            "max_absolute_error": max(row["absolute_error"] for row in rows), "images": rows}


def development_vram(bundle_path: Path, paths) -> dict:
    """Measure one warmed-up regional explanation on the development split."""
    from PIL import Image
    from p3_det.export_c10 import split_images
    from .sanity import VRAM_LIMIT_GB

    if not torch.cuda.is_available():
        raise RuntimeError("Regional VRAM measurement requires CUDA")

    items, _ = split_images(paths, "development", "tbx11k", None, False)
    if not items:
        raise ValueError("No readable C01 development images")
    _, path, _ = min(items, key=lambda item: item[0])
    explainer = ServedExplainer(bundle_path)
    device = explainer.cam.device
    if device.type != "cuda" or "4050" not in torch.cuda.get_device_name(device):
        raise ValueError("VRAM measurement requires the five-seed regional classifier on CUDA")
    with Image.open(path) as image:
        frame = np.asarray(image.convert("L"), dtype=np.uint8)
    explainer(frame)
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    explainer(frame)
    torch.cuda.synchronize(device)
    peak = torch.cuda.max_memory_reserved(device) / 1e9
    return {
        "split": "development", "status": "provisional", "n": 1, "warmup": 1,
        "model_id": explainer.module.model_id, "device": torch.cuda.get_device_name(device),
        "torch": str(torch.__version__), "target": TARGET, "input_mode": INPUT,
        "peak_gb": round(peak, 3), "peak_allocated_gb": round(torch.cuda.max_memory_allocated(device) / 1e9, 3),
        "limit_gb": VRAM_LIMIT_GB, "passed": peak <= VRAM_LIMIT_GB,
        "bundle_sha256": {name: hashlib.sha256((bundle_path / name).read_bytes()).hexdigest()
                          for name in ("bundle.json", "head.npz")},
    }


def main(argv=None) -> int:
    from p3_det.data.config import DataPaths

    parser = argparse.ArgumentParser(description="Audit regional Grad-CAM score parity on C01 development images.")
    parser.add_argument("--bundle", required=True, type=Path)
    parser.add_argument("--data-root", type=Path, help="P1 contract root")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--bundle-hashes", type=Path,
                        help="P2 handoff JSON mapping bundle.json, head.npz and fusion.json to SHA-256 hashes")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-head", action="store_true", help="Check head and gradients without C01 images")
    mode.add_argument("--randomisation", action="store_true", help="Run the 20-case D19 development check")
    mode.add_argument("--vram", action="store_true", help="Measure one warmed-up regional Grad-CAM on CUDA")
    mode.add_argument("--export-c11", type=Path, metavar="OUTPUT_ROOT", help="Export with approved regional D19")
    parser.add_argument("--model-id", help="Approved D19 model ID for C11 export")
    args = parser.parse_args(argv)
    if args.check_head:
        if not args.bundle_hashes:
            parser.error("--check-head requires --bundle-hashes")
        hashes = json.loads(args.bundle_hashes.read_text(encoding="utf-8"))
        print(json.dumps(check_head(args.bundle, hashes), indent=2, allow_nan=False))
        return 0
    if args.bundle_hashes and (args.randomisation or args.vram or args.export_c11):
        parser.error("--bundle-hashes applies to score/seed parity")
    paths = DataPaths.default(root=args.data_root, require_release=True)
    if args.export_c11:
        if not args.model_id:
            parser.error("--export-c11 requires --model-id")
        print(export_development(args.bundle, args.model_id, paths, args.export_c11))
        return 0
    if args.vram:
        result = development_vram(args.bundle, paths)
    elif args.randomisation:
        result = development_randomisation(args.bundle, paths)
    else:
        hashes = json.loads(args.bundle_hashes.read_text(encoding="utf-8")) if args.bundle_hashes else None
        if args.bundle_hashes and not isinstance(hashes, dict):
            parser.error("--bundle-hashes must contain a JSON object keyed by bundle file name")
        result = development_parity(args.bundle, paths=paths, limit=args.limit, expected_hashes=hashes)
    print(json.dumps(result, indent=2, allow_nan=False))
    return int((args.vram or args.randomisation) and not result["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
