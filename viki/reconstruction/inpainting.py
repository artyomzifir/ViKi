"""Local neural restoration adapters with protected observed RGB."""
from pathlib import Path
from urllib.request import urlopen
import os

import numpy as np

MODEL_URL = "https://github.com/enesmsahin/simple-lama-inpainting/releases/download/v0.1.0/big-lama.pt"


def create_restorer(backend, model_dir, *, report=None):
    if backend == "lama":
        return LamaRestorer(model_dir, report=report)
    if backend == "migan":
        return MiganRestorer(model_dir, report=report)
    if backend == "flux_klein":
        return FluxKleinRestorer(model_dir, report=report)
    raise ValueError(f"unknown neural restoration backend: {backend}")


class MiganRestorer:
    """Official author-provided ONNX pipeline with protected observed pixels."""

    def __init__(self, model_dir, *, report=None):
        import hashlib
        import onnxruntime as ort
        self.weights_path = Path(model_dir) / "removal/migan/migan_pipeline_v2.onnx"
        expected = "6f1f3530a1a2324b19752018ce756088b07973cda8d7d890034ace5c8a48c40b"
        if not self.weights_path.is_file():
            from huggingface_hub import hf_hub_download
            path = hf_hub_download("andraniksargsyan/migan", "migan_pipeline_v2.onnx",
                revision="406830d0fa60666da0071c342ad2fbc8f30c5c64",
                local_dir=self.weights_path.parent)
            self.weights_path = Path(path)
        if hashlib.sha256(self.weights_path.read_bytes()).hexdigest() != expected:
            raise ValueError("MI-GAN weights checksum mismatch")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(self.weights_path), options, providers=["CPUExecutionProvider"])
        self.metadata = {"backend": "migan_512_places2_onnx", "weights_sha256": expected,
                         "revision": "406830d0fa60666da0071c342ad2fbc8f30c5c64", "device": "cpu"}

    def __call__(self, rgb, holes):
        if not holes.any():
            return rgb.copy()
        image = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None])
        known = np.ascontiguousarray((~holes)[None, None].astype(np.uint8) * 255)
        result = self.session.run(None, {"image": image, "mask": known})[0]
        generated = result[0].transpose(1, 2, 0).astype(np.uint8)
        return np.where(holes[..., None], generated, rgb)

    def close(self):
        del self.session


class FluxKleinRestorer:
    """Local FLUX.2 Klein Base 4B + object-removal LoRA, deterministic plate edit."""

    def __init__(self, model_dir, *, report=None):
        import torch
        from diffusers import Flux2KleinPipeline
        self.torch = torch
        root = Path(model_dir) / "removal"
        model = root / "flux"
        lora = root / "lora"
        if not (root / "downloads.json").is_file():
            from huggingface_hub import snapshot_download, hf_hub_download
            snapshot_download("black-forest-labs/FLUX.2-klein-base-4B",
                revision="a3b4f4849157f664bdbc776fd7453c2783562f4d", local_dir=model,
                allow_patterns=["model_index.json", "LICENSE.md", "README.md", "text_encoder/*",
                                "transformer/*", "vae/*", "scheduler/*", "tokenizer/*"])
            hf_hub_download("fal/flux-2-klein-4B-object-remove-lora", 'kDEkt5q7tDLKOpQJIVMPx_pytorch_lora_weights_comfy_converted.safetensors',
                revision="0e3f58790356bf1319b263fc56b333c294b42ff7", local_dir=lora)
        self.weights_path = model / "transformer/diffusion_pytorch_model.safetensors"
        self.weights_paths = [p for p in model.rglob("*") if p.is_file() and ".cache" not in p.parts and not p.name.endswith(".download")]
        self.weights_paths += [lora / 'kDEkt5q7tDLKOpQJIVMPx_pytorch_lora_weights_comfy_converted.safetensors']
        import hashlib
        lora_sha = hashlib.sha256((lora / 'kDEkt5q7tDLKOpQJIVMPx_pytorch_lora_weights_comfy_converted.safetensors').read_bytes()).hexdigest()
        if lora_sha != "dc197de62e174863f83fc4052465603f4389de7c3a78e17f3d41a1f6f11488ec":
            raise ValueError("Removal LoRA checksum mismatch")
        self.pipeline = Flux2KleinPipeline.from_pretrained(str(model), torch_dtype=torch.bfloat16,
                                                         local_files_only=True)
        self.pipeline.load_lora_weights(str(lora), weight_name='kDEkt5q7tDLKOpQJIVMPx_pytorch_lora_weights_comfy_converted.safetensors')
        self.pipeline.enable_model_cpu_offload()
        self.pipeline.vae.enable_tiling()
        self.metadata = {"backend": "flux2_klein_base_4b_removal_lora",
            "base_revision": "a3b4f4849157f664bdbc776fd7453c2783562f4d",
            "lora_revision": "0e3f58790356bf1319b263fc56b333c294b42ff7",
            "lora_weights_sha256": lora_sha,
            "seed": 17, "steps": 50, "guidance_scale": 4., "device": "cuda_model_cpu_offload",
            "composition": "replace masked pixels only",
            "prompt": "Remove the highlighted object from the scene. Remove every bottle, jar, red or pink packet, package, and person inside the red outlines, including their shadows. Leave an empty tabletop, floor and wall behind them. Preserve the camera view and existing lighting."}

    def __call__(self, rgb, holes):
        from PIL import Image
        import cv2
        if not holes.any():
            return rgb.copy()
        highlighted = rgb.copy()
        contours, _ = cv2.findContours(holes.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(highlighted, contours, -1, (255, 0, 0), 3)
        height, width = rgb.shape[:2]
        with self.torch.inference_mode():
            output = self.pipeline(image=Image.fromarray(highlighted),
                prompt=self.metadata['prompt'],
                width=width - width % 16, height=height - height % 16,
                num_inference_steps=50, guidance_scale=4.,
                generator=self.torch.Generator(device="cuda").manual_seed(17)).images[0]
        generated = np.asarray(output.convert("RGB"))
        if generated.shape != rgb.shape:
            generated = cv2.resize(generated, (width, height), interpolation=cv2.INTER_CUBIC)
        return np.where(holes[..., None], generated, rgb)

    def close(self):
        del self.pipeline
        self.torch.cuda.empty_cache()


class LamaRestorer:
    def __init__(self, model_dir, *, report=None):
        import torch
        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.weights_path = Path(model_dir)/"big-lama-v0.1.0.pt"
        self.weights_path.parent.mkdir(parents=True,exist_ok=True)
        if not self.weights_path.is_file():
            temp = self.weights_path.with_suffix(".download")
            try:
                with urlopen(MODEL_URL,timeout=60) as response, temp.open("wb") as output:
                    count=0
                    expected=int(response.headers.get("Content-Length",0))
                    for block in iter(lambda:response.read(1024*1024),b""):
                        output.write(block); count+=len(block)
                        if report:
                            report(stage="download_restoration_model",download_bytes=count,download_total_bytes=expected)
                if expected and count != expected:
                    raise OSError(f"incomplete restoration weights: {count}/{expected} bytes")
                os.replace(temp,self.weights_path)
            finally:
                temp.unlink(missing_ok=True)
        self.model = torch.jit.load(str(self.weights_path),map_location=self.device).eval()
        self.metadata = {"backend":"big_lama_torchscript","weights_url":MODEL_URL,"device":self.device}

    def __call__(self,rgb,holes):
        if not holes.any():
            return rgb.copy()
        torch=self.torch
        h,w=rgb.shape[:2]
        padding=((0,(-h)%8),(0,(-w)%8))
        image=np.pad(rgb,(*padding,(0,0)),mode="symmetric")
        mask=np.pad(holes,padding,mode="symmetric")
        with torch.inference_mode():
            x=torch.tensor(image,device=self.device).permute(2,0,1)[None].float()/255.
            m=torch.tensor(mask,device=self.device)[None,None].float()
            generated=self.model(x,m)[0].permute(1,2,0)[:h,:w].clamp(0,1).cpu().numpy()
        return np.where(holes[...,None],(generated*255).round().astype(np.uint8),rgb)

    def close(self):
        del self.model
