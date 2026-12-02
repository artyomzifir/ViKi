"""LaMa TorchScript adapter. Observed RGB is always preserved outside holes."""
from pathlib import Path
from urllib.request import urlopen
import os

import numpy as np

MODEL_URL = "https://github.com/enesmsahin/simple-lama-inpainting/releases/download/v0.1.0/big-lama.pt"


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
