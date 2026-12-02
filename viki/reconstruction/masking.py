"""Lazy neural segmentation: no torch/model imports in the web/test image."""
from pathlib import Path

import numpy as np


class BackgroundSegmenter:
    """VOC person and bottle masks; temporal depth handles other moving props.

    A pretrained semantic mask is an estimate, not an annotation certificate.
    Exact weights and classes are recorded with each cleaning run.
    """

    def __init__(self, model_dir, threshold):
        try:
            import torch
            from torchvision.models.segmentation import deeplabv3_resnet50, DeepLabV3_ResNet50_Weights
        except ImportError as exc:
            raise RuntimeError("scene-clean needs the scene-gpu image (torch/torchvision)") from exc
        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        weights = DeepLabV3_ResNet50_Weights.COCO_WITH_VOC_LABELS_V1
        self.weights_path = Path(model_dir) / weights.url.rsplit("/", 1)[-1]
        state = torch.hub.load_state_dict_from_url(weights.url, model_dir=str(model_dir),
                                                  map_location="cpu", check_hash=True)
        self.model = deeplabv3_resnet50(weights=None, weights_backbone=None, num_classes=21, aux_loss=True)
        self.model.load_state_dict(state)
        self.model.eval().to(self.device)
        self.threshold = threshold
        self.mean = torch.tensor([.485, .456, .406], device=self.device)[:, None, None]
        self.std = torch.tensor([.229, .224, .225], device=self.device)[:, None, None]
        self.metadata = {"backend": "torchvision.deeplabv3_resnet50", "weights_url": weights.url,
                         "person_class": 15, "object_classes": [5], "device": self.device}

    def __call__(self, rgb):
        torch = self.torch
        with torch.inference_mode():
            image = torch.as_tensor(np.ascontiguousarray(rgb), device=self.device).permute(2,0,1).float()/255.
            # Semantic nets need contextual detail even for small preview inputs.
            h, w = rgb.shape[:2]
            scale = max(1., 520/min(h,w))
            image = torch.nn.functional.interpolate(image[None], size=(round(h*scale), round(w*scale)), mode="bilinear", align_corners=False)
            logits = self.model((image-self.mean)/self.std)["out"]
            logits = torch.nn.functional.interpolate(logits, size=(h,w), mode="bilinear", align_corners=False)
            probability = logits.softmax(dim=1)[0]
            return {"person": (probability[15] >= self.threshold).cpu().numpy(),
                    "objects": (probability[5] >= self.threshold).cpu().numpy()}

    def close(self):
        del self.model
        if self.device == "cuda":
            self.torch.cuda.empty_cache()


class SAMRefinedSegmenter(BackgroundSegmenter):
    """Refine automatic semantic person prompts with pinned SAM 2.1.

    No dataset labels or held-out view are consumed. The semantic mask remains
    included conservatively; SAM supplies body boundaries missed by that mask.
    """
    def __init__(self, model_dir, threshold):
        super().__init__(model_dir, threshold)
        import hashlib
        import urllib.request
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor
        self.sam_weights = Path(model_dir)/'sam2.1_hiera_small.pt'
        expected='6d1aa6f30de5c92224f8172114de081d104bbd23dd9dc5c58996f0cad5dc4d38'
        if not self.sam_weights.exists():
            temporary=self.sam_weights.with_suffix('.download')
            urllib.request.urlretrieve('https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_small.pt',temporary)
            if hashlib.sha256(temporary.read_bytes()).hexdigest()!=expected:
                temporary.unlink(); raise ValueError('SAM2 checkpoint hash mismatch')
            temporary.replace(self.sam_weights)
        if hashlib.sha256(self.sam_weights.read_bytes()).hexdigest()!=expected:
            raise ValueError('SAM2 checkpoint hash mismatch')
        self.predictor=SAM2ImagePredictor(build_sam2('configs/sam2.1/sam2.1_hiera_s.yaml',str(self.sam_weights),device=self.device))
        self.metadata={**self.metadata,'refinement':'sam2.1_hiera_small','sam2_commit':'2b90b9f5ceec907a1c18123530e92e794ad901a4',
                       'checkpoint_sha256':expected,'prompt_policy':'semantic connected-component boxes and interior positives; union with semantic mask'}

    def __call__(self,rgb):
        import cv2
        result=super().__call__(rgb)
        count,labels,stats,_=cv2.connectedComponentsWithStats(result['person'].astype(np.uint8))
        components=[i for i in range(1,count) if stats[i,cv2.CC_STAT_AREA]>=max(64,rgb.shape[0]*rgb.shape[1]*.0005)]
        if not components: return result
        with self.torch.inference_mode(), self.torch.autocast(device_type=self.device,dtype=self.torch.bfloat16,enabled=self.device=='cuda'):
            self.predictor.set_image(rgb)
            for i in components:
                x,y,w,h,_=stats[i]
                component=labels==i
                dist=cv2.distanceTransform(component.astype(np.uint8),cv2.DIST_L2,5)
                py,px=np.unravel_index(dist.argmax(),dist.shape)
                box=np.array([max(0,x-8),max(0,y-8),min(rgb.shape[1]-1,x+w+8),min(rgb.shape[0]-1,y+h+8)])
                masks,scores,_=self.predictor.predict(point_coords=np.array([[px,py]]),point_labels=np.array([1]),box=box,multimask_output=True)
                masks=np.asarray(masks,dtype=bool)
                # Score automatic prompts by coverage and supported SAM confidence.
                coverage=np.array([(m & component).sum()/component.sum() for m in masks])
                selected=int(np.argmax(coverage+scores*.1))
                result['person'] |= masks[selected]
        return result

    def close(self):
        del self.predictor
        super().close()
