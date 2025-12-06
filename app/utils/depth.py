
import torch
import numpy as np
import torch.nn.functional as F
from typing import Optional
import os

try:
    # Prefer huggingface transformers depth-estimation interface
    from transformers import (
        AutoImageProcessor,
        AutoModelForDepthEstimation,
    )
    _HAS_HF = True
except Exception:
    _HAS_HF = False
    AutoImageProcessor = None
    AutoModelForDepthEstimation = None
class DepthEstimation:
    '''
    Wrapper for Depth Anything v2. Supports a metric checkpoint.
    Set cfg.depth_anything.metric=true and provide appropriate model_id.
    '''
    def __init__(self, model_id: str, device='cuda', metric=False, meters_per_unit=1.0,
                 offline: bool = False, cache_dir: Optional[str] = None):
        self.device = device
        self.model_id = model_id
        self.metric = metric
        self.meters_per_unit = meters_per_unit
        self.offline = offline or (os.environ.get('HF_HUB_OFFLINE', '0') in ['1', 'true', 'True'])
        self.cache_dir = cache_dir
        self.model: Optional[torch.nn.Module] = None
        self.processor = None

        if not _HAS_HF:
            raise ImportError(
                "transformers is required for DepthAnythingV2. Please `pip install transformers>=4.38.0 pillow`"
            )

        # Fallback to CPU if CUDA requested but unavailable
        if isinstance(self.device, str) and self.device.startswith('cuda') and not torch.cuda.is_available():
            print('[DepthAnythingV2] CUDA not available, falling back to CPU')
            self.device = 'cpu'

        # Load HF model and processor
        self.processor = AutoImageProcessor.from_pretrained(
            self.model_id,
            local_files_only=self.offline,
            cache_dir=self.cache_dir,
        )
        # Keep fp32 by default for numerical stability; autocast in predict for CUDA
        self.model = AutoModelForDepthEstimation.from_pretrained(
            self.model_id,
            local_files_only=self.offline,
            cache_dir=self.cache_dir,
        )
        self.model.eval().to(self.device)

    @torch.no_grad()
    def predict(self, image_rgb: np.ndarray) -> np.ndarray:
        """Run forward pass and return depth map as float32 (H, W).

        Args:
            image_rgb: numpy array HxWx3 uint8 or float in RGB order.
        Returns:
            depth_m_or_rel: float32 numpy array. If self.metric is True and the
                checkpoint is metric, values are meters (optionally scaled by meters_per_unit).
                Otherwise, relative depth.
        """
        assert image_rgb.ndim == 3 and image_rgb.shape[2] == 3, "image must be HxWx3 RGB"
        H, W = image_rgb.shape[:2]

        # HF processors take PIL or numpy; pass numpy with RGB order
        inputs = self.processor(images=image_rgb, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        # Mixed precision on CUDA for speed
        use_amp = isinstance(self.device, str) and self.device.startswith("cuda")
        ctx = torch.autocast(device_type="cuda", dtype=torch.float16) if use_amp else torch.autocast(device_type="cpu", enabled=False)
        with ctx:
            outputs = self.model(**inputs)

        # Prefer processor's post_process_depth if available to match original size
        depth_tensor: Optional[torch.Tensor] = None
        if hasattr(self.processor, "post_process_depth"):
            try:
                processed = self.processor.post_process_depth(outputs, target_sizes=[(H, W)])
                # processor returns list of dicts with 'predicted_depth'
                depth_tensor = processed[0]["predicted_depth"]  # (H, W) or (1, H, W)
            except Exception:
                depth_tensor = None

        if depth_tensor is None:
            # Fallback: resize raw prediction
            pred = outputs.predicted_depth  # could be [B, h, w] or [B, 1, h, w]
            if pred.dim() == 2:  # [h, w]
                pred = pred.unsqueeze(0).unsqueeze(0)
            elif pred.dim() == 3:  # [B, h, w]
                pred = pred.unsqueeze(1)
            # Now pred is [B, 1, h, w]
            pred_resized = F.interpolate(pred, size=(H, W), mode="bilinear", align_corners=False)
            depth_tensor = pred_resized[0, 0]
        else:
            # depth_tensor may come as (1, H, W) or (H, W)
            if depth_tensor.dim() == 3 and depth_tensor.shape[0] == 1:
                depth_tensor = depth_tensor[0]

        # Ensure float32 on CPU
        depth = depth_tensor.float().cpu()

        # Apply metric scaling if requested
        if self.metric:
            depth = depth * float(self.meters_per_unit)

        return depth.numpy().astype("float32")
