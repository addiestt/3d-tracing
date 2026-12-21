"""Relative-depth inference using the official Depth Anything V2 Small HF checkpoint."""
import cv2
import numpy as np

MODEL_ID = 'depth-anything/Depth-Anything-V2-Small-hf'


class DepthEstimator:
    def __init__(self):
        # Heavy imports are intentionally deferred until scanning starts.
        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        self.torch = torch
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.processor = AutoImageProcessor.from_pretrained(MODEL_ID)
        self.model = AutoModelForDepthEstimation.from_pretrained(MODEL_ID).to(self.device).eval()

    def predict(self, rgb: np.ndarray) -> np.ndarray:
        import torch.nn.functional as F
        from PIL import Image
        h,w = rgb.shape[:2]
        # Smaller transformer input, suitable for a 6GB RTX 3050.
        batch = self.processor(images=Image.fromarray(rgb), return_tensors='pt',
                               size={'height': 294, 'width': 392})
        batch = {k:v.to(self.device) for k,v in batch.items()}
        with self.torch.inference_mode():
            prediction = self.model(**batch).predicted_depth
            up = F.interpolate(prediction.unsqueeze(1), size=(h,w),mode='bicubic',align_corners=False)
        return up.squeeze().detach().float().cpu().numpy().astype(np.float32)
