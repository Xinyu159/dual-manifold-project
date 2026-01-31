# models/backbone/clip_wrapper.py
import torch
import torch.nn as nn
from transformers import CLIPVisionModel
from torchvision import transforms
try:
    from torchvision.transforms import InterpolationMode
    BICUBIC = InterpolationMode.BICUBIC
except ImportError:
    from PIL import Image
    BICUBIC = Image.BICUBIC


class OpenClipWrapper(nn.Module):
    def __init__(self, model_name='ViT-L-14-336', target_size=336, device='cuda'):
        super().__init__()
        self.device = device

        # 1. 加载模型
        if "/" not in model_name:
            model_path = "/home/ug_mxy/oms-ad-framework/models/backbone/clip-vit-large-patch14-336"
        else:
            model_path = model_name

        print(f"🚀 Loading CLIP (Dual-Stream) from: {model_path}")
        self.model = CLIPVisionModel.from_pretrained(
            model_path, local_files_only=True)
        self.model.eval()
        self.model.to(device)

        # 2. 预处理
        self.preprocess = transforms.Compose([
            transforms.Resize((target_size, target_size),
                              interpolation=BICUBIC),
            transforms.CenterCrop(target_size),
            transforms.ToTensor(),
            transforms.Normalize((0.48145466, 0.4578275, 0.40821073),
                                 (0.26862954, 0.26130258, 0.27577711))
        ])

        # 3. 注册 Hook (提取多层特征)
        self.layers_to_extract = [5, 11, 17, 23]
        self.features = {}
        self.hook_handles = []
        self._register_hooks()

        print(
            f"✅ Multi-Layer CLIP Ready! Layers: {self.layers_to_extract}")

    def _register_hooks(self):
        def get_activation(name):
            def hook(model, input, output):
                if isinstance(output, tuple):
                    feat = output[0]
                else:
                    feat = output
                self.features[name] = feat
            return hook

        for i in self.layers_to_extract:
            layer = self.model.vision_model.encoder.layers[i]
            handle = layer.register_forward_hook(get_activation(f'layer_{i}'))
            self.hook_handles.append(handle)

    def forward(self, x):
        self.features = {}  # 清空缓存
        with torch.no_grad():
            self.model.vision_model(
                pixel_values=x, interpolate_pos_encoding=True)

        # 收集多层特征
        patch_layers = []
        cls_layers = []

        for i in self.layers_to_extract:
            feat = self.features[f'layer_{i}']

            # 分离 CLS [B, 1, C] 和 Patch [B, N, C]
            cls_token = feat[:, 0, :]
            patch_tokens = feat[:, 1:, :]

            # ✅ 独立归一化 (关键!)
            cls_token = torch.nn.functional.normalize(cls_token, dim=-1)
            patch_tokens = torch.nn.functional.normalize(patch_tokens, dim=-1)

            cls_layers.append(cls_token)
            patch_layers.append(patch_tokens)

        # --- 1. Patch Stream ---
        # [B, N, 4096]
        combined_patch = torch.cat(patch_layers, dim=-1)

        # Reshape [B, N, C] -> [B, C, H, W]
        B, N, C_total = combined_patch.shape
        H = W = int(N ** 0.5)
        combined_patch = combined_patch.transpose(
            1, 2).reshape(B, C_total, H, W)

        # --- 2. Global Stream ---
        # [B, 4096]
        combined_cls = torch.cat(cls_layers, dim=-1)

        return combined_patch, combined_cls

    def get_transform(self):
        return self.preprocess
