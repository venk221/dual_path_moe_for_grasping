import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class DynamicStrategy2_MoE(nn.Module):
    """
    The true next step for Strategy 2: Data-dependent granular weights.
    A router network predicts the optimal blend of experts for each image.

    Key Improvements:
    - Dynamic Weights: A "router" CNN generates unique weights for each input sample.
    - Smarter Router: The router looks at the *entire 13-channel input* (RGBD + 9 expert maps)
      to make a more informed decision.
    - Complete Implementation: Includes a fully functional `compute_loss` method ready
      for your training loop.
    - Configurable Loss: Retains the ability to weight loss components.
    """
    def __init__(self, num_experts: int = 3, num_outputs: int = 4, loss_weights: dict = None):
        super().__init__()
        self.num_experts = num_experts
        self.num_outputs = num_outputs

        # Router Network: Predicts weights from the combined 13-channel input.
        self.router = nn.Sequential(
            nn.Conv2d(13, 32, kernel_size=3, stride=2, padding=1), # Takes all 13 channels
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)), # Global average pooling
            nn.Flatten(),
            nn.Linear(64, num_experts * num_outputs) # Output: [B, 12]
        )

        self.bce_loss = nn.BCEWithLogitsLoss()
        self.mse_loss = nn.MSELoss()

        if loss_weights is None:
            self.loss_weights = {'pos': 1.0, 'cos': 1.0, 'sin': 1.0, 'width': 1.0}
        else:
            self.loss_weights = loss_weights

        print(f"[INIT] DynamicStrategy2_MoE initialized with a 13-channel router.")
        print(f"[INIT] Loss weights: {self.loss_weights}")

    def _get_fused_outputs(self, x_combined: torch.Tensor):
        B, _, H, W = x_combined.shape
        weight_logits = self.router(x_combined).view(B, self.num_experts, self.num_outputs)
        weights = F.softmax(weight_logits, dim=1)
        expert_outputs_flat = x_combined[:, :9]
        expert_reshaped = expert_outputs_flat.view(B, self.num_experts, 3, H, W)
        quality_experts = expert_reshaped[:, :, 0]
        angle_experts = expert_reshaped[:, :, 1]
        cos_experts = torch.cos(angle_experts)
        sin_experts = torch.sin(angle_experts)
        width_experts = torch.clamp(F.relu(expert_reshaped[:, :, 2]), min=1e-3, max=50.0)
        all_expert_outputs = torch.stack([quality_experts, cos_experts, sin_experts, width_experts], dim=2)
        weights_broadcastable = weights.unsqueeze(-1).unsqueeze(-1)
        fused_logits = torch.sum(all_expert_outputs * weights_broadcastable, dim=1)
        pos_pred = torch.sigmoid(fused_logits[:, 0:1])
        cos_pred = torch.tanh(fused_logits[:, 1:2])
        sin_pred = torch.tanh(fused_logits[:, 2:3])
        width_pred = torch.clamp(fused_logits[:, 3:4], min=0, max=150.0)

        return fused_logits, {'pos': pos_pred, 'cos': cos_pred, 'sin': sin_pred, 'width': width_pred}

    def forward(self, x_combined: torch.Tensor):
        _, predictions = self._get_fused_outputs(x_combined)
        return predictions['pos'], predictions['cos'], predictions['sin'], predictions['width']

    def compute_loss(self, x_combined: torch.Tensor, yc_list: list):
        fused_logits, predictions = self._get_fused_outputs(x_combined)
        quality_logits = fused_logits[:, 0:1]
        cos_logits = fused_logits[:, 1:2]
        sin_logits = fused_logits[:, 2:3]
        width_logits = fused_logits[:, 3:4]

        gt_pos = yc_list[0].float()
        gt_cos = yc_list[1].float()
        gt_sin = yc_list[2].float()
        gt_width = yc_list[3].float()
        
        # Robustly add channel dimension ONLY if it's missing
        if gt_pos.ndim == 3:
            gt_pos = gt_pos.unsqueeze(1)
        if gt_cos.ndim == 3:
            gt_cos = gt_cos.unsqueeze(1)
        if gt_sin.ndim == 3:
            gt_sin = gt_sin.unsqueeze(1)
        if gt_width.ndim == 3:
            gt_width = gt_width.unsqueeze(1)

        pos_loss = self.bce_loss(quality_logits, gt_pos)
        cos_loss = self.mse_loss(torch.tanh(cos_logits), gt_cos)
        sin_loss = self.mse_loss(torch.tanh(sin_logits), gt_sin)
        width_loss = self.mse_loss(F.relu(width_logits), gt_width)

        total_loss = (pos_loss * self.loss_weights['pos'] +
                      cos_loss * self.loss_weights['cos'] +
                      sin_loss * self.loss_weights['sin'] +
                      width_loss * self.loss_weights['width'])
        
        if torch.isnan(total_loss) or torch.isinf(total_loss):
            print(f"[ERROR] NaN/Inf loss detected! Individual losses: pos={pos_loss}, cos={cos_loss}, sin={sin_loss}, width={width_loss}")
            total_loss = torch.tensor(100.0, device=x_combined.device, requires_grad=True)

        return {
            'loss': total_loss,
            'pos_loss': pos_loss.detach(),
            'cos_loss': cos_loss.detach(),
            'sin_loss': sin_loss.detach(),
            'width_loss': width_loss.detach(),
            'pred': predictions
        }