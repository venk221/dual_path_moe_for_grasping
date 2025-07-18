import torch
import torch.nn as nn
import torch.nn.functional as F

class SimpleSoftMoE3(nn.Module):
    """
    A fast, lightweight, and interpretable Mixture-of-Experts (MoE) baseline for 2D grasp detection.

    ✅ Fast IOU (outputs: pos, cos, sin, width as separate maps)
    ✅ True MoE: Explicit, learnable expert weights
    ✅ Lightweight CNN for spatial learning (from Friend 2)
    ✅ Simple 1x1 refinement for performance boost (from Friend 4)
    ✅ Clamping to ensure numerical stability for IOU
    """
    def __init__(self, num_experts=3, in_channels_per_expert=4, max_width=150.0):
        super().__init__()
        self.num_experts = num_experts
        self.in_channels = in_channels_per_expert
        self.max_width = max_width

        # CNN processing per expert (Friend 2)
        self.expert_processors = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(in_channels_per_expert, 16, kernel_size=3, padding=1),
                nn.BatchNorm2d(16),
                nn.ReLU(inplace=True)
            ) for _ in range(num_experts)
        ])

        # MoE weights (Friend 4)
        self.expert_logits = nn.Parameter(torch.randn(num_experts) * 0.05)

        # 1x1 refinement (Friend 4)
        self.conv_refine = nn.Sequential(
            nn.Conv2d(16, 16, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 4, kernel_size=1)
        )

    def forward(self, expert_inputs):
        """
        expert_inputs: (B, C * num_experts, H, W)
        Where C = 4 (pos, cos, sin, width)
        """
        B, C_all, H, W = expert_inputs.shape
        C = self.in_channels
        assert C_all == self.num_experts * C, "Input channel mismatch"

        x = expert_inputs.view(B, self.num_experts, C, H, W)

        # Process each expert separately
        expert_feats = [self.expert_processors[i](x[:, i]) for i in range(self.num_experts)]
        expert_feats = torch.stack(expert_feats, dim=1)  # Shape: (B, E, 16, H, W)

        # Apply softmax routing
        weights = F.softmax(self.expert_logits, dim=0)  # (E,)
        weights = weights.view(1, self.num_experts, 1, 1, 1)

        fused = torch.sum(expert_feats * weights, dim=1)  # Shape: (B, 16, H, W)

        # Optional refinement
        refined = self.conv_refine(fused)  # Shape: (B, 4, H, W)

        # Split into individual maps
        pos = torch.sigmoid(refined[:, 0:1])  # Position: [0, 1]
        cos = torch.clamp(refined[:, 1:2], -1.0, 1.0)
        sin = torch.clamp(refined[:, 2:3], -1.0, 1.0)
        width = torch.clamp(F.relu(refined[:, 3:4]), min=0.0, max=self.max_width)

        return pos, cos, sin, width

    def get_expert_weights(self):
        """ Return softmax-normalized expert weights for analysis. """
        return F.softmax(self.expert_logits, dim=0).detach().cpu()

    def compute_loss(self, xc: torch.Tensor, yc_list: list):
        """
        Compute loss using standard Jacquard grasp supervision.

        Args:
            xc: Tensor of shape (B, E*C, H, W) - stacked expert outputs
            yc_list: List of 4 tensors - [pos_gt, cos_gt, sin_gt, width_gt], each (B, 1, H, W)
        Returns:
            loss_dict: dict with total loss and component-wise breakdown
        """
        pos_pred, cos_pred, sin_pred, width_pred = self.forward(xc)
        pos_gt, cos_gt, sin_gt, width_gt = [y.float() for y in yc_list]

        bce_loss = nn.BCELoss()(pos_pred, pos_gt)
        cos_loss = F.mse_loss(cos_pred, cos_gt)
        sin_loss = F.mse_loss(sin_pred, sin_gt)
        width_loss = F.mse_loss(width_pred, width_gt)

        total = bce_loss + cos_loss + sin_loss + width_loss
        return {
            'loss': total,
            'pos_loss': bce_loss,
            'cos_loss': cos_loss,
            'sin_loss': sin_loss,
            'width_loss': width_loss
        }

