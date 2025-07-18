import torch
import torch.nn as nn
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class SimpleSoftMoE4(nn.Module):
    def __init__(self, num_experts=3, in_channels=4, hidden_channels=16):
        super(SimpleSoftMoE4, self).__init__()
        self.num_experts = num_experts
        self.in_channels = in_channels
        
        # Learnable expert weights (logits)
        self.logits = nn.Parameter(torch.randn(1, num_experts, 1, 1))
        
        # Simple refinement layer
        self.conv_refine = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(hidden_channels, in_channels, kernel_size=1)
        )
        
        # Loss functions
        self.bce_loss = nn.BCEWithLogitsLoss()
        self.mse_loss = nn.MSELoss()
        
    def forward(self, expert_stack: torch.Tensor):
        # Validate input shape
        if expert_stack.dim() != 5:
            logger.error(f"Expected 5D input tensor, got {expert_stack.dim()}D with shape {expert_stack.shape}")
            raise ValueError(f"Input must be 5D (B, E, C, H, W), got shape {expert_stack.shape}")
        
        B, E, C, H, W = expert_stack.shape
        if E != self.num_experts:
            logger.error(f"Expected {self.num_experts} experts, got {E}")
            raise ValueError(f"Expected {self.num_experts} experts, got {E}")
        if C != self.in_channels:
            logger.error(f"Expected {self.in_channels} channels per expert, got {C}")
            raise ValueError(f"Expected {self.in_channels} channels per expert, got {C}")
        
        logger.debug(f"Input shape: {expert_stack.shape}")
        
        # Compute softmax weights for each expert
        weights = torch.softmax(self.logits, dim=1)  # (1, num_experts, 1, 1)
        weights = weights.expand(B, E, 1, 1)  # (B, num_experts, 1, 1)
        
        # Weighted combination of expert outputs
        weighted = expert_stack * weights.unsqueeze(2)  # (B, E, 4, H, W)
        fused = weighted.sum(dim=1)  # (B, 4, H, W)
        
        # Apply refinement
        fused = self.conv_refine(fused)  # (B, 4, H, W)
        
        # Split into separate tensors with clamping for stability
        pos = torch.sigmoid(fused[:, 0:1, :, :])  # (B, 1, H, W)
        cos = torch.clamp(fused[:, 1:2, :, :], -1.0, 1.0)  # (B, 1, H, W)
        sin = torch.clamp(fused[:, 2:3, :, :], -1.0, 1.0)  # (B, 1, H, W)
        width = torch.clamp(fused[:, 3:4, :, :], 0.0, 150.0)  # (B, 1, H, W)
        
        return pos, cos, sin, width
    
    def compute_loss(self, expert_stack: torch.Tensor, y_true: torch.Tensor):
        """
        Compute the loss for training.

        Args:
            expert_stack (torch.Tensor): Input tensor of expert outputs, shape (B, num_experts, 4, H, W).
            y_true (torch.Tensor): Ground truth tensor, shape (B, 4, H, W), where channels are [pos, cos, sin, width].

        Returns:
            torch.Tensor: Total loss for the batch.
        """
        pos_pred, cos_pred, sin_pred, width_pred = self.forward(expert_stack)
        
        # Ground truth
        gt_pos = y_true[:, 0:1, :, :]  # (B, 1, H, W)
        gt_cos = y_true[:, 1:2, :, :]
        gt_sin = y_true[:, 2:3, :, :]
        gt_width = y_true[:, 3:4, :, :]
        
        # Compute losses
        pos_loss = self.bce_loss(pos_pred, gt_pos)
        cos_loss = self.mse_loss(cos_pred, gt_cos)
        sin_loss = self.mse_loss(sin_pred, gt_sin)
        width_loss = self.mse_loss(width_pred, gt_width)
        
        # Total loss
        total_loss = pos_loss + cos_loss + sin_loss + width_loss
        logger.debug(f"Loss components: pos={pos_loss.item():.4f}, cos={cos_loss.item():.4f}, sin={sin_loss.item():.4f}, width={width_loss.item():.4f}, total={total_loss.item():.4f}")
        
        return total_loss