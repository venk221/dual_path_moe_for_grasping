import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class MinimalStrategy2_MoE(nn.Module):
    """
    MINIMAL Strategy 2: Just granular weighting, nothing fancy
    
    This addresses your 0% accuracy issue by:
    1. Removing all complex components that can break training
    2. Using ONLY the core Strategy 2 concept
    3. Ensuring proper output format compatibility
    4. Adding debugging to catch issues early
    """
    
    def __init__(self, num_experts: int = 3):
        super().__init__()
        
        self.num_experts = num_experts
        
        # ONLY STRATEGY 2 CORE: Granular weights [experts, outputs]
        # [3 experts, 4 outputs] = [3, 4] learnable parameters
        self.granular_weights = nn.Parameter(
            torch.ones(num_experts, 4) / num_experts  # Start uniform: [0.33, 0.33, 0.33] for each output
        )
        
        # Loss functions
        self.bce_loss = nn.BCEWithLogitsLoss()
        self.mse_loss = nn.MSELoss()
        
        # print(f"[INIT] Minimal Strategy 2 MoE with {num_experts} experts")
        # print(f"[INIT] Granular weights shape: {self.granular_weights.shape}")
    
    def forward(self, x_combined: torch.Tensor):
        """
        MINIMAL forward pass - just weighted averaging
        
        Args:
            x_combined: [B, 13, H, W] - 9 expert outputs + 4 RGBD (we ignore RGBD for now)
        
        Returns:
            pos_output, cos_output, sin_output, width_output
        """
        B, total_channels, H, W = x_combined.shape
        
        # Debug input
        if total_channels != 13:
            print(f"[WARNING] Expected 13 channels, got {total_channels}")
        
        # Extract only expert outputs: [B, 9, H, W]
        expert_outputs = x_combined[:, :9]  # First 9 channels only
        
        # Reshape to [B, 3_experts, 3_outputs, H, W]
        expert_reshaped = expert_outputs.view(B, self.num_experts, 3, H, W)
        
        # Extract individual output types
        quality_experts = expert_reshaped[:, :, 0]  # [B, 3, H, W] - quality from all experts
        angle_experts = expert_reshaped[:, :, 1]    # [B, 3, H, W] - angle from all experts
        width_experts = expert_reshaped[:, :, 2]    # [B, 3, H, W] - width from all experts
        
        # Convert angle to cos/sin with safety
        angle_clamped = torch.clamp(angle_experts, min=-math.pi, max=math.pi)
        cos_experts = torch.cos(angle_clamped)  # [B, 3, H, W]
        sin_experts = torch.sin(angle_clamped)  # [B, 3, H, W]
        
        # Process width with STRICT safety (this was causing IOU explosion!)
        width_processed = torch.clamp(F.relu(width_experts), min=1e-3, max=50.0)  # Much stricter limit
        
        # Get normalized weights: [3, 4]
        weights = F.softmax(self.granular_weights, dim=0)
        
        # Apply granular weighting - reshape weights for broadcasting
        quality_weights = weights[:, 0].view(1, 3, 1, 1)  # [1, 3, 1, 1]
        cos_weights = weights[:, 1].view(1, 3, 1, 1)      # [1, 3, 1, 1]
        sin_weights = weights[:, 2].view(1, 3, 1, 1)      # [1, 3, 1, 1]
        width_weights = weights[:, 3].view(1, 3, 1, 1)    # [1, 3, 1, 1]
        
        # Weighted combination
        quality_fused = torch.sum(quality_experts * quality_weights, dim=1, keepdim=True)  # [B, 1, H, W]
        cos_fused = torch.sum(cos_experts * cos_weights, dim=1, keepdim=True)              # [B, 1, H, W]
        sin_fused = torch.sum(sin_experts * sin_weights, dim=1, keepdim=True)              # [B, 1, H, W]
        width_fused = torch.sum(width_processed * width_weights, dim=1, keepdim=True)      # [B, 1, H, W]
        
        # Apply final activations with STRICT width limits (prevents IOU explosion)
        pos_output = torch.sigmoid(quality_fused)  # [B, 1, H, W] - range [0, 1]
        cos_output = torch.clamp(cos_fused, min=-1.0, max=1.0)  # [B, 1, H, W] - range [-1, 1]
        sin_output = torch.clamp(sin_fused, min=-1.0, max=1.0)  # [B, 1, H, W] - range [-1, 1]
        width_output = torch.clamp(width_fused, min=1e-3, max=50.0)  # STRICT limit to prevent IOU explosion
        
        return pos_output, cos_output, sin_output, width_output
    
    def compute_loss(self, x_combined: torch.Tensor, yc_list: list):
        """
        MINIMAL loss computation with extensive debugging
        """
        # Forward pass
        pos_pred, cos_pred, sin_pred, width_pred = self.forward(x_combined)
        
        # Debug predictions
        # print(f"[DEBUG] Prediction shapes: pos={pos_pred.shape}, cos={cos_pred.shape}, sin={sin_pred.shape}, width={width_pred.shape}")
        # print(f"[DEBUG] Prediction ranges: pos=[{pos_pred.min():.3f}, {pos_pred.max():.3f}], width=[{width_pred.min():.3f}, {width_pred.max():.3f}]")
        
        # Prepare ground truth with shape checking
        gt_pos = yc_list[0].float()
        gt_cos = yc_list[1].float()
        gt_sin = yc_list[2].float()
        gt_width = yc_list[3].float()
        
        # Debug ground truth
        # print(f"[DEBUG] GT shapes before: pos={gt_pos.shape}, cos={gt_cos.shape}, sin={gt_sin.shape}, width={gt_width.shape}")
        
        # Ensure compatible shapes
        if gt_pos.ndim == 3:
            gt_pos = gt_pos.unsqueeze(1)
        if gt_cos.ndim == 3:
            gt_cos = gt_cos.unsqueeze(1)
        if gt_sin.ndim == 3:
            gt_sin = gt_sin.unsqueeze(1)
        if gt_width.ndim == 3:
            gt_width = gt_width.unsqueeze(1)
        
        # print(f"[DEBUG] GT shapes after: pos={gt_pos.shape}, cos={gt_cos.shape}, sin={gt_sin.shape}, width={gt_width.shape}")
        # print(f"[DEBUG] GT ranges: pos=[{gt_pos.min():.3f}, {gt_pos.max():.3f}], width=[{gt_width.min():.3f}, {gt_width.max():.3f}]")
        
        # For BCE loss, we need logits (before sigmoid)
        # Re-compute quality without sigmoid
        B, _, H, W = x_combined.shape
        expert_outputs = x_combined[:, :9].view(B, self.num_experts, 3, H, W)
        quality_experts = expert_outputs[:, :, 0]  # Raw quality (logits)
        
        weights = F.softmax(self.granular_weights, dim=0)
        quality_weights = weights[:, 0].view(1, 3, 1, 1)
        quality_logits = torch.sum(quality_experts * quality_weights, dim=1, keepdim=True)
        
        # Compute losses
        pos_loss = self.bce_loss(quality_logits, gt_pos)
        cos_loss = self.mse_loss(cos_pred, gt_cos)
        sin_loss = self.mse_loss(sin_pred, gt_sin)
        width_loss = self.mse_loss(width_pred, gt_width)
        
        # Debug losses
        # print(f"[DEBUG] Individual losses: pos={pos_loss.item():.4f}, cos={cos_loss.item():.4f}, sin={sin_loss.item():.4f}, width={width_loss.item():.4f}")
        
        total_loss = pos_loss + cos_loss + sin_loss + width_loss
        
        # Stability check
        if torch.isnan(total_loss) or torch.isinf(total_loss):
            print(f"[ERROR] NaN/Inf loss detected! Individual losses: pos={pos_loss}, cos={cos_loss}, sin={sin_loss}, width={width_loss}")
            total_loss = torch.tensor(1.0, device=x_combined.device, requires_grad=True)
        
        # print(f"[DEBUG] Total loss: {total_loss.item():.4f}")
        
        return {
            'loss': total_loss,
            'pos_loss': pos_loss.detach(),
            'cos_loss': cos_loss.detach(),
            'sin_loss': sin_loss.detach(),
            'width_loss': width_loss.detach(),
            'pred': {
                'pos': pos_pred,
                'cos': cos_pred,
                'sin': sin_pred,
                'width': width_pred
            }
        }
    
    def debug_weights(self):
        """Debug current expert weights"""
        weights = F.softmax(self.granular_weights, dim=0).detach().cpu().numpy()
        expert_names = ['GRCNN', 'GGCNN', 'GPNN']
        output_names = ['Quality', 'Cos', 'Sin', 'Width']
        
        print(f"\n🔍 CURRENT EXPERT WEIGHTS:")
        print(f"{'Expert':<8}", end="")
        for output in output_names:
            print(f"{output:>8}", end="")
        print()
        print("-" * 40)
        
        for i, expert in enumerate(expert_names):
            print(f"{expert:<8}", end="")
            for j in range(4):
                print(f"{weights[i, j]:>8.3f}", end="")
            print()
        
        # Check if weights are changing
        weight_variance = weights.var()
        print(f"\nWeight variance: {weight_variance:.6f}")
        if weight_variance < 1e-6:
            print("⚠️ WARNING: Weights are not changing - check gradients!")
        else:
            print("✅ Weights are updating normally")
        
        return weights
    
    def sanity_check(self, x_combined: torch.Tensor):
        """Comprehensive sanity check"""
        print(f"\n🔍 SANITY CHECK:")
        print(f"Input shape: {x_combined.shape}")
        print(f"Input range: [{x_combined.min():.3f}, {x_combined.max():.3f}]")
        
        # Check expert outputs
        expert_outputs = x_combined[:, :9].view(-1, 3, 3, x_combined.shape[2], x_combined.shape[3])
        print(f"Expert outputs shape: {expert_outputs.shape}")
        
        for i in range(3):
            for j, name in enumerate(['quality', 'angle', 'width']):
                vals = expert_outputs[:, i, j]
                print(f"Expert {i} {name}: [{vals.min():.3f}, {vals.max():.3f}]")
        
        # Test forward pass
        with torch.no_grad():
            pos, cos, sin, width = self.forward(x_combined)
            print(f"\nOutput shapes: pos={pos.shape}, cos={cos.shape}, sin={sin.shape}, width={width.shape}")
            print(f"Output ranges: pos=[{pos.min():.3f}, {pos.max():.3f}], width=[{width.min():.3f}, {width.max():.3f}]")
        
        print("✅ Sanity check complete")