import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class EnhancedStrategy2_MoE(nn.Module):
    """
    Your proven 45% baseline + intelligent loss weighting (FIXED VERSION)
    
    Changes from your working MinimalStrategy2_MoE:
    1. Added configurable loss weights 
    2. FIXED width limit to 50.0 (not 150.0)
    3. Complete implementation
    
    Expected: 45% → 47-50% with better learning priorities
    """
    
    def __init__(self, num_experts: int = 3, loss_weights: dict = None):
        super().__init__()
        
        self.num_experts = num_experts
        
        # CORE: Your working granular weights (identical)
        self.granular_weights = nn.Parameter(
            torch.ones(num_experts, 4) / num_experts
        )
        
        # Loss functions (identical)
        self.bce_loss = nn.BCEWithLogitsLoss()
        self.mse_loss = nn.MSELoss()
        
        # NEW: Configurable loss weights
        if loss_weights is None:
            # Default: same as your current model
            self.loss_weights = {'pos': 1.0, 'cos': 1.0, 'sin': 1.0, 'width': 1.0}
        else:
            self.loss_weights = loss_weights
            
        print(f"[INIT] MinimalStrategy2_WeightedLoss | Loss weights: {self.loss_weights}")

    def forward(self, x_combined: torch.Tensor):
        """
        IDENTICAL to your working MinimalStrategy2_MoE forward pass
        """
        B, total_channels, H, W = x_combined.shape
        
        # Debug input (optional, like your model)
        if total_channels != 13:
            print(f"[WARNING] Expected 13 channels, got {total_channels}")
        
        # Extract expert outputs (identical)
        expert_outputs = x_combined[:, :9]
        expert_reshaped = expert_outputs.view(B, self.num_experts, 3, H, W)
        
        # Extract individual output types (identical)
        quality_experts = expert_reshaped[:, :, 0]
        angle_experts = expert_reshaped[:, :, 1]
        width_experts = expert_reshaped[:, :, 2]
        
        # Convert angle to cos/sin (identical)
        angle_clamped = torch.clamp(angle_experts, min=-math.pi, max=math.pi)
        cos_experts = torch.cos(angle_clamped)
        sin_experts = torch.sin(angle_clamped)
        
        # FIXED: Use 50.0 limit like your working model (not 150.0!)
        width_processed = torch.clamp(F.relu(width_experts), min=1e-3, max=50.0)
        
        # Granular weighting (identical)
        weights = F.softmax(self.granular_weights, dim=0)
        
        quality_weights = weights[:, 0].view(1, 3, 1, 1)
        cos_weights = weights[:, 1].view(1, 3, 1, 1)
        sin_weights = weights[:, 2].view(1, 3, 1, 1)
        width_weights = weights[:, 3].view(1, 3, 1, 1)
        
        # Weighted fusion (identical)
        quality_fused = torch.sum(quality_experts * quality_weights, dim=1, keepdim=True)
        cos_fused = torch.sum(cos_experts * cos_weights, dim=1, keepdim=True)
        sin_fused = torch.sum(sin_experts * sin_weights, dim=1, keepdim=True)
        width_fused = torch.sum(width_processed * width_weights, dim=1, keepdim=True)
        
        # Final activations (identical, with FIXED width limit)
        pos_output = torch.sigmoid(quality_fused)
        cos_output = torch.clamp(cos_fused, min=-1.0, max=1.0)
        sin_output = torch.clamp(sin_fused, min=-1.0, max=1.0)
        width_output = torch.clamp(width_fused, min=1e-3, max=50.0)  # FIXED: 50.0 not 150.0
        
        return pos_output, cos_output, sin_output, width_output

    def compute_loss(self, x_combined: torch.Tensor, yc_list: list):
        """
        Your loss computation + weighted loss components
        """
        # Forward pass (identical)
        pos_pred, cos_pred, sin_pred, width_pred = self.forward(x_combined)
        
        # Ground truth preparation (identical)
        gt_pos = yc_list[0].float()
        gt_cos = yc_list[1].float()
        gt_sin = yc_list[2].float()
        gt_width = yc_list[3].float()
        
        # Shape compatibility (identical)
        if gt_pos.ndim == 3:
            gt_pos = gt_pos.unsqueeze(1)
        if gt_cos.ndim == 3:
            gt_cos = gt_cos.unsqueeze(1)
        if gt_sin.ndim == 3:
            gt_sin = gt_sin.unsqueeze(1)
        if gt_width.ndim == 3:
            gt_width = gt_width.unsqueeze(1)
        
        # BCE logits computation (identical)
        B, _, H, W = x_combined.shape
        expert_outputs = x_combined[:, :9].view(B, self.num_experts, 3, H, W)
        quality_experts = expert_outputs[:, :, 0]
        
        weights = F.softmax(self.granular_weights, dim=0)
        quality_weights = weights[:, 0].view(1, 3, 1, 1)
        quality_logits = torch.sum(quality_experts * quality_weights, dim=1, keepdim=True)
        
        # MODIFICATION: Apply loss weights
        pos_loss = self.bce_loss(quality_logits, gt_pos) * self.loss_weights['pos']
        cos_loss = self.mse_loss(cos_pred, gt_cos) * self.loss_weights['cos']
        sin_loss = self.mse_loss(sin_pred, gt_sin) * self.loss_weights['sin']
        width_loss = self.mse_loss(width_pred, gt_width) * self.loss_weights['width']
        
        total_loss = pos_loss + cos_loss + sin_loss + width_loss
        
        # Stability check (identical)
        if torch.isnan(total_loss) or torch.isinf(total_loss):
            print(f"[ERROR] NaN/Inf loss detected! Individual losses: pos={pos_loss}, cos={cos_loss}, sin={sin_loss}, width={width_loss}")
            total_loss = torch.tensor(1.0, device=x_combined.device, requires_grad=True)
        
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
        """Debug current expert weights (identical to your model)"""
        weights = F.softmax(self.granular_weights, dim=0).detach().cpu().numpy()
        expert_names = ['GRCNN', 'GGCNN', 'GPNN']
        output_names = ['Quality', 'Cos', 'Sin', 'Width']
        
        print(f"\n🔍 WEIGHTED LOSS MODEL - EXPERT WEIGHTS:")
        print(f"Loss weights: {self.loss_weights}")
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
        
        return weights

# Factory functions for different loss weighting strategies
def create_quality_focused():
    """Emphasize quality (most important for IoU)"""
    return EnhancedStrategy2_MoE(
        loss_weights={'pos': 2.0, 'cos': 1.0, 'sin': 1.0, 'width': 1.0}
    )

def create_width_focused():
    """Emphasize width (critical for grasp success)"""
    return EnhancedStrategy2_MoE(
        loss_weights={'pos': 1.0, 'cos': 1.0, 'sin': 1.0, 'width': 2.0}
    )

def create_balanced_boost():
    """Boost quality and width (most important for grasping)"""
    return EnhancedStrategy2_MoE(
        loss_weights={'pos': 1.5, 'cos': 1.0, 'sin': 1.0, 'width': 1.5}
    )

def create_angle_focused():
    """Emphasize angle precision (for fine manipulation)"""
    return EnhancedStrategy2_MoE(
        loss_weights={'pos': 1.0, 'cos': 1.5, 'sin': 1.5, 'width': 1.0}
    )