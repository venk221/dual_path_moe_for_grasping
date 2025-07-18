import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class DynamicStrategy2_MoE_v2(nn.Module):
    """
    IMPROVED Dynamic Strategy 2: Data-dependent granular weights
    
    Key improvements over your version:
    1. More sophisticated router architecture
    2. Better angle/width processing (matching your working baseline)
    3. Enhanced debugging capabilities
    4. Router regularization to encourage diverse weighting
    """
    
    def __init__(self, num_experts: int = 3, num_outputs: int = 4, loss_weights: dict = None):
        super().__init__()
        self.num_experts = num_experts
        self.num_outputs = num_outputs

        # IMPROVED Router: More sophisticated architecture
        self.router = nn.Sequential(
            # First block: Local feature extraction
            nn.Conv2d(13, 32, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            
            # Second block: Deeper feature understanding
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            
            # Third block: Abstract decision making
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            
            # Global reasoning
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            
            # Decision layers
            nn.Linear(128, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),  # Prevent overfitting to training images
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(128, num_experts * num_outputs)  # [B, 12]
        )

        # Loss functions
        self.bce_loss = nn.BCEWithLogitsLoss()
        self.mse_loss = nn.MSELoss()

        # Loss weights
        if loss_weights is None:
            self.loss_weights = {'pos': 1.0, 'cos': 1.0, 'sin': 1.0, 'width': 1.0}
        else:
            self.loss_weights = loss_weights

        # Router diversity loss weight (encourages using different experts)
        self.diversity_weight = 0.01

        print(f"[INIT] IMPROVED DynamicStrategy2_MoE with deeper router")
        print(f"[INIT] Loss weights: {self.loss_weights}")
        print(f"[INIT] Router diversity regularization: {self.diversity_weight}")

    def get_dynamic_weights(self, x_combined: torch.Tensor):
        """
        Get dynamic weights with better normalization
        """
        B = x_combined.shape[0]
        
        # Get raw logits from router
        weight_logits = self.router(x_combined)  # [B, 12]
        weight_logits = weight_logits.view(B, self.num_experts, self.num_outputs)  # [B, 3, 4]
        
        # Apply softmax across experts (each output type sums to 1 across experts)
        weights = F.softmax(weight_logits, dim=1)  # [B, 3, 4]
        
        return weights, weight_logits

    def compute_diversity_loss(self, weight_logits: torch.Tensor):
        """
        Encourage the router to use different experts for different samples
        This prevents the router from always picking the same expert
        """
        # weight_logits: [B, 3, 4]
        
        # Compute variance of weights across the batch
        # Higher variance = more diverse expert usage
        batch_mean_weights = F.softmax(weight_logits, dim=1).mean(dim=0)  # [3, 4]
        
        # Encourage uniform distribution across experts (entropy maximization)
        # Uniform would be [0.33, 0.33, 0.33] for each output
        uniform_target = torch.ones_like(batch_mean_weights) / self.num_experts
        diversity_loss = F.mse_loss(batch_mean_weights, uniform_target)
        
        return diversity_loss

    def _get_fused_outputs(self, x_combined: torch.Tensor):
        """
        IMPROVED fusion with better processing (matching your working baseline)
        """
        B, _, H, W = x_combined.shape
        
        # Get dynamic weights
        weights, weight_logits = self.get_dynamic_weights(x_combined)  # [B, 3, 4]
        
        # Extract and reshape expert outputs
        expert_outputs_flat = x_combined[:, :9]  # [B, 9, H, W]
        expert_reshaped = expert_outputs_flat.view(B, self.num_experts, 3, H, W)  # [B, 3, 3, H, W]
        
        # Extract individual output types
        quality_experts = expert_reshaped[:, :, 0]  # [B, 3, H, W]
        angle_experts = expert_reshaped[:, :, 1]    # [B, 3, H, W]
        width_experts = expert_reshaped[:, :, 2]    # [B, 3, H, W]
        
        # IMPROVED: Process angles like your working baseline
        angle_clamped = torch.clamp(angle_experts, min=-math.pi, max=math.pi)
        cos_experts = torch.cos(angle_clamped)  # [B, 3, H, W]
        sin_experts = torch.sin(angle_clamped)  # [B, 3, H, W]
        
        # IMPROVED: Process width like your working baseline (CRITICAL!)
        width_processed = torch.clamp(F.relu(width_experts), min=1e-3, max=50.0)  # NOT 150.0!
        
        # Stack all expert outputs: [B, 3, 4, H, W]
        all_expert_outputs = torch.stack([
            quality_experts, cos_experts, sin_experts, width_processed
        ], dim=2)
        
        # Apply dynamic weights: [B, 3, 4] -> [B, 3, 4, 1, 1]
        weights_broadcast = weights.unsqueeze(-1).unsqueeze(-1)
        
        # Fuse using dynamic weights
        fused_outputs = torch.sum(all_expert_outputs * weights_broadcast, dim=1)  # [B, 4, H, W]
        
        # IMPROVED: Apply final activations like your working baseline
        pos_pred = torch.sigmoid(fused_outputs[:, 0:1])  # [B, 1, H, W]
        cos_pred = torch.clamp(fused_outputs[:, 1:2], min=-1.0, max=1.0)  # NOT tanh!
        sin_pred = torch.clamp(fused_outputs[:, 2:3], min=-1.0, max=1.0)  # NOT tanh!
        width_pred = torch.clamp(fused_outputs[:, 3:4], min=1e-3, max=50.0)  # NOT 150.0!
        
        # Return both raw logits (for loss) and predictions
        fused_logits = fused_outputs  # For loss computation
        predictions = {'pos': pos_pred, 'cos': cos_pred, 'sin': sin_pred, 'width': width_pred}
        
        return fused_logits, predictions, weights, weight_logits

    def forward(self, x_combined: torch.Tensor):
        """Forward pass returning final predictions"""
        _, predictions, _, _ = self._get_fused_outputs(x_combined)
        return predictions['pos'], predictions['cos'], predictions['sin'], predictions['width']

    def compute_loss(self, x_combined: torch.Tensor, yc_list: list):
        """
        IMPROVED loss computation with diversity regularization
        """
        # Get fused outputs and weights
        fused_logits, predictions, weights, weight_logits = self._get_fused_outputs(x_combined)
        
        # Prepare ground truth (robust shape handling)
        gt_pos = yc_list[0].float()
        gt_cos = yc_list[1].float()
        gt_sin = yc_list[2].float()
        gt_width = yc_list[3].float()
        
        # Add channel dimension if missing
        if gt_pos.ndim == 3:
            gt_pos = gt_pos.unsqueeze(1)
        if gt_cos.ndim == 3:
            gt_cos = gt_cos.unsqueeze(1)
        if gt_sin.ndim == 3:
            gt_sin = gt_sin.unsqueeze(1)
        if gt_width.ndim == 3:
            gt_width = gt_width.unsqueeze(1)
        
        # IMPROVED: For BCE, use raw quality logits (before sigmoid)
        # Need to recompute raw quality logits for BCE
        B, _, H, W = x_combined.shape
        expert_outputs = x_combined[:, :9].view(B, self.num_experts, 3, H, W)
        quality_experts_raw = expert_outputs[:, :, 0]  # [B, 3, H, W] - raw logits
        
        # Apply dynamic weighting to raw quality
        quality_weights = weights[:, :, 0].unsqueeze(-1).unsqueeze(-1)  # [B, 3, 1, 1]
        quality_logits_raw = torch.sum(quality_experts_raw * quality_weights, dim=1, keepdim=True)  # [B, 1, H, W]
        
        # Compute main losses
        pos_loss = self.bce_loss(quality_logits_raw, gt_pos)
        cos_loss = self.mse_loss(predictions['cos'], gt_cos)
        sin_loss = self.mse_loss(predictions['sin'], gt_sin)
        width_loss = self.mse_loss(predictions['width'], gt_width)
        
        # IMPROVED: Add diversity loss to encourage varied expert usage
        diversity_loss = self.compute_diversity_loss(weight_logits)
        
        # Combine losses
        main_loss = (pos_loss * self.loss_weights['pos'] +
                     cos_loss * self.loss_weights['cos'] +
                     sin_loss * self.loss_weights['sin'] +
                     width_loss * self.loss_weights['width'])
        
        total_loss = main_loss + (diversity_loss * self.diversity_weight)
        
        # Stability check
        if torch.isnan(total_loss) or torch.isinf(total_loss):
            print(f"[ERROR] NaN/Inf loss detected!")
            total_loss = torch.tensor(1.0, device=x_combined.device, requires_grad=True)

        return {
            'loss': total_loss,
            'pos_loss': pos_loss.detach(),
            'cos_loss': cos_loss.detach(),
            'sin_loss': sin_loss.detach(),
            'width_loss': width_loss.detach(),
            'diversity_loss': diversity_loss.detach(),
            'pred': predictions
        }

    def debug_dynamic_weights(self, x_combined: torch.Tensor):
        """
        Enhanced debugging to understand router behavior
        """
        with torch.no_grad():
            weights, weight_logits = self.get_dynamic_weights(x_combined)  # [B, 3, 4]
            
            expert_names = ['GRCNN', 'GGCNN', 'GPNN']
            output_names = ['Quality', 'Cos', 'Sin', 'Width']
            
            print(f"\n🔍 DYNAMIC ROUTER ANALYSIS (Batch size: {weights.shape[0]}):")
            
            # 1. Show average weights across batch
            mean_weights = weights.mean(dim=0).cpu().numpy()  # [3, 4]
            print(f"\nAverage weights across batch:")
            print(f"{'Expert':<8}", end="")
            for output in output_names:
                print(f"{output:>8}", end="")
            print()
            print("-" * 40)
            
            for i, expert in enumerate(expert_names):
                print(f"{expert:<8}", end="")
                for j in range(4):
                    print(f"{mean_weights[i, j]:>8.3f}", end="")
                print()
            
            # 2. Check variance (are weights actually dynamic?)
            weight_variance = weights.var(dim=0).mean().item()
            print(f"\nWeight variance across batch: {weight_variance:.6f}")
            
            if weight_variance < 1e-4:
                print("⚠️ WARNING: Low variance - router may not be learning dynamic behavior!")
            elif weight_variance < 1e-3:
                print("🟡 MODERATE: Some variation but could be more dynamic")
            else:
                print("✅ GOOD: Strong dynamic behavior across images")
            
            # 3. Check expert usage diversity
            dominant_experts = weights.argmax(dim=1)  # [B, 4] - which expert dominates each output
            for out_idx, out_name in enumerate(output_names):
                expert_usage = dominant_experts[:, out_idx].bincount(minlength=3).float()
                expert_percentages = expert_usage / expert_usage.sum() * 100
                print(f"\n{out_name} - Expert dominance:")
                for exp_idx, exp_name in enumerate(expert_names):
                    print(f"  {exp_name}: {expert_percentages[exp_idx]:.1f}%")
                
                # Check if one expert dominates too much
                max_usage = expert_percentages.max().item()
                if max_usage > 80:
                    print(f"  ⚠️ Warning: {expert_names[expert_percentages.argmax()]} dominates {max_usage:.1f}%")
                elif max_usage > 60:
                    print(f"  🟡 Moderate: {expert_names[expert_percentages.argmax()]} leads with {max_usage:.1f}%")
                else:
                    print(f"  ✅ Good diversity: Max usage {max_usage:.1f}%")
            
            return weights, weight_variance
    
    def analyze_expert_specialization(self, dataloader, device, num_batches=10):
        """
        Analyze what types of images make the router prefer each expert
        """
        self.eval()
        all_weights = []
        
        with torch.no_grad():
            for batch_idx, (x_combined, _) in enumerate(dataloader):
                if batch_idx >= num_batches:
                    break
                    
                x_combined = x_combined.to(device)
                weights, _ = self.get_dynamic_weights(x_combined)
                all_weights.append(weights.cpu())
        
        all_weights = torch.cat(all_weights, dim=0)  # [N, 3, 4]
        
        print(f"\n📊 EXPERT SPECIALIZATION ANALYSIS ({all_weights.shape[0]} samples):")
        
        expert_names = ['GRCNN', 'GGCNN', 'GPNN']
        output_names = ['Quality', 'Cos', 'Sin', 'Width']
        
        for out_idx, out_name in enumerate(output_names):
            print(f"\n{out_name} specialization:")
            output_weights = all_weights[:, :, out_idx]  # [N, 3]
            
            for exp_idx, exp_name in enumerate(expert_names):
                expert_weights = output_weights[:, exp_idx]
                mean_conf = expert_weights.mean().item()
                std_conf = expert_weights.std().item()
                high_conf_pct = (expert_weights > 0.5).float().mean().item() * 100
                
                print(f"  {exp_name}: avg={mean_conf:.3f}±{std_conf:.3f}, high_conf={high_conf_pct:.1f}%")
        
        self.train()
        return all_weights