"""
Final, robust implementation of the feature-level ensemble.

This version includes all recommended best practices:
- A U-Net style prediction head for improved decoding capacity.
- An annealed oracle loss to guide the router with a curriculum.
- Adaptive load balancing to encourage exploration early in training.
- A decomposed, weighted main loss for training stability.
- A soft-to-hard routing schedule controlled externally.
- All necessary helper classes and functions for a complete module.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
import os
import logging
import sys

logger = logging.getLogger(__name__)

# =================================================================================
# Supporting Functions and Classes
# =================================================================================

def setup_logging(args, curr_time):
    """Sets up file and stream logging."""
    log_dir = os.path.join(args.log_base_dir, args.net_type, args.model, curr_time)
    os.makedirs(log_dir, exist_ok=True)
    log_filename = os.path.join(log_dir, f"train_{args.model}_{curr_time}.log")

    if logger.hasHandlers():
        for handler in logger.handlers[:]:
            logger.removeHandler(handler)
            handler.close()

    logger.setLevel(logging.INFO)
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')

    file_handler = logging.FileHandler(log_filename, mode='w')
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)
    logger.info(f"Logging to: {log_filename}")


class ExpertAdapter(nn.Module):
    """Wraps an expert model to extract features and predictions non-invasively."""
    def __init__(self, base_model, feature_layer_name):
        super().__init__()
        self.base_model = base_model
        for param in self.base_model.parameters():
            param.requires_grad = False

        self.features = None
        try:
            # Register a forward hook to capture intermediate features
            feature_layer = dict(self.base_model.named_modules())[feature_layer_name]
            feature_layer.register_forward_hook(self._hook)
        except KeyError:
            available = list(dict(self.base_model.named_modules()).keys())
            raise KeyError(f"Layer '{feature_layer_name}' not found. Available: {available}")

    def _hook(self, module, input, output):
        self.features = output

    def forward(self, x):
        return self.base_model(x)

    def get_features(self, x):
        """Runs a forward pass to capture and return intermediate features."""
        self.base_model.eval()
        with torch.no_grad():
            _ = self.base_model(x)
        return self.features

    def get_pred_map(self, x):
        """Runs a forward pass and returns the final prediction map [B, 4, H, W]."""
        self.base_model.eval()
        with torch.no_grad():
            pred = self.base_model(x)
            if isinstance(pred, dict):
                return torch.cat([pred['pos'], pred['cos'], pred['sin'], pred['width']], dim=1)
            elif isinstance(pred, (list, tuple)):
                return torch.cat(pred, dim=1)
            return pred


def _make_unet_head(in_channels, out_channels, mid_channels):
    """Creates a simple U-Net style decoder head for better spatial decoding."""
    return nn.Sequential(
        nn.Conv2d(in_channels, mid_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(mid_channels),
        nn.ReLU(inplace=True),
        nn.Conv2d(mid_channels, mid_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(mid_channels),
        nn.ReLU(inplace=True),
        nn.Conv2d(mid_channels, out_channels, kernel_size=1)
    )

# =================================================================================
# Main Ensemble Architecture
# =================================================================================

class ImprovedOptimizedEnsemble(nn.Module):
    """Final robust ensemble with full training curriculum."""
    def __init__(self, gr_ch=128, gg_ch=8, gp_ch=32, unified_channels=64, num_experts=3,
                 use_hard_routing=False, tau=2.0, router_hidden_dim=128):
        super().__init__()
        self.num_experts = num_experts
        self.use_hard_routing = use_hard_routing # Controlled by the training loop
        self.tau = tau
        self.training_step = 0

        unified_groups = min(32, unified_channels // 2 if unified_channels > 1 else 1)

        # Projection layers to unify feature spaces
        self.project_gr = self._make_projection(gr_ch, unified_channels, unified_groups)
        self.project_gg = self._make_projection(gg_ch, unified_channels, unified_groups)
        self.project_gp = self._make_projection(gp_ch, unified_channels, unified_groups)

        # Router that operates on concatenated, normalized features
        router_input_channels = unified_channels * num_experts
        self.router_feature_processor = nn.Sequential(
            nn.Conv2d(router_input_channels, router_hidden_dim, 3, padding=1, bias=False),
            nn.BatchNorm2d(router_hidden_dim), nn.ReLU(inplace=True),
            nn.Conv2d(router_hidden_dim, router_hidden_dim, 3, padding=1, bias=False),
            nn.BatchNorm2d(router_hidden_dim), nn.ReLU(inplace=True)
        )
        self.global_router = self._make_router_path(router_hidden_dim, num_experts, is_global=True)
        self.local_router = self._make_router_path(router_hidden_dim, num_experts, is_global=False)
        self.routing_combination = nn.Parameter(torch.tensor([0.5, 0.5]))

        # High-capacity U-Net prediction head
        self.prediction_head = _make_unet_head(
            in_channels=unified_channels,
            out_channels=4,
            mid_channels=unified_channels * 2
        )
        self._print_parameter_info()

    def _make_projection(self, in_ch, out_ch, groups):
        return nn.Sequential(nn.Conv2d(in_ch, out_ch, 1, bias=False), nn.GroupNorm(groups, out_ch), nn.ReLU(inplace=True))

    def _make_router_path(self, hidden_dim, num_experts, is_global):
        if is_global:
            return nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(hidden_dim, hidden_dim // 2, 1), nn.ReLU(inplace=True),
                nn.Conv2d(hidden_dim // 2, num_experts, 1)
            )
        return nn.Conv2d(hidden_dim, num_experts, kernel_size=1)

    def _print_parameter_info(self):
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        logger.info(f"[ImprovedOptimizedEnsemble] Trainable Parameters: {trainable_params:,}")

    def forward(self, expert_features_dict):
        # Project and align features
        f_gr = self.project_gr(expert_features_dict['gr'])
        f_gg = self.project_gg(expert_features_dict['gg'])
        f_gp = self.project_gp(expert_features_dict['gp'])
        target_size = f_gr.shape[2:]
        f_gg_aligned = F.interpolate(f_gg, size=target_size, mode='bilinear', align_corners=False)
        f_gp_aligned = F.interpolate(f_gp, size=target_size, mode='bilinear', align_corners=False)

        # Normalize features before routing to prevent scale bias
        norm_gr = F.layer_norm(f_gr, f_gr.shape[1:])
        norm_gg = F.layer_norm(f_gg_aligned, f_gg_aligned.shape[1:])
        norm_gp = F.layer_norm(f_gp_aligned, f_gp_aligned.shape[1:])

        # Get routing logits
        router_input = torch.cat([norm_gr, norm_gg, norm_gp], dim=1)
        router_features = self.router_feature_processor(router_input)
        global_logits = self.global_router(router_features).expand_as(self.local_router(router_features))
        local_logits = self.local_router(router_features)
        routing_weights = F.softmax(self.routing_combination, dim=0)
        routing_logits = routing_weights[0] * global_logits + routing_weights[1] * local_logits

        # Generate gates with soft-to-hard curriculum
        if self.use_hard_routing and self.training:
            current_tau = max(0.5, self.tau * (0.9 ** (self.training_step // 1000)))
            gates = F.gumbel_softmax(routing_logits.float(), tau=current_tau, dim=1, hard=True).to(routing_logits.dtype)
        else:
            gates = F.softmax(routing_logits / self.tau, dim=1)

        # Fuse features and predict
        stacked_features = torch.stack([f_gr, f_gg_aligned, f_gp_aligned], dim=1)
        fused_features = (gates.unsqueeze(2) * stacked_features).sum(dim=1)
        prediction_map = self.prediction_head(fused_features)
        final_prediction = F.interpolate(prediction_map, size=(300, 300), mode='bilinear', align_corners=False)

        return final_prediction, routing_logits, gates

    def compute_loss(self, x_rgbd, y_true, adapted_experts, epoch=0, total_epochs=50,
                     lambda_router_start=0.5, lambda_balance=0.01):
        # Get expert features and predictions for oracle
        expert_features_dict = {name: expert.get_features(x_rgbd) for name, expert in adapted_experts.items()}
        expert_preds_list = [expert.get_pred_map(x_rgbd) for expert in adapted_experts.values()]

        # Forward pass
        final_prediction, routing_logits, gates = self.forward(expert_features_dict)

        # Decomposed main task loss for stability
        gt_pos, gt_cos, gt_sin, gt_width = y_true
        pred_pos, pred_cos, pred_sin, pred_width = final_prediction.split(1, dim=1)
        loss_pos = F.binary_cross_entropy_with_logits(pred_pos, gt_pos)
        loss_angle = F.mse_loss(pred_cos, gt_cos) + F.mse_loss(pred_sin, gt_sin)
        loss_width = F.mse_loss(pred_width, gt_width)
        loss_main = loss_pos + loss_angle + 0.2 * loss_width

        # Annealed oracle loss for router guidance
        expert_preds = torch.stack(expert_preds_list, dim=1)
        gt_map_full = torch.cat(y_true, dim=1)
        per_pixel_error = ((expert_preds - gt_map_full.unsqueeze(1))**2).mean(dim=2)
        best_expert_idx = per_pixel_error.argmin(dim=1)
        target_for_router = F.interpolate(
            best_expert_idx.float().unsqueeze(1), size=routing_logits.shape[2:], mode='nearest'
        ).long().squeeze(1)
        loss_router = F.cross_entropy(routing_logits, target_for_router)

        # Adaptive load balancing loss
        usage = gates.mean(dim=[0, 2, 3])
        balance_strength = min(1.0, epoch / (total_epochs * 0.5)) # Ramp up over first half of training
        loss_balance = balance_strength * F.mse_loss(usage, torch.full_like(usage, 1.0 / self.num_experts))

        # Total loss with decaying oracle weight & adaptive balancing
        progress = epoch / total_epochs
        current_lambda_router = lambda_router_start * (1 - progress)**2
        total_loss = loss_main + current_lambda_router * loss_router + lambda_balance * loss_balance

        return {
            'loss': total_loss,
            'pred': {'pos': pred_pos, 'cos': pred_cos, 'sin': pred_sin, 'width': pred_width},
            'losses': {
                'main': loss_main, 'router': loss_router,
                'router_w': current_lambda_router * loss_router, 'balance': loss_balance,
            },
            'metrics': {
                'usage': usage.detach(), 'confidence': F.softmax(routing_logits, dim=1).max(dim=1)[0].mean(),
                'lambda_r': current_lambda_router, 'balance_strength': balance_strength,
            }
        }

    def set_training_step(self, step):
        self.training_step = step

# =================================================================================
# Utility Functions
# =================================================================================

def verify_expert_shapes(adapted_experts, sample_input):
    """
    More detailed shape verification with channel detection.
    """
    print("\n=== DETAILED Expert Feature Shape Verification ===")
    detected_channels = {}
    
    for name, expert in adapted_experts.items():
        try:
            with torch.no_grad():
                # Test feature extraction
                features = expert.get_features(sample_input)
                detected_channels[name] = features.shape[1]
                print(f"✅ {name.upper()}: Features shape = {features.shape}")
                
                # Test forward pass  
                pred = expert(sample_input)
                if isinstance(pred, dict):
                    pred_shape = {k: v.shape for k, v in pred.items()}
                elif isinstance(pred, (list, tuple)):
                    pred_shape = [p.shape for p in pred]
                else:
                    pred_shape = pred.shape
                print(f"   {name.upper()}: Prediction shape = {pred_shape}")
                
        except Exception as e:
            print(f"❌ ERROR in {name.upper()}: {e}")
            raise
    
    print("\n=== DETECTED CHANNEL COUNTS ===")
    for name, channels in detected_channels.items():
        print(f"{name}_ch = {channels}")
    
    print("\n✅ Use these channel counts in your model initialization!")
    return detected_channels

def smoke_test_ensemble(model, adapted_experts, device='cuda'):
    """Performs a quick test to ensure the model runs without errors."""
    logger.info("Running ensemble smoke test...")
    dummy_input = torch.randn(2, 4, 300, 300).to(device)
    dummy_truth = [torch.rand(2, 1, 300, 300).to(device) for _ in range(4)]
    try:
        model.train()
        model.use_hard_routing = True # Test hard routing path
        model.compute_loss(dummy_input, dummy_truth, adapted_experts, epoch=10, total_epochs=20)
        model.eval()
        model.use_hard_routing = False # Test eval path
        model.compute_loss(dummy_input, dummy_truth, adapted_experts, epoch=10, total_epochs=20)
        logger.info("  ✅ Smoke test PASSED.")
    except Exception as e:
        logger.error(f"  ❌ Smoke test FAILED: {e}", exc_info=True)
        raise