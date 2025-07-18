# synthesized_cross_attention_ensemble_with_utils.py
# FINAL RECOMMENDED IMPLEMENTATION WITH COMPLETE UTILITY SUITE

import torch
import torch.nn as nn
import torch.nn.functional as F
import logging
import math
import os
from tqdm import tqdm

# --- Setup Logging ---
logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# --- Main Model Components (from previous response) ---

class ExpertAdapter(nn.Module):
    # Unchanged
    def __init__(self, base_model, feature_layer_name):
        super().__init__()
        self.base_model = base_model
        for param in self.base_model.parameters(): param.requires_grad = False
        self.features = None
        try:
            layer = dict(self.base_model.named_modules())[feature_layer_name]
            layer.register_forward_hook(self._hook)
        except KeyError:
            available = list(dict(self.base_model.named_modules()).keys())
            raise KeyError(f"Layer '{feature_layer_name}' not in model. Available: {available}")

    def _hook(self, _, __, output): self.features = output
    def forward(self, x): return self.base_model(x)
    @torch.no_grad()
    def get_features(self, x):
        self.base_model.eval(); _ = self.base_model(x)
        return self.features

class CrossAttentionRouter(nn.Module):
    # Unchanged
    def __init__(self, unified_channels, num_heads=4, dropout=0.1):
        super().__init__()
        self.attention = nn.MultiheadAttention(embed_dim=unified_channels, num_heads=num_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(unified_channels)
        self.norm2 = nn.LayerNorm(unified_channels)
        self.mlp = nn.Sequential(nn.Linear(unified_channels, unified_channels * 2), nn.GELU(), nn.Linear(unified_channels * 2, unified_channels))
        self.to_logit = nn.Linear(unified_channels, 1)

    def forward(self, rgbd_context, expert_features_stack):
        B, N_experts, HW, C = expert_features_stack.shape; all_logits = []
        for i in range(N_experts):
            expert_feat = expert_features_stack[:, i, :, :]
            attn_output, _ = self.attention(query=rgbd_context, key=expert_feat, value=expert_feat)
            context_with_attn = self.norm1(rgbd_context + attn_output)
            ff_output = self.mlp(context_with_attn)
            processed_context = self.norm2(context_with_attn + ff_output)
            logit = self.to_logit(processed_context)
            all_logits.append(logit)
        routing_logits_flat = torch.cat(all_logits, dim=-1)
        H = W = int(math.sqrt(HW))
        return routing_logits_flat.permute(0, 2, 1).reshape(B, N_experts, H, W)

class CrossAttentionEnsemble(nn.Module):
    # Mostly unchanged, but with updated compute_loss
    def __init__(self, gr_ch=128, gg_ch=8, gp_ch=32, unified_channels=64, num_experts=3, use_hard_routing=True, tau=1.0, **kwargs):
        super().__init__()
        self.num_experts, self.use_hard_routing, self.tau = num_experts, use_hard_routing, tau
        self.training_step = 0
        groups = min(32, unified_channels//2 or 1)
        self.project_gr = nn.Sequential(nn.Conv2d(gr_ch, unified_channels, 1), nn.GroupNorm(groups, unified_channels), nn.ReLU())
        self.project_gg = nn.Sequential(nn.Conv2d(gg_ch, unified_channels, 1), nn.GroupNorm(groups, unified_channels), nn.ReLU())
        self.project_gp = nn.Sequential(nn.Conv2d(gp_ch, unified_channels, 1), nn.GroupNorm(groups, unified_channels), nn.ReLU())
        self.rgbd_encoder = nn.Sequential(nn.Conv2d(4, 32, 5, 2, 2), nn.GroupNorm(8, 32), nn.ReLU(), nn.Dropout2d(0.2), nn.Conv2d(32, unified_channels, 1), nn.GroupNorm(groups, unified_channels), nn.ReLU())
        self.router = CrossAttentionRouter(unified_channels, num_heads=4)
        self.prediction_head = nn.Sequential(nn.Conv2d(unified_channels, unified_channels*2, 3, 1, 1), nn.BatchNorm2d(unified_channels*2), nn.ReLU(), nn.Conv2d(unified_channels*2, 4, 1), nn.Upsample((300,300), mode='bilinear', align_corners=False))
        self._print_parameter_info()

    def _print_parameter_info(self):
        params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        logger.info(f"\n--- [CrossAttentionEnsemble] ---\n  - Trainable Parameters: {params:,}\n  - Architecture: Focused Cross-Attention with targeted regularization.\n  - Status: Recommended final model for training.\n-------------------------------------------\n")

    def forward(self, x_rgbd, expert_features_dict):
        f_gr = self.project_gr(expert_features_dict['gr']); f_gg = self.project_gg(expert_features_dict['gg']); f_gp = self.project_gp(expert_features_dict['gp'])
        target_size = f_gr.shape[2:]; f_gg_aligned = F.interpolate(f_gg, target_size, mode='bilinear', align_corners=False); f_gp_aligned = F.interpolate(f_gp, target_size, mode='bilinear', align_corners=False)
        f_raw_context = F.interpolate(self.rgbd_encoder(x_rgbd), target_size, mode='bilinear', align_corners=False)
        B, C, H, W = f_raw_context.shape
        rgbd_context_flat = f_raw_context.flatten(2).permute(0, 2, 1)
        expert_list = [f_gr, f_gg_aligned, f_gp_aligned]
        stacked_features = torch.stack(expert_list, dim=1)
        expert_stack_flat = stacked_features.flatten(3).permute(0, 1, 3, 2)
        routing_logits = self.router(rgbd_context_flat, expert_stack_flat)
        if self.use_hard_routing and self.training:
            current_tau = self.tau
            gates = F.gumbel_softmax(routing_logits, tau=current_tau, dim=1, hard=True)
        else: gates = F.softmax(routing_logits, dim=1)
        fused_features = (gates.unsqueeze(2) * stacked_features).sum(dim=1)
        final_prediction = self.prediction_head(fused_features)
        return final_prediction, routing_logits, gates

    def compute_loss(self, x_rgbd, y_true, adapted_experts, expert_features_dict, epoch=0, **kwargs):
        # *** UPDATED to use scheduler kwargs ***
        expert_preds_list = []
        with torch.no_grad():
            for name, expert in adapted_experts.items():
                pred = expert(x_rgbd)
                pred_map = torch.cat(list(pred.values()), dim=1) if isinstance(pred, dict) else pred
                if isinstance(pred_map, (list, tuple)): pred_map = torch.cat(pred_map, dim=1)
                expert_preds_list.append(pred_map)
        
        final_prediction, routing_logits, gates = self.forward(x_rgbd, expert_features_dict)
        gt_map = torch.cat(y_true, dim=1)
        loss_main = F.mse_loss(final_prediction, gt_map)
        
        expert_preds = torch.stack(expert_preds_list, dim=1)
        per_expert_error = ((expert_preds - gt_map.unsqueeze(1))**2).mean(dim=2)
        best_expert_per_pixel = per_expert_error.argmin(dim=1)
        target_for_router = F.interpolate(best_expert_per_pixel.float().unsqueeze(1), size=routing_logits.shape[2:], mode='nearest').long().squeeze(1)
        loss_router = F.cross_entropy(routing_logits, target_for_router)
        
        usage = gates.mean(dim=[0, 2, 3])
        target_usage = torch.full_like(usage, 1.0 / self.num_experts)
        balance_strength = min(1.0, epoch / 20.0)
        loss_balance = balance_strength * F.mse_loss(usage, target_usage)

        # Entropy regularization to encourage exploration early in training
        gate_entropy = -(gates.softmax(dim=1) * (gates.softmax(dim=1) + 1e-8).log()).sum(dim=1).mean()
        
        # Get hyperparameters from scheduler
        lambda_router = kwargs.get('lambda_router', 0.1)
        lambda_balance = kwargs.get('lambda_balance', 0.01)
        lambda_entropy = kwargs.get('lambda_entropy', 0.0) # Default to 0 if not provided
        
        total_loss = loss_main + lambda_router * loss_router + lambda_balance * loss_balance - lambda_entropy * gate_entropy

        return {
            'loss': total_loss,
            'pred': {'pos': final_prediction[:, 0:1], 'cos': final_prediction[:, 1:2], 'sin': final_prediction[:, 2:3], 'width': final_prediction[:, 3:4]},
            'losses': {'main': loss_main.item(), 'router': loss_router.item(), 'balance': loss_balance.item(), 'entropy': gate_entropy.item()},
            'metrics': {'expert_usage': usage.detach().cpu()}
        }
    def set_training_step(self, step): self.training_step = step

# --- NEW/UPDATED UTILITY FUNCTIONS ---

def verify_expert_shapes(adapted_experts, sample_input):
    """
    Verifies expert feature shapes and returns detected channel counts.
    (This function is unchanged but remains essential).
    """
    logger.info("=== Verifying Expert Feature Shapes ===")
    detected_channels = {}
    for name, expert in adapted_experts.items():
        try:
            features = expert.get_features(sample_input)
            detected_channels[name] = features.shape[1]
            logger.info(f"✅ {name.upper()}: Features shape = {features.shape}")
        except Exception as e:
            logger.error(f"❌ ERROR getting features from {name.upper()}: {e}")
            raise
    logger.info("======================================")
    return detected_channels

def smoke_test_ensemble(model, device='cuda'):
    """
    Performs a quick forward pass with dummy data to catch runtime errors.
    (Updated for the new model).
    """
    logger.info("🚀 Running Smoke Test for Ensemble 🚀")
    model.to(device).eval()

    # Get channel info from the instantiated model
    gr_ch = model.project_gr[0].in_channels
    gg_ch = model.project_gg[0].in_channels
    gp_ch = model.project_gp[0].in_channels
    
    # Create dummy data
    dummy_rgbd = torch.randn(2, 4, 300, 300).to(device)
    dummy_feats = {
        'gr': torch.randn(2, gr_ch, 38, 38).to(device),
        'gg': torch.randn(2, gg_ch, 300, 300).to(device),
        'gp': torch.randn(2, gp_ch, 150, 150).to(device)
    }
    
    try:
        with torch.no_grad():
            pred, logits, gates = model(dummy_rgbd, dummy_feats)
        logger.info(f"✅ Final Prediction Shape: {pred.shape}")
        logger.info(f"✅ Routing Logits Shape: {logits.shape}")
        assert pred.shape == (2, 4, 300, 300)
        assert logits.shape[:2] == (2, model.num_experts)
        logger.info("🎉 SMOKE TEST PASSED SUCCESSFULLY! 🎉")
    except Exception as e:
        logger.error(f"❌ SMOKE TEST FAILED: {e}", exc_info=True)
        raise

class EnsembleTrainingScheduler:
    """Manages a training curriculum for loss weights and hyperparameters."""
    def __init__(self, total_epochs):
        self.total_epochs = total_epochs

    def get_hyperparams(self, epoch):
        """Returns a dict of hyperparameters for the current epoch."""
        progress = epoch / self.total_epochs
        
        # Early training: High temperature, encourage exploration (entropy)
        if progress < 0.2:
            return {
                'lambda_router': 0.1,
                'lambda_balance': 0.005,
                'lambda_entropy': 0.02,  # Encourage gates to be less certain
                'tau': 2.0,              # High temperature for softer Gumbel-Softmax
                'use_hard_routing': True
            }
        # Mid training: Lower temperature, start enforcing balance
        elif progress < 0.7:
            return {
                'lambda_router': 0.1,
                'lambda_balance': 0.01,
                'lambda_entropy': 0.005, # Reduce entropy bonus
                'tau': 1.0,
                'use_hard_routing': True
            }
        # Late training: Low temperature, strict balance, no entropy bonus
        else:
            return {
                'lambda_router': 0.1,
                'lambda_balance': 0.02,
                'lambda_entropy': 0.0,   # Turn off entropy bonus
                'tau': 0.5,              # Low temperature for sharper decisions
                'use_hard_routing': True
            }

class FeatureCacher:
    """
    Pre-computes and caches expert features to disk to accelerate training.
    This is a major optimization.
    """
    def __init__(self, cache_dir, adapted_experts):
        self.cache_dir = cache_dir
        self.adapted_experts = adapted_experts
        os.makedirs(cache_dir, exist_ok=True)
        logger.info(f"FeatureCacher initialized. Cache directory: {self.cache_dir}")

    def cache_features_for_dataset(self, dataset, device, batch_size=32):
        logger.info(f"Starting to cache features for {len(dataset)} samples...")
        # Use a simple dataloader for caching
        dataloader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=4)
        
        for batch in tqdm(dataloader, desc="Caching Expert Features"):
            # Assumes dataset returns (x, y, index, ...)
            x, y, idx, *_ = batch
            x = x.to(device)
            
            with torch.no_grad():
                for name, expert in self.adapted_experts.items():
                    # Get features for the whole batch
                    features = expert.get_features(x).cpu() # Move to CPU before saving
                    # Save features for each sample in the batch individually
                    for i in range(x.shape[0]):
                        sample_idx = idx[i].item()
                        cache_path = os.path.join(self.cache_dir, f"{name}_feat_{sample_idx}.pt")
                        if not os.path.exists(cache_path):
                             torch.save(features[i], cache_path)
        logger.info(f"✅ Caching complete for {len(dataset)} samples.")