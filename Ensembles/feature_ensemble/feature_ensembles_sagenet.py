import os
import logging
from tqdm import tqdm
import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format='%(asctime)s  %(levelname)s  %(message)s')
# --------------------------------------------------------------------------
# 1. HELPER MODULES: The SOTA Building Blocks
# --------------------------------------------------------------------------
class ExpertAdapter(nn.Module):
    """
    Wraps an expert model to extract intermediate features using hooks.
    This is non-invasive and doesn't require modifying the expert's code.
    """
    def __init__(self, base_model, feature_layer_name):
        super().__init__()
        self.base_model = base_model
        for param in self.base_model.parameters():
            param.requires_grad = False
            
        self.features = None
        try:
            feature_layer = dict(self.base_model.named_modules())[feature_layer_name]
            feature_layer.register_forward_hook(self._hook)
        except KeyError:
            raise KeyError(f"Layer '{feature_layer_name}' not found in model. Available layers: {list(dict(self.base_model.named_modules()).keys())}")

    def _hook(self, module, input, output):
        self.features = output

    def forward(self, x):
        return self.base_model(x)

    @torch.no_grad()
    def get_features(self, x):
        self.base_model.eval()
        _ = self.base_model(x)
        return self.features
    

class AddCoords(nn.Module):
    """
    Adds a 2-channel layer of normalized (x, y) coordinates to the input tensor.
    This provides the model with explicit positional awareness.
    """
    def __init__(self, with_r=False):
        super().__init__()
        self.with_r = with_r

    def forward(self, x):
        B, _, H, W = x.shape
        xx_channel = torch.arange(W, device=x.device).float().repeat(B, 1, H, 1) / (W - 1)
        yy_channel = torch.arange(H, device=x.device).float().repeat(B, 1, W, 1).permute(0, 1, 3, 2) / (H - 1)
        xx_channel = xx_channel * 2 - 1  # Normalize to [-1, 1]
        yy_channel = yy_channel * 2 - 1  # Normalize to [-1, 1]
        ret = torch.cat([x, xx_channel, yy_channel], dim=1)
        
        if self.with_r:
            rr = torch.sqrt(torch.pow(xx_channel, 2) + torch.pow(yy_channel, 2))
            ret = torch.cat([ret, rr], dim=1)
            
        return ret

class CBAM(nn.Module):
    """Convolutional Block Attention Module (CBAM)."""
    def __init__(self, channel, reduction=16, kernel_size=7):
        super().__init__()
        # Channel Attention
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(channel, channel // reduction, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(channel // reduction, channel, 1, bias=False)
        )
        # Spatial Attention
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=(kernel_size - 1) // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # Channel attention
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        channel_att = self.sigmoid(avg_out + max_out)
        x_att = x * channel_att
        
        # Spatial attention
        avg_out = torch.mean(x_att, dim=1, keepdim=True)
        max_out, _ = torch.max(x_att, dim=1, keepdim=True)
        spatial_att = self.sigmoid(self.conv(torch.cat([avg_out, max_out], dim=1)))
        x_out = x_att * spatial_att
        return x_out

class ResCbamBlock(nn.Module):
    """A Residual Block with a CBAM module embedded."""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.cbam = CBAM(out_channels)
        
        # Shortcut connection to handle differing channel sizes
        self.shortcut = nn.Sequential()
        if in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        identity = self.shortcut(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.cbam(out)  # Apply attention
        out += identity        # Add residual connection
        return self.relu(out)

def total_variation_loss(img, weight=1.0):
    """Computes the Total Variation Loss for a batch of images."""
    bs_img, c_img, h_img, w_img = img.size()
    tv_h = torch.pow(img[:, :, 1:, :] - img[:, :, :-1, :], 2).sum()
    tv_w = torch.pow(img[:, :, :, 1:] - img[:, :, :, :-1], 2).sum()
    return weight * (tv_h + tv_w) / (bs_img * c_img * h_img * w_img)


# --------------------------------------------------------------------------
# 2. THE MAIN MODEL: IOE_SOTA_Ensemble
# --------------------------------------------------------------------------

class SAGE_Net(nn.Module):
    """
    The State-of-the-Art IOE model, incorporating:
    1. Positional Encoding (`AddCoords`) for spatial awareness.
    2. A deeper, more powerful 'Res-CBAM' router.
    3. Stable 'Residual Gated Fusion' for output generation.
    4. Trained with a 'Spatial Consistency Loss' on the gates.
    """
    def __init__(self,
             gr_ch: int = 128,
             gg_ch: int = 8,
             gp_ch: int = 32,
             unified_channels: int = 64,
             num_experts: int = 3,
             use_hard_routing: bool = True,
             router_hidden_dim: int = 128,
             total_training_steps: int = None):  

        super().__init__()

        self.num_experts       = num_experts
        self.use_hard_routing  = use_hard_routing
        self.init_tau          = 3.0
        self.tau_floor         = 0.3
        self.tau_total_steps   = total_training_steps or 1
        self.training_step     = 0
        self.tau = 1.0
        
        unified_groups = min(32, unified_channels // 2 if unified_channels > 1 else 1)
        
        # A. PROJECTION LAYERS (Unchanged)
        self.project_gr = nn.Sequential(nn.Conv2d(gr_ch, unified_channels, 1), nn.GroupNorm(unified_groups, unified_channels), nn.ReLU())
        self.project_gg = nn.Sequential(nn.Conv2d(gg_ch, unified_channels, 1), nn.GroupNorm(unified_groups, unified_channels), nn.ReLU())
        self.project_gp = nn.Sequential(nn.Conv2d(gp_ch, unified_channels, 1), nn.GroupNorm(unified_groups, unified_channels), nn.ReLU())
        
        # B. UPGRADED ROUTER
        # B.1: Positional Encoding Layer
        self.add_coords = AddCoords()
        
        # B.2: Res-CBAM Router Core
        # The input has +2 channels for the coordinates
        router_input_channels = unified_channels * num_experts + 2 
        self.router_feature_processor = nn.Sequential(
            ResCbamBlock(router_input_channels, router_hidden_dim),
            ResCbamBlock(router_hidden_dim, router_hidden_dim)
        )
        
        # B.3: Dual-path routing heads (Unchanged)
        self.global_router = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(router_hidden_dim, router_hidden_dim // 2, 1), nn.ReLU(),
            nn.Conv2d(router_hidden_dim // 2, num_experts, 1)
        )
        self.local_router = nn.Conv2d(router_hidden_dim, num_experts, 1)
        self.routing_combination = nn.Parameter(torch.tensor([0.3, 0.7]))
        
        # C. PREDICTION HEAD (Unchanged)
        self.prediction_head = nn.Sequential(
            nn.Conv2d(unified_channels, unified_channels, 3, padding=1), nn.BatchNorm2d(unified_channels), nn.ReLU(),
            nn.Conv2d(unified_channels, unified_channels, 3, padding=1), nn.BatchNorm2d(unified_channels), nn.ReLU(),
            nn.Conv2d(unified_channels, 4, 1),
            nn.Upsample(size=(300, 300), mode='bilinear', align_corners=False)
        )

    def forward(self, expert_features_dict):
        # 1. Project and align expert features
        f_gr = self.project_gr(expert_features_dict['gr'])
        f_gg = self.project_gg(expert_features_dict['gg'])
        f_gp = self.project_gp(expert_features_dict['gp'])
        
        target_size = f_gr.shape[2:]
        f_gg_aligned = F.interpolate(f_gg, size=target_size, mode='bilinear', align_corners=False)
        f_gp_aligned = F.interpolate(f_gp, size=target_size, mode='bilinear', align_corners=False)
        
        # 2. Prepare router input with positional encoding
        router_input = torch.cat([f_gr, f_gg_aligned, f_gp_aligned], dim=1)
        router_input_with_coords = self.add_coords(router_input)
        
        # 3. Process through the Res-CBAM router
        router_features = self.router_feature_processor(router_input_with_coords)
        
        # 4. Dual-path routing and gating (Unchanged logic)
        global_logits = self.global_router(router_features)
        local_logits = self.local_router(router_features)
        combined_weights = F.softmax(self.routing_combination, dim=0)
        routing_logits = combined_weights[0] * global_logits.expand_as(local_logits) + combined_weights[1] * local_logits
        
        if self.use_hard_routing and self.training:
            current_tau = max(0.1, self.tau * 0.95 ** (self.training_step // 1000))
            gates = F.gumbel_softmax(routing_logits, tau=current_tau, dim=1, hard=True)
        else:
            gates = F.softmax(routing_logits, dim=1)
        
        # 5. UPGRADED: Residual Gated Fusion
        primary_features = f_gr  # Use GR as the stable base
        stacked_features = torch.stack([f_gr, f_gg_aligned, f_gp_aligned], dim=1)
        refinement = (gates.unsqueeze(2) * stacked_features).sum(dim=1)
        fused_features = primary_features + refinement # Learn a correction
        
        # 6. Generate final prediction
        final_prediction = self.prediction_head(fused_features)
    
        return final_prediction, routing_logits, gates

    def compute_loss(self, x_rgbd, y_true, adapted_experts, expert_features_dict, epoch=0, **kwargs):
        # 1. Get model outputs
        final_prediction, routing_logits, gates = self.forward(expert_features_dict)
        gt_pos,  gt_cos,  gt_sin,  gt_w   = y_true
        pred_pos, pred_cos, pred_sin, pred_w = final_prediction.split(1, dim=1)

        # ── 1. “GIoU-aware” pixel losses ────────────────────────────
        mask      = (gt_pos > 0).float()                   # graspable px
        mask_sum  = mask.sum().clamp(min=1.0)

        # 1-a  Quality / position  (L1)
        loss_pos  = (pred_pos - gt_pos).abs().mul(mask).sum() / mask_sum

        # 1-b  Angle  (cosine distance)
        pred_vec  = F.normalize(torch.cat([pred_cos, pred_sin], 1), dim=1)
        gt_vec    = F.normalize(torch.cat([gt_cos,  gt_sin ], 1), dim=1)
        cos_sim   = (pred_vec * gt_vec).sum(1, keepdim=True)          # [B,1,H,W]
        loss_ang  = (1.0 - cos_sim).mul(mask).sum() / mask_sum

        # 1-c  Width  (log-L1 + clamp)
        w_pred    = torch.clamp(pred_w,  1.0, 150.0)
        w_true    = torch.clamp(gt_w,    1.0, 150.0)
        loss_w    = (torch.log(w_pred) - torch.log(w_true)).abs().mul(mask).sum() / mask_sum

        loss_main = loss_pos + loss_ang + loss_w       
        # --- Main Task Loss ---
        gt_map = torch.cat(y_true, dim=1)
        loss_main = F.mse_loss(final_prediction, gt_map)
        
        # --- Top-k Soft Oracle ---
        k_percent = kwargs.get('k_percent', 0.05)
        with torch.no_grad():
            gt_map = torch.cat(y_true, dim=1)
            preds  = [torch.cat(list(e(x_rgbd).values()), 1)
                      if isinstance(e(x_rgbd), dict) else torch.cat(e(x_rgbd), 1)
                      for e in adapted_experts.values()]
            expert_pred   = torch.stack(preds, 1)                       # [B,E,4,H,W]
            per_err       = ((expert_pred - gt_map.unsqueeze(1))**2).mean(2)
            B, _, H, W    = gt_pos.shape
            K             = int(k_percent * H * W)
            target        = torch.full((B, H, W), -100, device=x_rgbd.device).long()
            for b in range(B):
                idx       = torch.topk(gt_pos[b,0].flatten(), K).indices
                h, w      = idx // W, idx % W
                target[b, h, w] = per_err[b,:,h,w].argmin(0)

        target_ds  = F.interpolate(target.unsqueeze(1).float(),
                                   size=routing_logits.shape[2:], mode='nearest').long().squeeze(1)
        loss_router = F.cross_entropy(routing_logits, target_ds, ignore_index=-100)



        # ── 3. Regularisers (same as before) ────────────────────────
        usage          = gates.mean((0,2,3))
        bal_strength   = min(1.0, epoch / 20.0)
        loss_balance   = bal_strength * F.mse_loss(usage,
                            torch.full_like(usage, 1.0 / self.num_experts))
        gate_entropy   = -(gates * (gates + 1e-8).log()).sum(1).mean()
        loss_entropy   = F.mse_loss(gate_entropy,
                            torch.log(torch.tensor(float(self.num_experts),
                                       device=x_rgbd.device)))
        loss_consistency = total_variation_loss(gates)

        # ----- weights (Optuna will now tune these) -----------------
        λ_router      = kwargs.get('lambda_router',      0.1)
        λ_balance     = kwargs.get('lambda_balance',     0.01)
        λ_consistency = kwargs.get('lambda_consistency', 0.01)
        λ_entropy     = kwargs.get('lambda_entropy',     0.001)
        entropy_wt    = max(0.0, λ_entropy * (1.0 - epoch / 30.0))

        total_loss = (loss_main +
                      λ_router      * loss_router +
                      λ_balance     * loss_balance +
                      entropy_wt    * loss_entropy +
                      λ_consistency * loss_consistency)

        return {
            'loss': total_loss,
            'pred': {'pos': pred_pos, 'cos': pred_cos, 'sin': pred_sin, 'width': pred_w},
            'losses': {'main': loss_main.item(),
                       'router': loss_router.item(),
                       'balance': loss_balance.item(),
                       'entropy': loss_entropy.item(),
                       'consistency': loss_consistency.item()},
            'metrics': {'expert_usage': usage.detach().cpu(),
                        # GPT's version was missing these two, add them back:
                        'routing_combination': self.routing_combination.detach().cpu(), 
                        'gate_entropy': gate_entropy.detach().cpu()}
        }


    def set_training_step(self, step):
        self.training_step = step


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

def smoke_test_ensemble(model, adapted_experts, device='cuda'):
    """
    UPDATED smoke test specifically for the IOE_SOTA_Ensemble model.
    """
    logger.info("🚀 Running Smoke Test for IOE_SOTA_Ensemble 🚀")
    model.to(device).eval()
    
    # Get channel dimensions from the model's projection layers
    try:
        gr_ch = model.project_gr[0].in_channels
        gg_ch = model.project_gg[0].in_channels
        gp_ch = model.project_gp[0].in_channels
        # CORRECTED: Use the correct attribute name for the number of experts
        num_experts = model.num_experts 
    except AttributeError as e:
        logger.error(f"Smoke test failed: The model is missing an expected attribute. Error: {e}")
        raise

    # Create a dummy feature dictionary
    dummy_feats = {
        'gr': torch.randn(2, gr_ch, 38, 38).to(device), 
        'gg': torch.randn(2, gg_ch, 300, 300).to(device),
        'gp': torch.randn(2, gp_ch, 150, 150).to(device)
    }

    try:
        with torch.no_grad():
            # CORRECTED: Call the forward pass with the correct signature
            pred, logits, gates = model(dummy_feats)

        logger.info(f"✅ Final Prediction Shape: {pred.shape}")
        logger.info(f"✅ Routing Logits Shape: {logits.shape}")
        
        assert pred.shape == (2, 4, 300, 300)
        assert logits.shape[:2] == (2, num_experts)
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
        
        if progress < 0.2: # Early training: Exploration
            return {
                'lambda_router': 0.1,
                'lambda_balance': 0.005,
                'lambda_entropy': 0.02,
                'lambda_consistency': 0.005,  # <-- NEW: Start with a low consistency weight
                'tau': 2.0,
                'use_hard_routing': True
            }
        elif progress < 0.7: # Mid training: Start enforcing
            return {
                'lambda_router': 0.1,
                'lambda_balance': 0.01,
                'lambda_entropy': 0.005,
                'lambda_consistency': 0.01,   # <-- NEW: Increase consistency weight
                'tau': 1.0,
                'use_hard_routing': True
            }
        else: # Late training: Exploitation
            return {
                'lambda_router': 0.1,
                'lambda_balance': 0.02,
                'lambda_entropy': 0.0,
                'lambda_consistency': 0.02,   # <-- NEW: Strong consistency for clean gates
                'tau': 0.5,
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



# import os
# import logging
# from tqdm import tqdm
# import torch
# import torch.nn as nn
# import torch.nn.functional as F

# logger = logging.getLogger(__name__)
# logging.basicConfig(level=logging.INFO, format='%(asctime)s  %(levelname)s  %(message)s')
# # --------------------------------------------------------------------------
# # 1. HELPER MODULES: The SOTA Building Blocks
# # --------------------------------------------------------------------------
# class ExpertAdapter(nn.Module):
#     """
#     Wraps an expert model to extract intermediate features using hooks.
#     This is non-invasive and doesn't require modifying the expert's code.
#     """
#     def __init__(self, base_model, feature_layer_name):
#         super().__init__()
#         self.base_model = base_model
#         for param in self.base_model.parameters():
#             param.requires_grad = False
            
#         self.features = None
#         try:
#             feature_layer = dict(self.base_model.named_modules())[feature_layer_name]
#             feature_layer.register_forward_hook(self._hook)
#         except KeyError:
#             raise KeyError(f"Layer '{feature_layer_name}' not found in model. Available layers: {list(dict(self.base_model.named_modules()).keys())}")

#     def _hook(self, module, input, output):
#         self.features = output

#     def forward(self, x):
#         return self.base_model(x)

#     @torch.no_grad()
#     def get_features(self, x):
#         self.base_model.eval()
#         _ = self.base_model(x)
#         return self.features
    

# class AddCoords(nn.Module):
#     """
#     Adds a 2-channel layer of normalized (x, y) coordinates to the input tensor.
#     This provides the model with explicit positional awareness.
#     """
#     def __init__(self, with_r=False):
#         super().__init__()
#         self.with_r = with_r

#     def forward(self, x):
#         B, _, H, W = x.shape
#         xx_channel = (torch.linspace(-1, 1, W, device=x.device)
#                        .view(1, 1, 1, W)         # [1,1,1,W]
#                        .expand(B, 1, H, W))      # [B,1,H,W]
#         yy_channel = (torch.linspace(-1, 1, H, device=x.device)
#                        .view(1, 1, H, 1)         # [1,1,H,1]
#                        .expand(B, 1, H, W))      # [B,1,H,W]
#         ret = torch.cat([x, xx_channel, yy_channel], dim=1)
        
#         if self.with_r:
#             rr = torch.sqrt(torch.pow(xx_channel, 2) + torch.pow(yy_channel, 2))
#             ret = torch.cat([ret, rr], dim=1)
            
#         return ret

# class CBAM(nn.Module):
#     """Convolutional Block Attention Module (CBAM)."""
#     def __init__(self, channel, reduction=16, kernel_size=7):
#         super().__init__()
#         # Channel Attention
#         self.avg_pool = nn.AdaptiveAvgPool2d(1)
#         self.max_pool = nn.AdaptiveMaxPool2d(1)
#         self.fc = nn.Sequential(
#             nn.Conv2d(channel, channel // reduction, 1, bias=False),
#             nn.ReLU(),
#             nn.Conv2d(channel // reduction, channel, 1, bias=False)
#         )
#         # Spatial Attention
#         self.conv = nn.Conv2d(2, 1, kernel_size, padding=(kernel_size - 1) // 2, bias=False)
#         self.sigmoid = nn.Sigmoid()

#     def forward(self, x):
#         # Channel attention
#         avg_out = self.fc(self.avg_pool(x))
#         max_out = self.fc(self.max_pool(x))
#         channel_att = self.sigmoid(avg_out + max_out)
#         x_att = x * channel_att
        
#         # Spatial attention
#         avg_out = torch.mean(x_att, dim=1, keepdim=True)
#         max_out, _ = torch.max(x_att, dim=1, keepdim=True)
#         spatial_att = self.sigmoid(self.conv(torch.cat([avg_out, max_out], dim=1)))
#         x_out = x_att * spatial_att
#         return x_out

# class ResCbamBlock(nn.Module):
#     """A Residual Block with a CBAM module embedded."""
#     def __init__(self, in_channels, out_channels):
#         super().__init__()
#         self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False)
#         self.bn1 = nn.BatchNorm2d(out_channels)
#         self.relu = nn.ReLU(inplace=True)
#         self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
#         self.bn2 = nn.BatchNorm2d(out_channels)
#         self.cbam = CBAM(out_channels)
        
#         # Shortcut connection to handle differing channel sizes
#         self.shortcut = nn.Sequential()
#         if in_channels != out_channels:
#             self.shortcut = nn.Sequential(
#                 nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
#                 nn.BatchNorm2d(out_channels)
#             )

#     def forward(self, x):
#         identity = self.shortcut(x)
#         out = self.relu(self.bn1(self.conv1(x)))
#         out = self.bn2(self.conv2(out))
#         out = self.cbam(out)  # Apply attention
#         out += identity        # Add residual connection
#         return self.relu(out)

# def total_variation_loss(img, weight=1.0):
#     """Computes the Total Variation Loss for a batch of images."""
#     bs_img, c_img, h_img, w_img = img.size()
#     tv_h = torch.pow(img[:, :, 1:, :] - img[:, :, :-1, :], 2).sum()
#     tv_w = torch.pow(img[:, :, :, 1:] - img[:, :, :, :-1], 2).sum()
#     return weight * (tv_h + tv_w) / (bs_img * c_img * h_img * w_img)


# # --------------------------------------------------------------------------
# # 2. THE MAIN MODEL: IOE_SOTA_Ensemble
# # --------------------------------------------------------------------------

# class SAGE_Net(nn.Module):
#     """
#     IOE ensemble with a curriculum-driven router:
#       • τ anneals    3.0  ➜  0.3   across the whole run
#       • blend factor 0.7  ➜  1.0   (global ≫ local as training matures)
#     """
#     def __init__(self,
#                  gr_ch: int = 128,
#                  gg_ch: int = 8,
#                  gp_ch: int = 32,
#                  unified_channels: int = 64,
#                  num_experts: int = 3,
#                  use_hard_routing: bool = True,
#                  router_hidden_dim: int = 128,
#                  total_training_steps: int = 1
#                  ):
#         super().__init__()

#         # ---------- 1.  router-curriculum bookkeeping ---------------------------
#         self.num_experts       = num_experts
#         self.use_hard_routing  = use_hard_routing
#         self.init_tau          = 3.0        # starting temperature
#         self.tau_floor         = 0.3        # minimum temperature
#         self.tau_total_steps   = 1          # (trainer will overwrite once)
#         self.training_step     = 0          # updated every batch
#         self.training_step     = 0 

#         # ---------- 2.  projections --------------------------------------------
#         groups = min(32, unified_channels // 2 if unified_channels > 1 else 1)
#         self.project_gr = nn.Sequential(nn.Conv2d(gr_ch, unified_channels, 1),
#                                         nn.GroupNorm(groups, unified_channels),
#                                         nn.ReLU())
#         self.project_gg = nn.Sequential(nn.Conv2d(gg_ch, unified_channels, 1),
#                                         nn.GroupNorm(groups, unified_channels),
#                                         nn.ReLU())
#         self.project_gp = nn.Sequential(nn.Conv2d(gp_ch, unified_channels, 1),
#                                         nn.GroupNorm(groups, unified_channels),
#                                         nn.ReLU())

#         # ---------- 3.  router --------------------------------------------------
#         self.add_coords = AddCoords()            # positional encoding
#         router_in_ch    = unified_channels * num_experts + 2
#         self.router_core = nn.Sequential(
#             ResCbamBlock(router_in_ch, router_hidden_dim),
#             ResCbamBlock(router_hidden_dim, router_hidden_dim)
#         )

#         self.global_router = nn.Sequential(
#             nn.AdaptiveAvgPool2d(1),
#             nn.Conv2d(router_hidden_dim, router_hidden_dim // 2, 1), nn.ReLU(),
#             nn.Conv2d(router_hidden_dim // 2, num_experts, 1)
#         )
#         self.local_router  = nn.Conv2d(router_hidden_dim, num_experts, 1)

#         # kept only so your logging code doesn’t crash
#         self.routing_combination = nn.Parameter(torch.tensor([0.3, 0.7]))

#         # ---------- 4.  prediction head ----------------------------------------
#         self.prediction_head = nn.Sequential(
#             nn.Conv2d(unified_channels, unified_channels, 3, padding=1),
#             nn.BatchNorm2d(unified_channels), nn.ReLU(),
#             nn.Conv2d(unified_channels, unified_channels, 3, padding=1),
#             nn.BatchNorm2d(unified_channels), nn.ReLU(),
#             nn.Conv2d(unified_channels, 4, 1),
#             nn.Upsample(size=(300, 300), mode='bilinear', align_corners=False)
#         )

#     # ---------------------------------------------------------------- set-ters
#     def set_total_steps(self, n_steps: int):
#         """Call **once** (after DataLoader is built) so the router knows
#         how long the τ / blend schedule should last."""
#         self.tau_total_steps = max(1, n_steps)

#     def set_training_step(self, step: int):
#         """Call every batch (you already do this in your training loop)."""
#         self.training_step = step

#     # ---------------------------------------------------------------- forward
#     def forward(self, expert_features: dict):
#         # 1. project every expert into the shared space
#         f_gr = self.project_gr(expert_features['gr'])
#         f_gg = self.project_gg(expert_features['gg'])
#         f_gp = self.project_gp(expert_features['gp'])

#         tgt_sz        = f_gr.shape[2:]
#         f_gg          = F.interpolate(f_gg, size=tgt_sz, mode='bilinear',
#                                       align_corners=False)
#         f_gp          = F.interpolate(f_gp, size=tgt_sz, mode='bilinear',
#                                       align_corners=False)

#         # 2. router input (+ coords)
#         router_in = torch.cat([f_gr, f_gg, f_gp], dim=1)
#         router_in = self.add_coords(router_in)
#         r_feat    = self.router_core(router_in)

#         # ---------- NEW curriculum-driven routing ------------------------------
#         g_logits = self.global_router(r_feat)           # [B,E,1,1]
#         l_logits = self.local_router(r_feat)            # [B,E,H,W]

#         progress = self.training_step / max(1, self.tau_total_steps)    # 0→1
#         blend    = 0.7 + 0.3 * progress                                 # 0.7→1.0
#         routing_logits = blend * g_logits.expand_as(l_logits) + \
#                          (1.0 - blend) * l_logits

#         tau = max(self.tau_floor, self.init_tau * (1.0 - progress))     # 3→0.3

#         if self.use_hard_routing and self.training:
#             gates = F.gumbel_softmax(routing_logits, tau=tau,
#                                      dim=1, hard=True)
#         else:  # evaluation or soft mode
#             gates = F.softmax(routing_logits / tau, dim=1)

#         # 3. residual gated fusion (same as before)
#         stack = torch.stack([f_gr, f_gg, f_gp], dim=1)          # [B,E,C,H,W]
#         fused = f_gr + (gates.unsqueeze(2) * stack).sum(dim=1)  # GR as base

#         # 4. predict
#         pred = self.prediction_head(fused)
#         return pred, routing_logits, gates

#     def compute_loss(self, x_rgbd, y_true, adapted_experts, expert_features_dict, epoch=0, **kwargs):
#         # 1. Get model outputs
#         final_prediction, routing_logits, gates = self.forward(expert_features_dict)
#         gt_pos,  gt_cos,  gt_sin,  gt_w   = y_true
#         pred_pos, pred_cos, pred_sin, pred_w = final_prediction.split(1, dim=1)

#         # ── 1. “GIoU-aware” pixel losses ────────────────────────────
#         mask      = (gt_pos > 0).float()                   # graspable px
#         mask_sum  = mask.sum().clamp(min=1.0)

#         # 1-a  Quality / position  (L1)
#         loss_pos  = (pred_pos - gt_pos).abs().mul(mask).sum() / mask_sum

#         # 1-b  Angle  (cosine distance)
#         pred_vec  = F.normalize(torch.cat([pred_cos, pred_sin], 1), dim=1)
#         gt_vec    = F.normalize(torch.cat([gt_cos,  gt_sin ], 1), dim=1)
#         cos_sim   = (pred_vec * gt_vec).sum(1, keepdim=True)          # [B,1,H,W]
#         loss_ang  = (1.0 - cos_sim).mul(mask).sum() / mask_sum

#         # 1-c  Width  (log-L1 + clamp)
#         w_pred    = torch.clamp(pred_w,  1.0, 150.0)
#         w_true    = torch.clamp(gt_w,    1.0, 150.0)
#         loss_w    = (torch.log(w_pred) - torch.log(w_true)).abs().mul(mask).sum() / mask_sum

#         loss_main = loss_pos + loss_ang + loss_w       
#         # --- Main Task Loss ---
#         gt_map = torch.cat(y_true, dim=1)
#         pixel_l1_loss = loss_pos + loss_ang + loss_w
#         mse_loss      = F.mse_loss(final_prediction, torch.cat(y_true, 1))
#         loss_main     = pixel_l1_loss + mse_loss

#         # --- Top-k Soft Oracle ---
#         k_init = kwargs.get('k_percent_oracle', 0.05)
#         total_epochs  = kwargs.get('total_epochs', 50)
#         current_epoch = epoch 
#         progress = current_epoch / max(1, total_epochs - 1)
#         k_percent = k_init + (1.0 - k_init) * progress
#         eps = 1.0 / (y_true[0].shape[-1] * y_true[0].shape[-2])
#         k_percent = max(min(k_percent, 1.0), eps)
#         with torch.no_grad():
#             gt_map = torch.cat(y_true, dim=1)
#             preds  = [torch.cat(list(e(x_rgbd).values()), 1)
#                       if isinstance(e(x_rgbd), dict) else torch.cat(e(x_rgbd), 1)
#                       for e in adapted_experts.values()]
#             expert_pred   = torch.stack(preds, 1)                       # [B,E,4,H,W]
#             per_err       = ((expert_pred - gt_map.unsqueeze(1))**2).mean(2)
#             B, _, H, W    = gt_pos.shape
#             K             = int(k_percent * H * W)
#             target        = torch.full((B, H, W), -100, device=x_rgbd.device).long()
#             for b in range(B):
#                 idx       = torch.topk(gt_pos[b,0].flatten(), K).indices
#                 h, w      = idx // W, idx % W
#                 target[b, h, w] = per_err[b,:,h,w].argmin(0)

#         target_ds  = F.interpolate(target.unsqueeze(1).float(),
#                                    size=routing_logits.shape[2:], mode='nearest').long().squeeze(1)
#         loss_router = F.cross_entropy(routing_logits, target_ds, ignore_index=-100)



#         # ── 3. Regularisers (same as before) ────────────────────────
#         usage          = gates.mean((0,2,3))
#         bal_strength   = min(1.0, epoch / 20.0)
#         loss_balance   = bal_strength * F.mse_loss(usage,
#                             torch.full_like(usage, 1.0 / self.num_experts))
#         gate_entropy   = -(gates * (gates + 1e-8).log()).sum(1).mean()
#         loss_entropy   = F.mse_loss(gate_entropy,
#                             torch.log(torch.tensor(float(self.num_experts),
#                                        device=x_rgbd.device)))
#         loss_consistency = total_variation_loss(gates)

#         # ----- weights (Optuna will now tune these) -----------------
#         λ_router      = kwargs.get('lambda_router',      0.1)
#         λ_balance     = kwargs.get('lambda_balance',     0.01)
#         λ_consistency = kwargs.get('lambda_consistency', 0.01)
#         λ_entropy     = kwargs.get('lambda_entropy',     0.001)
#         entropy_wt    = max(0.0, λ_entropy * (1.0 - epoch / 30.0))

#         total_loss = (loss_main +
#                       λ_router      * loss_router +
#                       λ_balance     * loss_balance +
#                       entropy_wt    * loss_entropy +
#                       λ_consistency * loss_consistency)

#         return {
#             'loss': total_loss,
#             'pred': {'pos': pred_pos, 'cos': pred_cos, 'sin': pred_sin, 'width': pred_w},
#             'losses': {'main': loss_main.item(),
#                        'router': loss_router.item(),
#                        'balance': loss_balance.item(),
#                        'entropy': loss_entropy.item(),
#                        'consistency': loss_consistency.item()},
#             'metrics': {'expert_usage': usage.detach().cpu(),
#                         # GPT's version was missing these two, add them back:
#                         'routing_combination': self.routing_combination.detach().cpu(), 
#                         'gate_entropy': gate_entropy.detach().cpu()}
#         }



# def verify_expert_shapes(adapted_experts, sample_input):
#     """
#     Verifies expert feature shapes and returns detected channel counts.
#     (This function is unchanged but remains essential).
#     """
#     logger.info("=== Verifying Expert Feature Shapes ===")
#     detected_channels = {}
#     for name, expert in adapted_experts.items():
#         try:
#             features = expert.get_features(sample_input)
#             detected_channels[name] = features.shape[1]
#             logger.info(f"✅ {name.upper()}: Features shape = {features.shape}")
#         except Exception as e:
#             logger.error(f"❌ ERROR getting features from {name.upper()}: {e}")
#             raise
#     logger.info("======================================")
#     return detected_channels

# def smoke_test_ensemble(model, adapted_experts, device='cuda'):
#     """
#     UPDATED smoke test specifically for the IOE_SOTA_Ensemble model.
#     """
#     logger.info("🚀 Running Smoke Test for IOE_SOTA_Ensemble 🚀")
#     model.to(device).eval()
    
#     # Get channel dimensions from the model's projection layers
#     try:
#         gr_ch = model.project_gr[0].in_channels
#         gg_ch = model.project_gg[0].in_channels
#         gp_ch = model.project_gp[0].in_channels
#         # CORRECTED: Use the correct attribute name for the number of experts
#         num_experts = model.num_experts 
#     except AttributeError as e:
#         logger.error(f"Smoke test failed: The model is missing an expected attribute. Error: {e}")
#         raise

#     # Create a dummy feature dictionary
#     dummy_feats = {
#         'gr': torch.randn(2, gr_ch, 38, 38).to(device), 
#         'gg': torch.randn(2, gg_ch, 300, 300).to(device),
#         'gp': torch.randn(2, gp_ch, 150, 150).to(device)
#     }

#     try:
#         with torch.no_grad():
#             # CORRECTED: Call the forward pass with the correct signature
#             pred, logits, gates = model(dummy_feats)

#         logger.info(f"✅ Final Prediction Shape: {pred.shape}")
#         logger.info(f"✅ Routing Logits Shape: {logits.shape}")
        
#         assert pred.shape == (2, 4, 300, 300)
#         assert logits.shape[:2] == (2, num_experts)
#         logger.info("🎉 SMOKE TEST PASSED SUCCESSFULLY! 🎉")
        
#     except Exception as e:
#         logger.error(f"❌ SMOKE TEST FAILED: {e}", exc_info=True)
#         raise


# class EnsembleTrainingScheduler:
#     """Manages a training curriculum for loss weights and hyperparameters."""
#     def __init__(self, total_epochs):
#         self.total_epochs = total_epochs

#     def get_hyperparams(self, epoch):
#         """Returns a dict of hyperparameters for the current epoch."""
#         progress = epoch / self.total_epochs
        
#         if progress < 0.2: # Early training: Exploration
#             return {
#                 'lambda_router': 0.1,
#                 'lambda_balance': 0.005,
#                 'lambda_entropy': 0.02,
#                 'lambda_consistency': 0.005,  # <-- NEW: Start with a low consistency weight
#                 'tau': 2.0,
#                 'use_hard_routing': True
#             }
#         elif progress < 0.7: # Mid training: Start enforcing
#             return {
#                 'lambda_router': 0.1,
#                 'lambda_balance': 0.01,
#                 'lambda_entropy': 0.005,
#                 'lambda_consistency': 0.01,   # <-- NEW: Increase consistency weight
#                 'tau': 1.0,
#                 'use_hard_routing': True
#             }
#         else: # Late training: Exploitation
#             return {
#                 'lambda_router': 0.1,
#                 'lambda_balance': 0.02,
#                 'lambda_entropy': 0.0,
#                 'lambda_consistency': 0.02,   # <-- NEW: Strong consistency for clean gates
#                 'tau': 0.5,
#                 'use_hard_routing': True
#             }

# class FeatureCacher:
#     """
#     Pre-computes and caches expert features to disk to accelerate training.
#     This is a major optimization.
#     """
#     def __init__(self, cache_dir, adapted_experts):
#         self.cache_dir = cache_dir
#         self.adapted_experts = adapted_experts
#         os.makedirs(cache_dir, exist_ok=True)
#         logger.info(f"FeatureCacher initialized. Cache directory: {self.cache_dir}")

#     def cache_features_for_dataset(self, dataset, device, batch_size=32):
#         logger.info(f"Starting to cache features for {len(dataset)} samples...")
#         # Use a simple dataloader for caching
#         dataloader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=4)
        
#         for batch in tqdm(dataloader, desc="Caching Expert Features"):
#             # Assumes dataset returns (x, y, index, ...)
#             x, y, idx, *_ = batch
#             x = x.to(device)
            
#             with torch.no_grad():
#                 for name, expert in self.adapted_experts.items():
#                     # Get features for the whole batch
#                     features = expert.get_features(x).cpu() # Move to CPU before saving
#                     # Save features for each sample in the batch individually
#                     for i in range(x.shape[0]):
#                         sample_idx = idx[i].item()
#                         cache_path = os.path.join(self.cache_dir, f"{name}_feat_{sample_idx}.pt")
#                         if not os.path.exists(cache_path):
#                              torch.save(features[i], cache_path)
#         logger.info(f"✅ Caching complete for {len(dataset)} samples.")