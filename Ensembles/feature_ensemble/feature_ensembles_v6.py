import torch
import torch.nn as nn
import torch.nn.functional as F
import logging

logger = logging.getLogger(__name__)

# Helper classes (ExpertAdapter is unchanged and correct)
import torch
import torch.nn as nn
import logging

logger = logging.getLogger(__name__)

class ExpertAdapter(nn.Module):
    def __init__(self, base_model, feature_layer_name):
        super().__init__()
        self.base_model = base_model
        self.base_model.eval()
        for p in self.base_model.parameters():
            p.requires_grad = False

        self._features = None 

        try:
            layer_to_hook = dict(self.base_model.named_modules())[feature_layer_name]
        except KeyError:
            raise KeyError(f"Layer '{feature_layer_name}' not found in model.")

        temp_features = None
        def _grab_shape_hook(_, __, out): nonlocal temp_features; temp_features = out
        
        handle = layer_to_hook.register_forward_hook(_grab_shape_hook)
        with torch.no_grad():
            input_channels = getattr(self.base_model, 'input_channels', 4)
            dummy_input = torch.zeros(1, input_channels, 8, 8, device=next(self.base_model.parameters()).device)
            self.base_model(dummy_input)
        handle.remove()

        if temp_features is None:
            raise RuntimeError(f"Dummy forward pass failed for '{feature_layer_name}'")
        
        num_channels = temp_features.shape[1]
        
        self.norm = nn.BatchNorm2d(num_channels, affine=False)
        layer_to_hook.register_forward_hook(self._hook)
        
        logger.info(f"✅ ExpertAdapter for '{feature_layer_name}' set up to normalize {num_channels} channels.")

    def _hook(self, _, __, output):
        self._features = output

    def get_features(self, x):
        # Override the model's training mode for this call to update BN stats
        is_training = self.training
        self.train() # Put adapter (and its BN layer) in train mode
        
        with torch.no_grad():
            _ = self.base_model(x)

        # Restore original training mode
        self.train(is_training)

        if self._features is None:
            raise RuntimeError("Forward pass did not capture features.")

        normalized_features = self.norm(self._features)
        self._features = None 
        return normalized_features

    def get_pred_map(self, x):
        with torch.no_grad():
            pred = self.base_model(x)
            if isinstance(pred, dict):
                return torch.cat([pred[k] for k in ('pos', 'cos', 'sin', 'width')], 1)
            return torch.cat(pred, 1) if isinstance(pred, (list, tuple)) else pred
    
    def train(self, mode=True):
        # Custom train method: sets this module's mode, but KEEPS base_model in eval().
        self.training = mode
        for module in self.children():
            module.train(mode)
        self.base_model.eval()
        return self

    def forward(self, x):
        return self.get_pred_map(x)

# =============================================================================
# UPGRADE #1: The LiteCBAM Module for Feature Refinement
# =============================================================================
class LiteCBAM(nn.Module):
    """A simple and effective Channel & Spatial Attention Block."""
    def __init__(self, channels, r=8):
        super().__init__()
        self.channel_mlp = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels // r, 1, bias=False), nn.ReLU(inplace=True),
            nn.Conv2d(channels // r, channels, 1, bias=False), nn.Sigmoid()
        )
        self.spatial_conv = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False), nn.Sigmoid()
        )
    def forward(self, x):
        x_out = x * self.channel_mlp(x)
        s_attn = self.spatial_conv(torch.cat([x_out.max(1)[0].unsqueeze(1), x_out.mean(1).unsqueeze(1)], dim=1))
        return x_out * s_attn

# =============================================================================
# The Upgraded Ensemble with the single best change
# =============================================================================
class CBAMEnsemble(nn.Module):
    """
    The original dual-path ensemble, upgraded with LiteCBAM for feature
    refinement and a corrected, stable training objective.
    """
    def __init__(self, gr_ch=128, gg_ch=8, gp_ch=32, unified_channels=64, num_experts=3,
             router_hidden_dim=128, **kwargs):
        super().__init__()
        self.num_experts = num_experts
        self.use_hard_routing = False
        self.tau = 1.0
        unified_groups = min(32, unified_channels // 2 if unified_channels > 1 else 1)

        # Projections with Dropout restored
        self.project_gr = nn.Sequential(
            nn.Conv2d(gr_ch, unified_channels, 1), nn.GroupNorm(unified_groups, unified_channels), nn.ReLU(),
            LiteCBAM(unified_channels),
            nn.Dropout2d(p=0.1) # RESTORED
        )
        self.project_gg = nn.Sequential(
            nn.Conv2d(gg_ch, unified_channels, 1), nn.GroupNorm(unified_groups, unified_channels), nn.ReLU(),
            LiteCBAM(unified_channels),
            nn.Dropout2d(p=0.1) # RESTORED
        )
        self.project_gp = nn.Sequential(
            nn.Conv2d(gp_ch, unified_channels, 1), nn.GroupNorm(unified_groups, unified_channels), nn.ReLU(),
            LiteCBAM(unified_channels),
            nn.Dropout2d(p=0.1) # RESTORED    
        )

        # ADD LEARNABLE SCALE VECTORS
        self.scale_gr = nn.Parameter(torch.ones(unified_channels))
        self.scale_gg = nn.Parameter(torch.ones(unified_channels))
        self.scale_gp = nn.Parameter(torch.ones(unified_channels))
        
        self.router_feature_processor = nn.Sequential(
            nn.Conv2d(unified_channels * num_experts, router_hidden_dim, 3, padding=1),
            nn.BatchNorm2d(router_hidden_dim), nn.ReLU(),
            nn.Conv2d(router_hidden_dim, router_hidden_dim, 3, padding=1),
            nn.BatchNorm2d(router_hidden_dim), nn.ReLU()
        )
        self.global_router = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(router_hidden_dim, num_experts, 1))
        self.local_router = nn.Conv2d(router_hidden_dim, num_experts, 1)
        self.prediction_head = nn.Sequential(
            nn.Conv2d(unified_channels, unified_channels, 3, padding=1),
            nn.BatchNorm2d(unified_channels), nn.ReLU(),
            nn.Conv2d(unified_channels, 4, 1),
            nn.Upsample(size=(300, 300), mode='bilinear', align_corners=False)
        )
        self.routing_combination = nn.Parameter(torch.tensor([0.2, 0.8]))
        self._print_parameter_info()

    def _print_parameter_info(self):
        """Print trainable parameter information."""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        print("\n--- [CBAMEnsemble] Parameter Info ---")
        print(f"  - Total parameters: {total_params:,}")
        print(f"  - Trainable parameters: {trainable_params:,}")
        print(f"  - Trainable percentage: {100 * trainable_params / total_params:.2f}%")
        
        # Break down by component
        router_params = sum(p.numel() for m in [self.router_feature_processor, self.global_router, self.local_router] for p in m.parameters())
        proj_params = sum(p.numel() for m in [self.project_gr, self.project_gg, self.project_gp] for p in m.parameters())
        head_params = sum(p.numel() for p in self.prediction_head.parameters())
        
        print(f"  - Router components: {router_params:,}")
        print(f"  - Projections: {proj_params:,}")
        print(f"  - Prediction head: {head_params:,}")
        print(f"  - Architecture: CBAMEnsemble")
        print("----------------------------------------------------\n")

    def forward(self, expert_features_dict):
        f_gr_proj = self.project_gr(expert_features_dict['gr'])
        f_gg_proj = self.project_gg(expert_features_dict['gg'])
        f_gp_proj = self.project_gp(expert_features_dict['gp'])
        
        # APPLY LEARNABLE SCALES
        f_gr = f_gr_proj * self.scale_gr.view(1, -1, 1, 1)
        f_gg = f_gg_proj * self.scale_gg.view(1, -1, 1, 1)
        f_gp = f_gp_proj * self.scale_gp.view(1, -1, 1, 1)

        target_size = f_gr.shape[2:]
        f_gg = F.interpolate(f_gg, size=target_size, mode='bilinear', align_corners=False)
        f_gp = F.interpolate(f_gp, size=target_size, mode='bilinear', align_corners=False)
        
        router_input = torch.cat([f_gr, f_gg, f_gp], dim=1)
        router_features = self.router_feature_processor(router_input)
        
        global_logits = self.global_router(router_features).expand(-1, -1, *router_features.shape[2:])
        local_logits = self.local_router(router_features)
        
        routing_weights = F.softmax(self.routing_combination, dim=0)
        routing_logits = routing_weights[0] * global_logits + routing_weights[1] * local_logits
        
        # current_tau = max(0.7, 1.5 * (0.95 ** (self.training_step // 1000))) if self.training else self.tau
        current_tau = self.tau
        if self.use_hard_routing and self.training:
            gates = F.gumbel_softmax(routing_logits.float(), tau=current_tau, dim=1, hard=True).to(routing_logits.dtype)
        else:
            gates = F.softmax(routing_logits / current_tau, dim=1)
        
        stacked_features = torch.stack([f_gr, f_gg, f_gp], dim=1)
        fused_features = (gates.unsqueeze(2) * stacked_features).sum(dim=1)
        final_prediction = self.prediction_head(fused_features)

        return final_prediction, routing_logits, gates

    # # In your CBAMEnsemble class
    # def compute_loss(self, x_rgbd, y_true, adapted_experts, epoch=0, total_epochs=50, 
    #             lambda_oracle=0.25, lambda_balance=0.3):
    #     with torch.no_grad():
    #         expert_features_dict = {name: expert.get_features(x_rgbd) for name, expert in adapted_experts.items()}
        
    #     final_prediction, routing_logits, gates = self.forward(expert_features_dict)
    #     gt_map = torch.cat(y_true, dim=1)
    #     loss_main = F.mse_loss(final_prediction, gt_map)

    #     # =================== THE DEFINITIVE FIX ===================
    #     # This combines the precise math from GPT with the tuning advice from Google/Claude.

    #     with torch.no_grad():
    #         expert_preds_list = [expert.get_pred_map(x_rgbd) for expert in adapted_experts.values()]
    #         expert_preds = torch.stack(expert_preds_list, dim=1)
    #         per_image_error = ((expert_preds - gt_map.unsqueeze(1))**2).mean(dim=[2, 3, 4])

    #     # 1. SOFTEN THE ORACLE TARGET (Advice from all)
    #     # A higher temperature makes the target distribution less sharp, which helps when
    #     # one expert is significantly better than the others.
    #     oracle_temp = 0.2  # Start with a moderate value. 0.1 was too sharp, 0.5 might be too soft.
    #     soft_oracle_targets = F.softmax(-per_image_error / oracle_temp, dim=1)

    #     # 2. CALCULATE ORACLE LOSS AT THE IMAGE LEVEL (The key fix from GPT)
    #     # This directly solves the ~90,000x loss scaling problem.
    #     image_level_routing_logits = routing_logits.mean(dim=[2, 3]) # Aggregate router output
    #     router_log_probs = F.log_softmax(image_level_routing_logits / self.tau, dim=1)
    #     loss_oracle = F.kl_div(router_log_probs, soft_oracle_targets, reduction='batchmean')

    #     # 3. CALCULATE LOAD BALANCING LOSS (Unchanged)
    #     # This loss operates on the spatial gates, which is correct.
    #     usage = gates.mean(dim=[0, 2, 3])
    #     target_usage = torch.full_like(usage, 1.0 / self.num_experts)
    #     loss_kl_balance = F.kl_div((usage + 1e-8).log(), target_usage, reduction='batchmean')
        
    #     # 4. SET SANE LAMBDA WEIGHTS (Now that scaling is fixed)
    #     # We can use stronger, more intuitive weights because the loss terms are on a similar scale.
    #     lambda_oracle = 0.5
    #     lambda_balance = 0.05

    #     total_loss = loss_main + lambda_oracle * loss_oracle + lambda_balance * loss_kl_balance
        
    #     # ==========================================================

    #     # 5. UPDATE AND ADD DIAGNOSTIC METRICS
    #     with torch.no_grad():
    #         router_hit_rate = (gates.argmax(dim=1) == per_image_error.argmin(dim=1).view(-1, 1, 1)).float().mean().item()
    #         routing_entropy = -(usage * (usage + 1e-8).log()).sum().item()
            
    #         # This metric is now correctly scaled and interpretable
    #         loss_ratio = (lambda_oracle * loss_oracle.item() + lambda_balance * loss_kl_balance.item()) / (loss_main.item() + 1e-8)
            
    #         # Keep the hard oracle distribution for diagnosis
    #         true_oracle_dist_hard = per_image_error.argmin(dim=1).bincount(minlength=self.num_experts).float() / per_image_error.shape[0]
            
    #         # Add the mean of the soft targets to see what the loss function sees
    #         soft_oracle_mean = soft_oracle_targets.mean(dim=0)

    #     return {
    #         'loss': total_loss,
    #         'pred': {'pos': final_prediction[:,0:1], 'cos': final_prediction[:,1:2], 'sin': final_prediction[:,2:3], 'width': final_prediction[:,3:4]},
    #         'losses': {'main': loss_main.item(), 'oracle_w': (lambda_oracle*loss_oracle).item(), 'balance_w': (lambda_balance*loss_kl_balance).item()},
    #         'metrics': {
    #             'expert_usage': usage.detach().cpu(), 
    #             'gate_confidence': gates.max(dim=1)[0].mean().item(),
    #             'router_hit_rate': router_hit_rate,
    #             'routing_entropy': routing_entropy,
    #             'routing_weights_global': F.softmax(self.routing_combination, dim=0)[0].item(),
    #             'routing_weights_local': F.softmax(self.routing_combination, dim=0)[1].item(),
    #             'loss_ratio_oracle_div_main': loss_ratio,
    #             'true_oracle_dist_hard': true_oracle_dist_hard.detach().cpu(),
    #             'soft_oracle_mean': soft_oracle_mean.detach().cpu()
    #         }
    #     }

    def compute_loss(self, x_rgbd, y_true, adapted_experts, epoch=0, total_epochs=50):
        # --- 1. HYPERPARAMETERS & TARGETS ---
        # The balancing loss can have a fixed, small weight.
        lambda_balance = 0.05 
        # The balancing target remains your desired non-uniform distribution.
        target_usage = torch.tensor([0.50, 0.30, 0.20], device=x_rgbd.device)

        # --- 2. DYNAMIC LAMBDA FOR ORACLE LOSS (THE KICK-START FIX) ---
        # Get the oracle weight for the current epoch from our new scheduler.
        lambda_oracle = self._get_lambda_oracle(epoch, total_epochs)
        
        # --- 3. GET EXPERT FEATURES & PREDICTIONS (This part is correct) ---
        with torch.no_grad():
            expert_features_dict = {name: expert.get_features(x_rgbd) for name, expert in adapted_experts.items()}
            expert_preds_list = [expert.get_pred_map(x_rgbd) for expert in adapted_experts.values()]

        # --- 4. FORWARD PASS & MAIN TASK LOSS (This part is correct) ---
        final_prediction, routing_logits, gates = self.forward(expert_features_dict)
        gt_map = torch.cat(y_true, dim=1)
        loss_main = F.mse_loss(final_prediction, gt_map)

        # --- 5. STABLE IMAGE-LEVEL ORACLE LOSS (This part is correct) ---
        with torch.no_grad():
            expert_preds = torch.stack(expert_preds_list, dim=1)
            per_image_error = ((expert_preds - gt_map.unsqueeze(1))**2).mean(dim=[2, 3, 4])
            best_expert_idx = per_image_error.argmin(dim=1)
        
        image_level_routing_logits = routing_logits.mean(dim=[2, 3])
        loss_oracle = F.cross_entropy(image_level_routing_logits, best_expert_idx)

        # --- 6. KL-DIVERGENCE LOAD BALANCING LOSS (This part is correct) ---
        usage = gates.mean(dim=[0, 2, 3])
        loss_kl_balance = F.kl_div((usage + 1e-8).log(), target_usage, reduction='batchmean')
        
        # --- 7. COMBINE ALL LOSSES ---
        total_loss = loss_main + lambda_oracle * loss_oracle + lambda_balance * loss_kl_balance

        # --- 8. DIAGNOSTICS ---
        with torch.no_grad():
            true_oracle_dist = best_expert_idx.bincount(minlength=self.num_experts).float() / best_expert_idx.shape[0]
            aux_loss_ratio = (lambda_oracle * loss_oracle.item() + lambda_balance * loss_kl_balance.item()) / (loss_main.item() + 1e-8)
            gate_entropy_metric = (-(usage * (usage + 1e-8).log()).sum()).item()

        return {
            'loss': total_loss,
            'pred': {'pos': final_prediction[:,0:1], 'cos': final_prediction[:,1:2], 'sin': final_prediction[:,2:3], 'width': final_prediction[:,3:4]},
            'losses': {'main': loss_main.item(), 'oracle_w': (lambda_oracle * loss_oracle).item(), 'balance_w': (lambda_balance * loss_kl_balance).item()},
            'metrics': {
                'expert_usage_gates': usage.detach().cpu(),
                'true_oracle_dist': true_oracle_dist.detach().cpu(),
                'aux_loss_ratio': aux_loss_ratio,
                'gate_entropy': gate_entropy_metric,
                'lambda_oracle': lambda_oracle, # IMPORTANT: Log the dynamic lambda
                'current_tau': self.tau,
            }
        }

    def _get_lambda_oracle(self, epoch, total_epochs, warmup_epochs=2, peak_lambda=1.5, final_lambda=0.15):
        """
        Implements a warm-up and decay schedule for the oracle loss weight.
        - "Shouts" with a high weight at the start to kick-start the router.
        - "Whispers" with a low weight at the end to allow for fine-tuning.
        """
        if epoch < warmup_epochs:
            # Linear warmup from a small value to the peak
            return (peak_lambda / warmup_epochs) * (epoch + 1)
        else:
            # Exponential decay after the warmup phase
            # We calculate progress *after* the warmup is complete
            progress_after_warmup = (epoch - warmup_epochs) / (total_epochs - warmup_epochs + 1e-8)
            # A decay rate of 0.96**20 is ~0.44, providing a nice curve down to the final value.
            return final_lambda + (peak_lambda - final_lambda) * (0.96 ** (progress_after_warmup * 20))

    
    def set_training_step(self, step):
        self.training_step = step



# Training loop integration
def setup_patched_training(model, total_epochs):
    """Helper to manage the training curriculum from the main script."""
    def update_curriculum(epoch):
        # Switch from soft to hard routing after 40% of training
        model.use_hard_routing = epoch > (total_epochs * 0.4)
        # Anneal Gumbel-softmax temperature
        model.tau = max(0.5, 1.5 * (0.95 ** epoch))
    return update_curriculum


# =============================================================================
# FACTORY, CURRICULUM, and SMOKE TEST FUNCTIONS
# =============================================================================
def verify_expert_shapes(adapted_experts, sample_input):
    """
    Verifies that all experts produce feature maps and detects their channel counts.
    This is a critical first step before creating the ensemble model.
    """
    logger.info("\n" + "="*50)
    logger.info("VERIFYING EXPERT FEATURE SHAPES...")
    logger.info("="*50)
    detected_channels = {}
    for name, expert in adapted_experts.items():
        try:
            with torch.no_grad():
                features = expert.get_features(sample_input)
                if features is None:
                    raise ValueError("get_features() returned None.")
                detected_channels[name] = features.shape[1]
                logger.info(f"  ✅ {name.upper()}: OK, Features shape = {features.shape}")
        except Exception as e:
            logger.error(f"  ❌ {name.upper()}: FAILED to get features. Error: {e}", exc_info=True)
            raise
    logger.info("\n✅ All experts provided valid feature maps.")
    logger.info("Detected Channel Counts for Model Initialization:")
    for name, channels in detected_channels.items():
        logger.info(f"  - {name}_ch = {channels}")
    logger.info("="*50 + "\n")
    return detected_channels


def create_ensemble(expert_channels, **kwargs):
    """
    Factory function to instantiate the upgraded ensemble.
    Call this from your main training script's `create_model` function.
    """
    logger.info("Creating instance of Upgraded ImprovedOptimizedEnsemble with LiteCBAM.")
    return CBAMEnsemble(
        gr_ch=expert_channels.get('gr', 128),
        gg_ch=expert_channels.get('gg', 8),
        gp_ch=expert_channels.get('gp', 6),
        **kwargs
    )

# def setup_training_curriculum(model, total_epochs):
#     """
#     Helper to manage the training curriculum from the main script.
#     This version is RELAXED to encourage exploration and prevent early collapse.
#     """
#     logger.info(f"Setting up RELAXED training curriculum for {total_epochs} epochs.")
    
#     def update_for_epoch(epoch):
#         # FIX 1: Disable hard routing for now. It's an advanced feature that can
#         # prevent recovery if the router collapses early. Let it stay soft.
#         model.use_hard_routing = False
        
#         # FIX 2: Anneal the Gumbel-softmax temperature much more slowly.
#         # A higher tau means "softer", more uniform gates, encouraging exploration.
#         # We also set a higher floor (0.8 vs 0.7).
#         new_tau = max(0.8, 1.5 * (0.97 ** epoch))
#         model.tau = new_tau

#         # We can log the changes
#         if epoch == 0:
#             logger.info("Curriculum: Hard routing is DISABLED for this run.")
#         if (epoch + 1) % 5 == 0 or epoch == 0:
#             logger.info(f"Curriculum Epoch {epoch+1}: Tau set to {model.tau:.4f}")
    
#     return update_for_epoch

def setup_training_curriculum(model, total_epochs):
    """
    Manages the training curriculum for tau and hard routing.
    This function is called once before training starts.
    It returns a function that is called at the beginning of each epoch.
    """
    logger.info(f"Setting up training curriculum for {total_epochs} epochs.")
    
    def update_for_epoch(epoch):
        # 1. Anneal the Gumbel-softmax temperature (tau)
        # It starts high (soft, exploratory gates) and decays to be more decisive.
        model.tau = max(0.3, 1.0 * (0.97 ** epoch))
        
        # 2. Switch to hard routing only in the last 40% of training
        # This allows the model to fine-tune with discrete expert choices.
        model.use_hard_routing = epoch >= (0.6 * total_epochs)

        # Log the changes for visibility
        if (epoch + 1) % 5 == 0 or epoch == 0:
            logger.info(f"Curriculum Epoch {epoch+1}: Tau set to {model.tau:.4f}, Hard Routing: {model.use_hard_routing}")
    
    return update_for_epoch

def smoke_test_ensemble(model, adapted_experts, device='cuda'):
    """
    A comprehensive test to run once at startup to ensure the model is valid.
    It checks for shape errors and basic functionality.
    """
    logger.info("\n" + "="*50)
    logger.info("🚀 RUNNING SMOKE TEST FOR UPGRADED ENSEMBLE...")
    logger.info("="*50)
    
    try:
        model.train() # Set to train mode for the test
        dummy_input = torch.randn(2, 4, 300, 300).to(device)
        dummy_truth = [torch.rand(2, 1, 300, 300).to(device) for _ in range(4)]
        
        logger.info("Step 1: Testing full compute_loss forward/backward pass...")
        
        # Test one forward/backward pass
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
        optimizer.zero_grad()
        
        loss_dict = model.compute_loss(
            x_rgbd=dummy_input, 
            y_true=dummy_truth, 
            adapted_experts=adapted_experts, 
            epoch=1, 
            total_epochs=20
        )
        loss = loss_dict['loss']
        
        if not torch.isfinite(loss):
             raise ValueError("Loss is not finite (NaN or Inf).")

        loss.backward()
        optimizer.step()
        logger.info(f"✅ Loss computed and backward pass successful. Initial loss: {loss.item():.4f}")

        logger.info("Step 2: Testing model evaluation mode...")
        model.eval()
        with torch.no_grad():
            loss_dict_eval = model.compute_loss(dummy_input, dummy_truth, adapted_experts, epoch=1, total_epochs=20)
            logger.info(f"✅ Eval mode pass successful. Initial loss: {loss_dict_eval['loss']:.4f}")

        logger.info("✅ All checks passed.")
        logger.info("="*50)
        logger.info("SMOKE TEST PASSED SUCCESSFULLY!")
        logger.info("="*50 + "\n")
        return True

    except Exception as e:
        logger.error("❌❌❌ SMOKE TEST FAILED! ❌❌❌")
        logger.error(f"Error during smoke test: {e}", exc_info=True)
        raise e