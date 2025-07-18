import torch
import torch.nn as nn
import torch.nn.functional as F
import logging

logger = logging.getLogger(__name__)

# Helper classes (ExpertAdapter is unchanged and correct)
class ExpertAdapter(nn.Module):
    def __init__(self, base_model, feature_layer_name):
        super().__init__()
        self.base_model = base_model
        for p in self.base_model.parameters(): p.requires_grad = False
        self.features = None
        try:
            dict(self.base_model.named_modules())[feature_layer_name].register_forward_hook(self._hook)
        except KeyError:
            raise KeyError(f"Layer '{feature_layer_name}' not in model.")
    def _hook(self, _, __, output): self.features = output
    def forward(self, x): return self.base_model(x)
    def get_features(self, x):
        self.base_model.eval(); _ = self.base_model(x)
        return self.features
    def get_pred_map(self, x):
        with torch.no_grad():
            pred = self.base_model(x)
            if isinstance(pred, dict): return torch.cat([pred[k] for k in ('pos','cos','sin','width')], 1)
            return torch.cat(pred, 1) if isinstance(pred, (list, tuple)) else pred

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
        self.training_step = 0
        unified_groups = min(32, unified_channels // 2 if unified_channels > 1 else 1)

        # --- THE UPGRADE: Add LiteCBAM to each projection block ---
        self.project_gr = nn.Sequential(
            nn.Conv2d(gr_ch, unified_channels, 1), nn.GroupNorm(unified_groups, unified_channels), nn.ReLU(),
            LiteCBAM(unified_channels),
            nn.Dropout2d(p=0.1)
        )
        self.project_gg = nn.Sequential(
            nn.Conv2d(gg_ch, unified_channels, 1), nn.GroupNorm(unified_groups, unified_channels), nn.ReLU(),
            LiteCBAM(unified_channels),
            nn.Dropout2d(p=0.1)
        )
        self.project_gp = nn.Sequential(
            nn.Conv2d(gp_ch, unified_channels, 1), nn.GroupNorm(unified_groups, unified_channels), nn.ReLU(),
            LiteCBAM(unified_channels),
            nn.Dropout2d(p=0.1)     
        )
        
        # The rest of the architecture is the same dual-path router you wanted to test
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
        
        print("\n--- [ImprovedOptimizedEnsemble] Parameter Info ---")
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
        f_gr = self.project_gr(expert_features_dict['gr'])
        f_gg = self.project_gg(expert_features_dict['gg'])
        f_gp = self.project_gp(expert_features_dict['gp'])
        
        target_size = f_gr.shape[2:]
        f_gg = F.interpolate(f_gg, size=target_size, mode='bilinear', align_corners=False)
        f_gp = F.interpolate(f_gp, size=target_size, mode='bilinear', align_corners=False)
        
        router_input = torch.cat([f_gr, f_gg, f_gp], dim=1)
        router_features = self.router_feature_processor(router_input)
        
        global_logits = self.global_router(router_features).expand(-1, -1, *router_features.shape[2:])
        local_logits = self.local_router(router_features)
        
        routing_weights = F.softmax(self.routing_combination, dim=0)
        routing_logits = routing_weights[0] * global_logits + routing_weights[1] * local_logits
        
        current_tau = max(0.7, 1.5 * (0.95 ** (self.training_step // 1000))) if self.training else self.tau
        if self.use_hard_routing and self.training:
            gates = F.gumbel_softmax(routing_logits.float(), tau=current_tau, dim=1, hard=True).to(routing_logits.dtype)
        else:
            gates = F.softmax(routing_logits / current_tau, dim=1)
        
        stacked_features = torch.stack([f_gr, f_gg, f_gp], dim=1)
        fused_features = (gates.unsqueeze(2) * stacked_features).sum(dim=1)
        final_prediction = self.prediction_head(fused_features)
    
        return final_prediction, routing_logits, gates

    def compute_loss(self, x_rgbd, y_true, adapted_experts, epoch=0, total_epochs=50):
        # --- THE CRITICAL FIX: A STABLE TRAINING OBJECTIVE ---
        with torch.no_grad():
            expert_features_dict = {name: expert.get_features(x_rgbd) for name, expert in adapted_experts.items()}
            expert_preds_list = [expert.get_pred_map(x_rgbd) for expert in adapted_experts.values()]

        final_prediction, routing_logits, gates = self.forward(expert_features_dict)
        gt_map = torch.cat(y_true, dim=1)
        loss_main = F.mse_loss(final_prediction, gt_map)

        # Stable, Per-Image Oracle Loss
        with torch.no_grad():
            expert_preds = torch.stack(expert_preds_list, dim=1)
            per_image_error = ((expert_preds - gt_map.unsqueeze(1))**2).mean(dim=[2, 3, 4])
            best_expert_idx = per_image_error.argmin(dim=1)
        
        target_for_router = best_expert_idx.view(-1, 1, 1).expand(-1, *routing_logits.shape[2:])
        loss_oracle = F.cross_entropy(routing_logits, target_for_router)

        # KL Divergence Load Balancing Loss
        usage = gates.mean(dim=[0, 2, 3])
        target_usage = torch.full_like(usage, 1.0 / self.num_experts)
        loss_kl_balance = F.kl_div((usage + 1e-8).log(), target_usage, reduction='batchmean')
        
        # Curriculum for loss weights
        progress = epoch / (total_epochs + 1e-8)
        lambda_oracle = 0.25 * (1 - progress)**3  
        lambda_balance = 0.03
        total_loss = loss_main + lambda_oracle * loss_oracle + lambda_balance * loss_kl_balance

        with torch.no_grad():
            # Check #1: Router learning progress (Oracle Hit Rate)
            # % of pixels where the router's top choice matches the oracle's best expert.
            router_hit_rate = (gates.argmax(dim=1) == target_for_router).float().mean().item()

            # Check #2: Gate collapse & load balancing (Entropy)
            # Higher is better (more balanced). Max value is log(3) ~= 1.09.
            routing_entropy = -(usage * (usage + 1e-8).log()).sum().item()
            
            # Check #4: Ratio of oracle loss to main task loss
            loss_ratio = loss_oracle.item() / (loss_main.item() + 1e-8)
        
        return {
            'loss': total_loss,
            'pred': {'pos': final_prediction[:,0:1], 'cos': final_prediction[:,1:2], 'sin': final_prediction[:,2:3], 'width': final_prediction[:,3:4]},
            'losses': {'main': loss_main.item(), 'oracle_w': (lambda_oracle*loss_oracle).item(), 'balance_w': (lambda_balance*loss_kl_balance).item()},
            'metrics': {'expert_usage': usage.detach().cpu(), 'gate_confidence': gates.max(dim=1)[0].mean().item(),
                        # Sanity Suite Metrics
                        'router_hit_rate': router_hit_rate,
                        'routing_entropy': routing_entropy,
                        'routing_weights_global': F.softmax(self.routing_combination, dim=0)[0].item(),
                        'routing_weights_local': F.softmax(self.routing_combination, dim=0)[1].item(),
                        'loss_ratio_oracle_div_main': loss_ratio,
                        }
        }
    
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

def setup_training_curriculum(model, total_epochs):
    """
    Helper to manage the training curriculum from the main script.
    It returns a function that you call at the start of each epoch.
    """
    logger.info(f"Setting up training curriculum for {total_epochs} epochs.")
    def update_for_epoch(epoch):
        # Switch from soft to hard routing after 40% of training
        should_use_hard = epoch > (total_epochs * 0.4)
        model.use_hard_routing = should_use_hard
        
        # Anneal Gumbel-softmax temperature
        # It becomes less random as training progresses
        new_tau = max(0.7, 1.5 * (0.95 ** epoch))
        model.tau = new_tau

        if (epoch == int(total_epochs * 0.4) + 1):
             logger.info(f"Epoch {epoch}: Switched to HARD routing.")
    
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
        
        loss_dict = model.compute_loss(dummy_input, dummy_truth, adapted_experts, epoch=1, total_epochs=20)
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