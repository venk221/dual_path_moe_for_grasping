# feature_ensembles_v3.py
# Complete implementation with ImprovedOptimizedEnsemble and all supporting functions

import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
import os
import logging
import sys 

logger = logging.getLogger(__name__)

def setup_logging(args, curr_time):
    """Sets up logging configuration."""
    log_dir = os.path.join(args.log_base_dir, args.net_type, args.model, curr_time)
    os.makedirs(log_dir, exist_ok=True)
    log_filename = os.path.join(log_dir, f"train_study_{args.model}_{curr_time}.log")

    if logger.hasHandlers():
        for handler in logger.handlers[:]:
            logger.removeHandler(handler)
            handler.close()

    logger.setLevel(logging.INFO)
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')

    file_handler = logging.FileHandler(log_filename, mode='w')
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    logger.info(f"Logging configured. Log file: {log_filename}")

class ExpertAdapter(nn.Module):
    """
    Wraps an expert model to extract intermediate features using hooks.
    This is non-invasive and doesn't require modifying the expert's code.
    """
    def __init__(self, base_model, feature_layer_name):
        super().__init__()
        self.base_model = base_model
        # Freeze the expert immediately upon wrapping. It's a consultant.
        for param in self.base_model.parameters():
            param.requires_grad = False
            
        self.features = None
        # Find the layer by name and register a forward hook
        try:
            # Use dict(self.base_model.named_modules()) to get a clean dictionary
            feature_layer = dict(self.base_model.named_modules())[feature_layer_name]
            feature_layer.register_forward_hook(self._hook)
        except KeyError:
            raise KeyError(f"Layer '{feature_layer_name}' not found in model. "
                           f"Available layers: {list(dict(self.base_model.named_modules()).keys())}")

    def _hook(self, module, input, output):
        # The hook function that captures the output of the specified layer
        self.features = output

    def forward(self, x):
        # The forward pass of the base model will trigger the hook
        return self.base_model(x)

    def get_features(self, x):
        # Run a forward pass to populate self.features, then return them.
        # We run the model in eval mode and with no_grad to be safe and efficient.
        self.base_model.eval()
        with torch.no_grad():
            _ = self.base_model(x)
        return self.features


class ImprovedOptimizedEnsemble(nn.Module):
    """
    Enhanced ensemble with better router design and training dynamics.
    """
    def __init__(self, gr_ch=128, gg_ch=8, gp_ch=32, unified_channels=64, num_experts=3,
                 use_hard_routing=True, tau=1.0, router_hidden_dim=128):
        super().__init__()
        
        self.gr_ch = gr_ch
        self.gg_ch = gg_ch  
        self.gp_ch = gp_ch
        self.num_experts = num_experts
        self.use_hard_routing = use_hard_routing
        self.tau = tau
        self.training_step = 0
        
        unified_groups = min(32, unified_channels // 2 if unified_channels > 1 else 1)
        
        # 1. Projection layers to unified space
        self.project_gr = nn.Sequential(
            nn.Conv2d(gr_ch, unified_channels, kernel_size=1),
            nn.GroupNorm(unified_groups, unified_channels),
            nn.ReLU()
        )
        self.project_gg = nn.Sequential(
            nn.Conv2d(gg_ch, unified_channels, kernel_size=1),
            nn.GroupNorm(unified_groups, unified_channels),
            nn.ReLU()
        )
        self.project_gp = nn.Sequential(
            nn.Conv2d(gp_ch, unified_channels, kernel_size=1),
            nn.GroupNorm(unified_groups, unified_channels),
            nn.ReLU()
        )
        
        # 2. IMPROVED ROUTER: Uses separate feature processing
        # Process each expert's features independently before routing decision
        self.router_feature_processor = nn.Sequential(
            nn.Conv2d(unified_channels * num_experts, router_hidden_dim, kernel_size=3, padding=1),
            nn.BatchNorm2d(router_hidden_dim),
            nn.ReLU(),
            nn.Conv2d(router_hidden_dim, router_hidden_dim, kernel_size=3, padding=1),
            nn.BatchNorm2d(router_hidden_dim),
            nn.ReLU()
        )
        
        # Global and local routing paths
        self.global_router = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(router_hidden_dim, router_hidden_dim // 2, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(router_hidden_dim // 2, num_experts, kernel_size=1)
        )
        
        self.local_router = nn.Sequential(
            nn.Conv2d(router_hidden_dim, num_experts, kernel_size=1)
        )
        
        # 3. Enhanced prediction head with residual connection
        self.prediction_head = nn.Sequential(
            nn.Conv2d(unified_channels, unified_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(unified_channels),
            nn.ReLU(),
            nn.Conv2d(unified_channels, unified_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(unified_channels),
            nn.ReLU(),
            nn.Conv2d(unified_channels, 4, kernel_size=1),
            nn.Upsample(size=(300, 300), mode='bilinear', align_corners=False)
        )
        
        # 4. Learnable combination weights for global/local routing
        self.routing_combination = nn.Parameter(torch.tensor([0.3, 0.7]))  # [global, local]
        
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
        print(f"  - Architecture: Dual-path router with feature processing")
        print("----------------------------------------------------\n")

    def forward(self, expert_features_dict):
        """Enhanced forward pass with better routing mechanism."""
        
        # 1. Project expert features into unified space
        f_gr = self.project_gr(expert_features_dict['gr'])
        f_gg = self.project_gg(expert_features_dict['gg'])
        f_gp = self.project_gp(expert_features_dict['gp'])
        
        # Align spatial dimensions
        target_size = f_gr.shape[2:]
        f_gg_aligned = F.interpolate(f_gg, size=target_size, mode='bilinear', align_corners=False)
        f_gp_aligned = F.interpolate(f_gp, size=target_size, mode='bilinear', align_corners=False)
        
        # 2. Process features for routing decision
        router_input = torch.cat([f_gr, f_gg_aligned, f_gp_aligned], dim=1)
        router_features = self.router_feature_processor(router_input)
        
        # 3. Dual routing: global context + local decisions
        global_logits = self.global_router(router_features)  # [B, num_experts, 1, 1]
        local_logits = self.local_router(router_features)    # [B, num_experts, H, W]
        
        # Broadcast global logits and combine
        global_logits = global_logits.expand_as(local_logits)
        combined_weights = F.softmax(self.routing_combination, dim=0)
        routing_logits = combined_weights[0] * global_logits + combined_weights[1] * local_logits
        
        # 4. Generate gates with temperature annealing during training
        if self.use_hard_routing and self.training:
            # Anneal temperature during training for smoother learning
            current_tau = max(0.1, self.tau * 0.95 ** (self.training_step // 1000))
            with torch.cuda.amp.autocast(enabled=False):
                gates = F.gumbel_softmax(routing_logits.float(), tau=current_tau, dim=1, hard=True).to(routing_logits.dtype)
        else:
            gates = F.softmax(routing_logits, dim=1)
        
        # 5. Feature fusion with weighted combination
        stacked_features = torch.stack([f_gr, f_gg_aligned, f_gp_aligned], dim=1)
        fused_features = (gates.unsqueeze(2) * stacked_features).sum(dim=1)
        
        # 6. Generate final prediction
        final_prediction = self.prediction_head(fused_features)
    
        return final_prediction, routing_logits, gates

    
    # def compute_loss(self, x_rgbd, y_true, adapted_experts, epochs=0, total_epochs=0, lambda_router=0.1, lambda_balance=0.01, 
    #                  lambda_entropy=0.001, epoch=0):
    #     """
    #     Enhanced loss function with better regularization and direct expert forward passes.
    #     """
    #     # 1. IMPROVEMENT: Direct expert forward passes instead of compute_loss
    #     expert_features_dict = {}
    #     expert_preds_list = []
        
    #     with torch.no_grad():
    #         for name, expert in adapted_experts.items():
    #             # Feature extraction (no gradients)
    #             expert_features_dict[name] = expert.get_features(x_rgbd)
                
    #             # Direct forward pass instead of compute_loss
    #             expert_pred = expert(x_rgbd)  # Much faster!
                
    #             # Handle different expert output formats
    #             if isinstance(expert_pred, dict):
    #                 # If expert returns dict like {'pos': ..., 'cos': ..., 'sin': ..., 'width': ...}
    #                 pred_map = torch.cat([expert_pred['pos'], expert_pred['cos'], 
    #                                     expert_pred['sin'], expert_pred['width']], dim=1)
    #             elif isinstance(expert_pred, (list, tuple)):
    #                 # If expert returns list/tuple of tensors
    #                 pred_map = torch.cat(expert_pred, dim=1)
    #             else:
    #                 # If expert returns single tensor [B, 4, H, W]
    #                 pred_map = expert_pred
                
    #             expert_preds_list.append(pred_map)
        
    #     # 2. Forward pass
    #     final_prediction, routing_logits, gates = self.forward(expert_features_dict)
        
    #     # 3. Main task loss
    #     gt_map = torch.cat(y_true, dim=1)
    #     loss_main = F.mse_loss(final_prediction, gt_map)
        
    #     # # 4. Auxiliary router loss (oracle supervision)
    #     expert_preds = torch.stack(expert_preds_list, dim=1)
    #     per_expert_error = ((expert_preds - gt_map.unsqueeze(1))**2).mean(dim=2)
    #     best_expert_per_pixel = per_expert_error.argmin(dim=1)
        
    #     target_for_router = F.interpolate(
    #         best_expert_per_pixel.float().unsqueeze(1), 
    #         size=routing_logits.shape[2:], 
    #         mode='nearest'
    #     ).long().squeeze(1)
        
    #     loss_router = F.cross_entropy(routing_logits, target_for_router)
        
    #     # 5. IMPROVED: Adaptive load balancing that becomes stricter over time
    #     usage = gates.mean(dim=[0, 2, 3])
    #     target_usage = 1.0 / self.num_experts
        
    #     # Early training: allow imbalance, later training: enforce balance
    #     balance_strength = min(1.0, epoch / 20.0)  # Ramp up over 20 epochs
    #     loss_balance = balance_strength * F.mse_loss(usage, torch.full_like(usage, target_usage))
        
    #     # 6. Entropy regularization to prevent over-confident routing early on
    #     gate_entropy = -(gates * (gates + 1e-8).log()).sum(dim=1).mean()
    #     target_entropy = torch.log(torch.tensor(float(self.num_experts), device=gate_entropy.device))
    #     loss_entropy = F.mse_loss(gate_entropy, target_entropy)
        
    #     # 7. Combined loss with adaptive weighting
    #     entropy_weight = max(0.0, lambda_entropy * (1.0 - epoch / 30.0))  # Reduce over time
    #     total_loss = loss_main + lambda_router * loss_router + lambda_balance * loss_balance + entropy_weight * loss_entropy
    #     # total_loss = loss_main + lambda_router * loss_router + lambda_balance * loss_balance + entropy_weight * loss_entropy

    #     # 8. Enhanced metrics
    #     with torch.no_grad():
    #         softmax_gates = F.softmax(routing_logits, dim=1)
    #         gate_confidence = softmax_gates.max(dim=1)[0].mean()  # How confident are decisions?
    #         gate_std_per_expert = softmax_gates.std(dim=[0, 2, 3])
    #         spatial_consistency = self._compute_spatial_consistency(softmax_gates)

    #     return {
    #         'loss': total_loss,
    #         'pred': {
    #             'pos': final_prediction[:, 0:1], 
    #             'cos': final_prediction[:, 1:2], 
    #             'sin': final_prediction[:, 2:3], 
    #             'width': final_prediction[:, 3:4]
    #         },
    #         'losses': {
    #             'loss_main': loss_main,
    #             'loss_router': loss_router,
    #             'loss_balance': loss_balance,
    #             'loss_entropy': loss_entropy
    #         },
    #         'metrics': {
    #             'expert_usage': usage,
    #             'expert_gate_std': gate_std_per_expert,
    #             'gate_confidence': gate_confidence,
    #             'spatial_consistency': spatial_consistency,
    #             'routing_weights': F.softmax(self.routing_combination, dim=0),
    #             'routing_entropy': gate_entropy,
    #             'current_tau': max(0.1, self.tau * 0.95 ** (self.training_step // 1000)) if self.training else self.tau
    #         }
    #     }

    def compute_loss(self, x_rgbd, y_true, adapted_experts, expert_features_dict, epoch=0, total_epochs=0, **kwargs):
        """
        Refactored loss function that accepts a pre-computed dictionary of expert features.
        This allows for interventions like sanity checks in the training loop.
        """
        # 1. THE FEATURE EXTRACTION IS NOW DONE OUTSIDE. We just use the provided dict.
        expert_preds_list = []
        
        # We still need the real expert predictions for the oracle loss.
        with torch.no_grad():
            for name, expert in adapted_experts.items():
                expert_pred = expert(x_rgbd)  # Much faster!
                
                # Handle different expert output formats
                if isinstance(expert_pred, dict):
                    pred_map = torch.cat([expert_pred['pos'], expert_pred['cos'], 
                                        expert_pred['sin'], expert_pred['width']], dim=1)
                elif isinstance(expert_pred, (list, tuple)):
                    pred_map = torch.cat(expert_pred, dim=1)
                else:
                    pred_map = expert_pred
                
                expert_preds_list.append(pred_map)
        
        # 2. Forward pass (uses the provided expert_features_dict, which might be garbage)
        final_prediction, routing_logits, gates = self.forward(expert_features_dict)
        
        # 3. Main task loss
        gt_map = torch.cat(y_true, dim=1)
        loss_main = F.mse_loss(final_prediction, gt_map)
        
        # 4. Auxiliary router loss (oracle supervision)
        expert_preds = torch.stack(expert_preds_list, dim=1)
        per_expert_error = ((expert_preds - gt_map.unsqueeze(1))**2).mean(dim=2)
        best_expert_per_pixel = per_expert_error.argmin(dim=1)
        
        target_for_router = F.interpolate(
            best_expert_per_pixel.float().unsqueeze(1), 
            size=routing_logits.shape[2:], 
            mode='nearest'
        ).long().squeeze(1)
        
        loss_router = F.cross_entropy(routing_logits, target_for_router)
        
        # 5. IMPROVED: Adaptive load balancing that becomes stricter over time
        usage = gates.mean(dim=[0, 2, 3])
        target_usage = 1.0 / self.num_experts
        balance_strength = min(1.0, epoch / 20.0)
        loss_balance = balance_strength * F.mse_loss(usage, torch.full_like(usage, target_usage))
        
        # 6. Entropy regularization to prevent over-confident routing early on
        gate_entropy = -(gates * (gates + 1e-8).log()).sum(dim=1).mean()
        target_entropy = torch.log(torch.tensor(float(self.num_experts), device=gate_entropy.device))
        loss_entropy = F.mse_loss(gate_entropy, target_entropy)
        
        # 7. Combined loss with adaptive weighting
        lambda_entropy = kwargs.get('lambda_entropy', 0.001)
        lambda_router = kwargs.get('lambda_router', 0.1)
        lambda_balance = kwargs.get('lambda_balance', 0.01)
        entropy_weight = max(0.0, lambda_entropy * (1.0 - epoch / 30.0))
        total_loss = loss_main + lambda_router * loss_router + lambda_balance * loss_balance + entropy_weight * loss_entropy

        # 8. Enhanced metrics
        with torch.no_grad():
            softmax_gates = F.softmax(routing_logits, dim=1)
            gate_confidence = softmax_gates.max(dim=1)[0].mean()
            gate_std_per_expert = softmax_gates.std(dim=[0, 2, 3])
            spatial_consistency = self._compute_spatial_consistency(softmax_gates)

        return {
            'loss': total_loss,
            'pred': {
                'pos': final_prediction[:, 0:1], 
                'cos': final_prediction[:, 1:2], 
                'sin': final_prediction[:, 2:3], 
                'width': final_prediction[:, 3:4]
            },
            'losses': {
                'loss_main': loss_main.item(),
                'loss_router': loss_router.item(),
                'loss_balance': loss_balance.item(),
                'loss_entropy': loss_entropy.item()
            },
            'metrics': {
                'expert_usage': usage.detach().cpu(),
                'expert_gate_std': gate_std_per_expert.detach().cpu(),
                'gate_confidence': gate_confidence.item(),
                'spatial_consistency': spatial_consistency.item(),
                'routing_weights': F.softmax(self.routing_combination, dim=0).detach().cpu(),
                'routing_entropy': gate_entropy.item(),
                'current_tau': max(0.1, self.tau * 0.95 ** (self.training_step // 1000)) if self.training else self.tau
            }
        }
        
    def _compute_spatial_consistency(self, gates):
        """Compute how spatially consistent the routing decisions are."""
        # Simple measure: standard deviation of gates across spatial dimensions
        spatial_std = gates.std(dim=[2, 3]).mean()
        return spatial_std

    def set_training_step(self, step):
        """Call this to enable temperature annealing."""
        self.training_step = step


# BASELINE MODEL (from your original code for comparison)
class OptimizedFrozenExpertsEnsemble(nn.Module):
    """
    BASELINE (FLAWED) ARCHITECTURE: The router sees the raw input (x_rgbd), which is
    disconnected from the feature space it's gating. Kept for ablation studies.
    """
    def __init__(self, gr_ch=128, gg_ch=8, gp_ch=32, unified_channels=64, num_experts=3, 
                 use_hard_routing=True, tau=1.0):
        super().__init__()
        
        self.gr_ch = gr_ch
        self.gg_ch = gg_ch  
        self.gp_ch = gp_ch
        self.num_experts = num_experts
        self.use_hard_routing = use_hard_routing
        self.tau = tau
        
        unified_groups = min(unified_channels, max(1, unified_channels // 4))
        
        # 1. Projection layers
        self.project_gr = nn.Sequential(
            nn.Conv2d(gr_ch, unified_channels, kernel_size=1),
            nn.GroupNorm(unified_groups, unified_channels),
            nn.ReLU()
        )
        self.project_gg = nn.Sequential(
            nn.Conv2d(gg_ch, unified_channels, kernel_size=1),
            nn.GroupNorm(unified_groups, unified_channels),
            nn.ReLU()
        )
        self.project_gp = nn.Sequential(
            nn.Conv2d(gp_ch, unified_channels, kernel_size=1),
            nn.GroupNorm(unified_groups, unified_channels),
            nn.ReLU()
        )
        
        # 2. FLAW: Router takes raw RGBD input
        self.router = nn.Sequential(
            nn.Conv2d(4, 32, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, num_experts, kernel_size=1)
        )
        
        # 3. Prediction Head
        self.prediction_head = nn.Sequential(
            nn.Conv2d(unified_channels, unified_channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(unified_channels, 4, kernel_size=1),
            nn.Upsample(size=(300, 300), mode='bilinear', align_corners=False)
        )
        
        self._print_parameter_info()
    
    def _print_parameter_info(self):
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print("\n--- [OptimizedFrozenExpertsEnsemble - BASELINE] Parameter Info ---")
        print(f"  - Total Trainable Parameters: {trainable_params:,} ({100 * trainable_params / total_params:.2f}%)")
        print("  - FLAWED Architecture: Router sees raw input, requires auxiliary loss.")
        print("---------------------------------------------------------------------\n")

    def forward(self, x_rgbd, expert_features_dict):
        # 1. Project expert features
        f_gr = self.project_gr(expert_features_dict['gr'])
        f_gg = self.project_gg(expert_features_dict['gg'])
        f_gp = self.project_gp(expert_features_dict['gp'])
        
        # 2. FLAW: Routing decision is based on raw input, not features
        routing_logits = self.router(x_rgbd)
        target_size = f_gr.shape[2:]
        routing_logits = F.interpolate(routing_logits, size=target_size, mode='bilinear', align_corners=False)
        
        # 3. Gating
        if self.use_hard_routing and self.training:
            with torch.cuda.amp.autocast(enabled=False):
                gates = F.gumbel_softmax(routing_logits.float(), tau=self.tau, dim=1, hard=True).to(routing_logits.dtype)
        else:
            gates = F.softmax(routing_logits, dim=1)
        
        # 4. Feature fusion
        f_gg = F.interpolate(f_gg, size=target_size, mode='bilinear', align_corners=False)
        f_gp = F.interpolate(f_gp, size=target_size, mode='bilinear', align_corners=False)
        stacked_features = torch.stack([f_gr, f_gg, f_gp], dim=1)
        fused_features = (gates.unsqueeze(2) * stacked_features).sum(1)
        
        # 5. Final prediction
        final_prediction = self.prediction_head(fused_features)
    
        return final_prediction, routing_logits, gates

    def compute_loss(self, x_rgbd, y_true, adapted_experts, lambda_router=0.1, lambda_balance=0.01):
        # Same as in your original code but with direct forward passes
        expert_features_dict = {}
        expert_preds_list = []
        
        with torch.no_grad():
            for name, expert in adapted_experts.items():
                expert_features_dict[name] = expert.get_features(x_rgbd)
                expert_pred = expert(x_rgbd)
                
                if isinstance(expert_pred, dict):
                    pred_map = torch.cat([expert_pred['pos'], expert_pred['cos'], 
                                          expert_pred['sin'], expert_pred['width']], dim=1)
                elif isinstance(expert_pred, (list, tuple)):
                    pred_map = torch.cat(expert_pred, dim=1)
                else:
                    pred_map = expert_pred
                expert_preds_list.append(pred_map)
        
        final_prediction, routing_logits, gates = self.forward(x_rgbd, expert_features_dict)
        
        gt_map = torch.cat(y_true, dim=1)
        loss_main = F.mse_loss(final_prediction, gt_map)
        
        expert_preds = torch.stack(expert_preds_list, dim=1)
        per_expert_error = ((expert_preds - gt_map.unsqueeze(1))**2).mean(dim=2)
        best_expert_per_pixel = per_expert_error.argmin(dim=1)
        target_for_router = F.interpolate(
            best_expert_per_pixel.float().unsqueeze(1), 
            size=routing_logits.shape[2:], 
            mode='nearest'
        ).long().squeeze(1)
        loss_router = F.cross_entropy(routing_logits, target_for_router)
        
        usage = gates.float().mean(dim=[0, 2, 3])
        loss_balance = (usage * (usage + 1e-8).log()).sum()
        
        total_loss = loss_main + lambda_router * loss_router + lambda_balance * loss_balance
        
        return {
            'loss': total_loss,
            'pred': {
                'pos': final_prediction[:, 0:1], 
                'cos': final_prediction[:, 1:2], 
                'sin': final_prediction[:, 2:3], 
                'width': final_prediction[:, 3:4]
            },
            'losses': {
                'loss_main': loss_main,
                'loss_router': loss_router,
                'loss_balance': loss_balance
            },
            'metrics': {
                'expert_usage': usage,
                'routing_entropy': -(gates * (gates + 1e-8).log()).sum(dim=1).mean(),
            }
        }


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
    """
    Comprehensive smoke test for the improved ensemble.
    """
    print("\n=== SMOKE TEST FOR IMPROVED ENSEMBLE ===")
    
    # Create dummy input
    dummy = torch.randn(2, 4, 300, 300).to(device)
    
    # Test expert feature extraction
    print("1. Testing expert feature extraction...")
    with torch.no_grad():
        expert_features = {}
        for name, expert in adapted_experts.items():
            expert.eval()
            features = expert.get_features(dummy)
            expert_features[name] = features
            print(f"   {name}: {features.shape}")
    
    # Test ensemble forward pass (ImprovedOptimizedEnsemble only takes expert_features)
    print("2. Testing ensemble forward pass...")
    model.eval()
    with torch.no_grad():
        if isinstance(model, ImprovedOptimizedEnsemble):
            # New model only needs expert features
            out, logits, gates = model(expert_features)
        else:
            # Old model needs both x_rgbd and expert features
            out, logits, gates = model(dummy, expert_features)
            
        print(f"   Output shape: {out.shape}")  # Should be (2, 4, 300, 300)
        print(f"   Logits shape: {logits.shape}")
        print(f"   Gates shape: {gates.shape}")
        
        # Check gate balance
        usage = gates.mean(dim=[0, 2, 3])
        print(f"   Expert usage: {usage}")  # Should be ~[0.33, 0.33, 0.33]
        
        # Check output ranges
        print(f"   Output range: [{out.min():.3f}, {out.max():.3f}]")
        
        # Additional checks for ImprovedOptimizedEnsemble
        if isinstance(model, ImprovedOptimizedEnsemble):
            routing_weights = F.softmax(model.routing_combination, dim=0)
            print(f"   Global/Local routing weights: {routing_weights}")
    
    print("✅ Smoke test passed!")
    return True


# Additional utility for curriculum learning
class EnsembleTrainingScheduler:
    """Manages training curriculum for the ensemble."""
    
    def __init__(self, total_epochs=50):
        self.total_epochs = total_epochs
        
    def get_loss_weights(self, epoch):
        """Returns adaptive loss weights based on training progress."""
        progress = epoch / self.total_epochs
        
        # Early training: focus on main task, allow routing flexibility
        if progress < 0.3:
            return {
                'lambda_balance': 0.005,  # Low balance enforcement
                'lambda_entropy': 0.01,   # High entropy for exploration
                'lambda_router': 0.05,    # Lower router loss weight
                'tau': 2.0               # High temperature for soft routing
            }
        # Mid training: gradually enforce balance
        elif progress < 0.7:
            return {
                'lambda_balance': 0.01,
                'lambda_entropy': 0.005,
                'lambda_router': 0.1,
                'tau': 1.0
            }
        # Late training: strict balance, low entropy
        else:
            return {
                'lambda_balance': 0.02,
                'lambda_entropy': 0.001,
                'lambda_router': 0.1,
                'tau': 0.5
            }
    
    def should_use_hard_routing(self, epoch):
        """Determines when to switch to hard routing."""
        return epoch > (self.total_epochs * 0.4)  # Switch after 40% of training


# Memory optimization helper
class FeatureCacher:
    """
    Cache expert features to disk for speed-up.
    """
    def __init__(self, cache_dir, adapted_experts):
        self.cache_dir = cache_dir
        self.adapted_experts = adapted_experts
        os.makedirs(cache_dir, exist_ok=True)
    
    def cache_features_for_dataset(self, dataset, device, batch_size=16):
        """Cache features for entire dataset."""
        print(f"Caching features to {self.cache_dir}...")
        
        dataloader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False)
        
        for batch_idx, (x, y, didx, *_) in enumerate(tqdm(dataloader, desc="Caching features")):
            x = x.to(device)
            
            with torch.no_grad():
                for name, expert in self.adapted_experts.items():
                    expert.eval()
                    features = expert.get_features(x)
                    
                    # Save features for each sample in batch
                    for i, idx in enumerate(didx):
                        cache_path = os.path.join(self.cache_dir, f"{name}_{idx.item()}.pt")
                        torch.save(features[i].cpu(), cache_path)
        
        print(f"✅ Cached features for {len(dataset)} samples")
    
    def load_features(self, didx):
        """Load cached features for given indices."""
        expert_features = {}
        for name in self.adapted_experts.keys():
            features_list = []
            for idx in didx:
                cache_path = os.path.join(self.cache_dir, f"{name}_{idx.item()}.pt")
                features_list.append(torch.load(cache_path))
            expert_features[name] = torch.stack(features_list)
        return expert_features
