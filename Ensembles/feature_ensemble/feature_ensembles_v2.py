# feature_ensembles_v2.py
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
    Final, production-ready version of the ensemble, specifically configured for 6 experts.
    This version includes all suggested best practices and helper functions.
    """
    def __init__(self, 
                 gr_jac_ch=128, gg_jac_ch=8, gp_jac_ch=32,
                 gr_cor_ch=64, gg_cor_ch=8, gp_cor_ch=6,
                 unified_channels=64,
                 num_experts=6,
                 use_hard_routing=True, 
                 tau=2.0,  # Recommended to start higher for 6 experts
                 router_hidden_dim=192): # Recommended size for 6 experts
        super().__init__()
        
        self.num_experts = num_experts
        self.use_hard_routing = use_hard_routing
        self.tau = tau
        self.training_step = 0
        
        self.expert_order = [
            'GRCNN_Jacquard', 'GGCNN_Jacquard', 'GPNN_Jacquard',
            'GRCNN_Cornell',  'GGCNN_Cornell',  'GPNN_Cornell'
        ]
        
        unified_groups = min(32, unified_channels // 2 if unified_channels > 1 else 1)
        self.projection_layers = nn.ModuleDict({
            'GRCNN_Jacquard': nn.Sequential(nn.Conv2d(gr_jac_ch, unified_channels, 1), nn.GroupNorm(unified_groups, unified_channels), nn.ReLU()),
            'GGCNN_Jacquard': nn.Sequential(nn.Conv2d(gg_jac_ch, unified_channels, 1), nn.GroupNorm(unified_groups, unified_channels), nn.ReLU()),
            'GPNN_Jacquard': nn.Sequential(nn.Conv2d(gp_jac_ch, unified_channels, 1), nn.GroupNorm(unified_groups, unified_channels), nn.ReLU()),
            'GRCNN_Cornell':  nn.Sequential(nn.Conv2d(gr_cor_ch, unified_channels, 1), nn.GroupNorm(unified_groups, unified_channels), nn.ReLU()),
            'GGCNN_Cornell':  nn.Sequential(nn.Conv2d(gg_cor_ch, unified_channels, 1), nn.GroupNorm(unified_groups, unified_channels), nn.ReLU()),
            'GPNN_Cornell':  nn.Sequential(nn.Conv2d(gp_cor_ch, unified_channels, 1), nn.GroupNorm(unified_groups, unified_channels), nn.ReLU()),
        })

        self.router_feature_processor = nn.Sequential(
            nn.Conv2d(unified_channels * num_experts, router_hidden_dim, 3, padding=1),
            nn.BatchNorm2d(router_hidden_dim), nn.ReLU(),
            nn.Conv2d(router_hidden_dim, router_hidden_dim, 3, padding=1),
            nn.BatchNorm2d(router_hidden_dim), nn.ReLU()
        )
        self.global_router = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(router_hidden_dim, router_hidden_dim // 2, 1), nn.ReLU(),
            nn.Conv2d(router_hidden_dim // 2, num_experts, 1)
        )
        self.local_router = nn.Sequential(nn.Conv2d(router_hidden_dim, num_experts, 1))
        self.prediction_head = nn.Sequential(
            nn.Conv2d(unified_channels, unified_channels, 3, padding=1),
            nn.BatchNorm2d(unified_channels), nn.ReLU(),
            nn.Conv2d(unified_channels, unified_channels, 3, padding=1),
            nn.BatchNorm2d(unified_channels), nn.ReLU(),
            nn.Conv2d(unified_channels, 4, 1),
            nn.Upsample(size=(300, 300), mode='bilinear', align_corners=False)
        )
        self.routing_combination = nn.Parameter(torch.tensor([0.3, 0.7]))
        
        self._print_parameter_info()

    def _print_parameter_info(self):
        """Prints trainable parameter information."""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        print("\n--- [ImprovedOptimizedEnsemble] Parameter Info ---")
        print(f"  - Total parameters: {total_params:,}")
        print(f"  - Trainable parameters: {trainable_params:,}")
        
        router_params = sum(p.numel() for m in [self.router_feature_processor, self.global_router, self.local_router] for p in m.parameters())
        proj_params = sum(p.numel() for p in self.projection_layers.parameters())
        head_params = sum(p.numel() for p in self.prediction_head.parameters())
        
        print(f"  - Router components: {router_params:,}")
        print(f"  - Projections: {proj_params:,}")
        print(f"  - Prediction head: {head_params:,}")
        print("----------------------------------------------------\n")

    def _get_current_tau(self):
        """Calculates the current Gumbel-Softmax temperature based on training step."""
        if self.training:
            # Anneal temperature during training for smoother learning
            return max(0.1, self.tau * 0.95 ** (self.training_step // 1000))
        return self.tau # Return fixed tau during eval

    def forward(self, expert_features_dict):
        """Performs the forward pass: projects, routes, and fuses expert features."""
        # Project all features first
        projected_features = [
            self.projection_layers[name](expert_features_dict[name])
            for name in self.expert_order
        ]

        # Calculate max H, W from projected features for safer alignment
        max_h = max([f.shape[2] for f in projected_features])
        max_w = max([f.shape[3] for f in projected_features])
        target_size = (max_h, max_w)
        
        aligned_features = [
            F.interpolate(p, size=target_size, mode='bilinear', align_corners=False) if p.shape[2:] != target_size else p
            for p in projected_features
        ]

        router_input = torch.cat(aligned_features, dim=1)
        router_features = self.router_feature_processor(router_input)
        
        global_logits = self.global_router(router_features)
        local_logits = self.local_router(router_features)
        
        global_logits = global_logits.expand_as(local_logits)
        combined_weights = F.softmax(self.routing_combination, dim=0)
        routing_logits = combined_weights[0] * global_logits + combined_weights[1] * local_logits
        
        if self.use_hard_routing and self.training:
            current_tau = self._get_current_tau()
            with torch.cuda.amp.autocast(enabled=False):
                gates = F.gumbel_softmax(routing_logits.float(), tau=current_tau, dim=1, hard=True).to(routing_logits.dtype)
        else:
            gates = F.softmax(routing_logits, dim=1)
        
        stacked_features = torch.stack(aligned_features, dim=1)
        fused_features = (gates.unsqueeze(2) * stacked_features).sum(dim=1)
        
        final_prediction = self.prediction_head(fused_features)
    
        return final_prediction, routing_logits, gates

    def compute_loss(self, x_rgbd, y_true, adapted_experts, expert_features_dict, epoch=0, total_epochs=0, **kwargs):
        """Computes the total loss, including main task loss and router regularization."""
        expert_preds_list = []
        with torch.no_grad():
            for name in self.expert_order:
                expert_pred = adapted_experts[name](x_rgbd)
                
                if isinstance(expert_pred, dict):
                    pred_map = torch.cat([expert_pred['pos'], expert_pred['cos'], 
                                        expert_pred['sin'], expert_pred['width']], dim=1)
                elif isinstance(expert_pred, (list, tuple)):
                    # Added assertion for extra safety
                    assert len(expert_pred) == 4, f"Expected expert '{name}' to return a list/tuple of 4 tensors."
                    pred_map = torch.cat(expert_pred, dim=1)
                else:
                    pred_map = expert_pred
                
                expert_preds_list.append(pred_map)
        
        final_prediction, routing_logits, gates = self.forward(expert_features_dict)
        gt_map = torch.cat(y_true, dim=1)
        loss_main = F.mse_loss(final_prediction, gt_map)
        
        # Oracle supervision loss for the router (pixel-wise)
        expert_preds = torch.stack(expert_preds_list, dim=1)
        per_expert_error = ((expert_preds - gt_map.unsqueeze(1))**2).mean(dim=2)
        best_expert_per_pixel = per_expert_error.argmin(dim=1)
        
        target_for_router = F.interpolate(
            best_expert_per_pixel.float().unsqueeze(1),
            size=routing_logits.shape[2:],
            mode='nearest'
        ).long().squeeze(1)
        loss_router = F.cross_entropy(routing_logits, target_for_router)

        # Load balancing and entropy losses
        usage = gates.mean(dim=[0, 2, 3])
        target_usage = 1.0 / self.num_experts
        balance_strength = min(1.0, epoch / 20.0)
        loss_balance = balance_strength * F.mse_loss(usage, torch.full_like(usage, target_usage))
        
        gate_entropy = -(gates * (gates + 1e-8).log()).sum(dim=1).mean()
        target_entropy = torch.log(torch.tensor(float(self.num_experts), device=gate_entropy.device))
        loss_entropy = F.mse_loss(gate_entropy, target_entropy)
        
        # Combine losses
        lambda_entropy = kwargs.get('lambda_entropy', 0.001)
        lambda_router = kwargs.get('lambda_router', 0.1)
        lambda_balance = kwargs.get('lambda_balance', 0.01)
        entropy_weight = max(0.0, lambda_entropy * (1.0 - epoch / 30.0))
        total_loss = loss_main + lambda_router * loss_router + lambda_balance * loss_balance + entropy_weight * loss_entropy

        # Calculate metrics for logging
        with torch.no_grad():
            softmax_gates = F.softmax(routing_logits, dim=1)
            gate_confidence = softmax_gates.max(dim=1)[0].mean()
            gate_std_per_expert = softmax_gates.std(dim=[0, 2, 3])
            spatial_consistency = gates.std(dim=[2, 3]).mean()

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
                'current_tau': self._get_current_tau()
            }
        }
        
    def set_training_step(self, step):
        """Updates the training step, used for temperature annealing."""
        self.training_step = step
        
    def _compute_spatial_consistency(self, gates):
        """Compute how spatially consistent the routing decisions are."""
        # Simple measure: standard deviation of gates across spatial dimensions
        spatial_std = gates.std(dim=[2, 3]).mean()
        return spatial_std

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
            model = model.to(device)
            out, logits, gates = model(expert_features)
        else:
            model = model.to(device)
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
