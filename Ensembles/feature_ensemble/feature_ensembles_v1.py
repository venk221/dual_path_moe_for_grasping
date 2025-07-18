# IMPROVED ContextualRouterEnsemble based on the technical review
# Add this to your Ensembles/feature_ensemble/feature_ensembles_v1.py

import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
import os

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
            feature_layer = dict(self.base_model.named_modules())[feature_layer_name]
            feature_layer.register_forward_hook(self._hook)
        except KeyError:
            raise KeyError(f"Layer '{feature_layer_name}' not found in model. "
                           f"Available layers: {list(dict(self.base_model.named_modules()).keys())}")

    def _hook(self, module, input, output):
        self.features = output

    def forward(self, x):
        # The forward pass of the base model will trigger the hook
        return self.base_model(x)

    def get_features(self, x):
        # Run a forward pass to populate self.features, then return them.
        # We run the model in eval mode and no_grad to be safe.
        self.base_model.eval()
        with torch.no_grad():
            _ = self.base_model(x)
        return self.features

class OptimizedFrozenExpertsEnsemble(nn.Module):
    """
    Optimized version incorporating all review suggestions:
    - Direct expert forward passes (not compute_loss)
    - Adaptive GroupNorm groups
    - Parameter counting
    - Proper AMP handling for Gumbel-Softmax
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
        
        # 1. IMPROVED Projection layers with adaptive GroupNorm
        self.project_gr = nn.Sequential(
            nn.Conv2d(gr_ch, unified_channels, kernel_size=1),
            nn.GroupNorm(unified_groups, unified_channels),  # Adaptive groups
            nn.ReLU()
        )
        self.project_gg = nn.Sequential(
            nn.Conv2d(gg_ch, unified_channels, kernel_size=1),
            nn.GroupNorm(unified_groups, unified_channels),  # Adaptive groups
            nn.ReLU()
        )
        self.project_gp = nn.Sequential(
            nn.Conv2d(gp_ch, unified_channels, kernel_size=1),
            nn.GroupNorm(unified_groups, unified_channels),  # Adaptive groups
            nn.ReLU()
        )
        
        # 2. Router (BatchNorm stays in train mode as suggested)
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
        
        # IMPROVEMENT 3: Parameter sanity print
        self._print_parameter_info()
    
    def _print_parameter_info(self):
        """Print trainable parameter information."""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        print(f"✅ Ensemble Parameter Info:")
        print(f"   Total parameters: {total_params:,}")
        print(f"   Trainable parameters: {trainable_params:,}")
        print(f"   Trainable percentage: {100 * trainable_params / total_params:.2f}%")
        
        # Break down by component
        router_params = sum(p.numel() for p in self.router.parameters())
        proj_params = sum(p.numel() for m in [self.project_gr, self.project_gg, self.project_gp] for p in m.parameters())
        head_params = sum(p.numel() for p in self.prediction_head.parameters())
        
        print(f"   - Router: {router_params:,}")
        print(f"   - Projections: {proj_params:,}")
        print(f"   - Prediction head: {head_params:,}")

    def forward(self, x_rgbd, expert_features_dict):
        """Forward pass with proper AMP handling for Gumbel-Softmax."""
        # 1. Project expert features
        f_gr = self.project_gr(expert_features_dict['gr'])
        f_gg = self.project_gg(expert_features_dict['gg'])
        f_gp = self.project_gp(expert_features_dict['gp'])
        
        # 2. Context-aware routing
        routing_logits = self.router(x_rgbd)
        target_size = f_gr.shape[2:]

        f_gr = F.interpolate(f_gr, size=target_size, mode='bilinear', align_corners=False)
        f_gg = F.interpolate(f_gg, size=target_size, mode='bilinear', align_corners=False) 
        f_gp = F.interpolate(f_gp, size=target_size, mode='bilinear', align_corners=False)

        routing_logits = F.interpolate(routing_logits, size=target_size, mode='bilinear', align_corners=False)
        
        # 3. IMPROVEMENT 5: Proper AMP handling for Gumbel-Softmax
        if self.use_hard_routing and self.training:
            with torch.cuda.amp.autocast(enabled=False):
                gates = F.gumbel_softmax(routing_logits.float(), tau=self.tau, dim=1, hard=True).to(routing_logits.dtype)
        else:
            gates = F.softmax(routing_logits, dim=1)
        
        # 4. Feature fusion
        stacked_features = torch.stack([f_gr, f_gg, f_gp], dim=1)
        if self.use_hard_routing:
            fused_features = (gates.unsqueeze(2) * stacked_features).sum(1)
        else:
            fused_features = torch.einsum('b e c h w, b e h w -> b c h w', stacked_features, gates)
        
        # 5. Final prediction
        final_prediction = self.prediction_head(fused_features)
    
        return final_prediction, routing_logits, gates

    def compute_loss(self, x_rgbd, y_true, adapted_experts, epochs=0, total_epochs=0, lambda_router=0.1, lambda_balance=0.01):
        """
        OPTIMIZED loss computation with direct expert forward passes.
        """
        # 1. IMPROVEMENT 1: Direct expert forward passes instead of compute_loss
        expert_features_dict = {}
        expert_preds_list = []
        
        with torch.no_grad():
            for name, expert in adapted_experts.items():
                # Feature extraction (no gradients)
                expert_features_dict[name] = expert.get_features(x_rgbd)
                
                # IMPROVEMENT 1: Direct forward pass instead of compute_loss
                expert_pred = expert(x_rgbd)  # Much faster!
                
                # Handle different expert output formats
                if isinstance(expert_pred, dict):
                    # If expert returns dict like {'pos': ..., 'cos': ..., 'sin': ..., 'width': ...}
                    pred_map = torch.cat([expert_pred['pos'], expert_pred['cos'], 
                                        expert_pred['sin'], expert_pred['width']], dim=1)
                elif isinstance(expert_pred, (list, tuple)):
                    # If expert returns list/tuple of tensors
                    pred_map = torch.cat(expert_pred, dim=1)
                else:
                    # If expert returns single tensor [B, 4, H, W]
                    pred_map = expert_pred
                
                expert_preds_list.append(pred_map)
        
        # 2. Forward pass
        final_prediction, routing_logits, gates = self.forward(x_rgbd, expert_features_dict)
        
        # 3. Main task loss
        gt_map = torch.cat(y_true, dim=1)
        loss_main = F.mse_loss(final_prediction, gt_map)
        
        # 4. IMPROVEMENT 2: Simplified auxiliary router loss (no redundant detach)
        expert_preds = torch.stack(expert_preds_list, dim=1)
        per_expert_error = ((expert_preds - gt_map.unsqueeze(1))**2).mean(dim=2)  # No .detach() needed
        best_expert_per_pixel = per_expert_error.argmin(dim=1)
        
        target_for_router = F.interpolate(
            best_expert_per_pixel.float().unsqueeze(1), 
            size=routing_logits.shape[2:], 
            mode='nearest'
        ).long().squeeze(1)
        
        loss_router = F.cross_entropy(routing_logits, target_for_router)
        
        # 5. Load balancing loss
        usage = gates.float().mean(dim=[0, 2, 3])
        loss_balance = (usage * (usage + 1e-8).log()).sum()
        
        # 6. Combined loss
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
    IMPROVEMENT: More detailed shape verification with channel detection.
    """
    print("=== DETAILED Expert Feature Shape Verification ===")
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
    IMPROVEMENT 4: Comprehensive smoke test as suggested in review.
    """
    print("=== SMOKE TEST ===")
    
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
    
    # Test ensemble forward pass
    print("2. Testing ensemble forward pass...")
    model.eval()
    with torch.no_grad():
        out, logits, gates = model(dummy, expert_features)
        print(f"   Output shape: {out.shape}")  # Should be (2, 4, 300, 300)
        print(f"   Logits shape: {logits.shape}")
        print(f"   Gates shape: {gates.shape}")
        
        # Check gate balance
        usage = gates.mean(dim=[0, 2, 3])
        print(f"   Expert usage: {usage}")  # Should be ~[0.33, 0.33, 0.33]
        
        # Check output ranges
        print(f"   Output range: [{out.min():.3f}, {out.max():.3f}]")
    
    print("✅ Smoke test passed!")
    return True


# Memory optimization helper
class FeatureCacher:
    """
    OPTIONAL: Cache expert features to disk for speed-up as suggested.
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