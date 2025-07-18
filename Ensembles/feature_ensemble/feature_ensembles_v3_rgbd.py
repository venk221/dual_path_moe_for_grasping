# champion_cross_attention_ensemble.py (Final Polished Version)
import math, os, logging
from tqdm import tqdm
import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format='%(asctime)s  %(levelname)s  %(message)s')

# ... (ExpertAdapter and CrossAttentionRouter are perfect as you wrote them) ...
class ExpertAdapter(nn.Module):
    def __init__(self, base_model, hook_layer):
        super().__init__()
        self.base_model = base_model
        for p in base_model.parameters(): p.requires_grad = False
        self.feature = None
        dict(base_model.named_modules())[hook_layer].register_forward_hook(self._hook)
    def _hook(self, *a): self.feature = a[-1]
    def forward(self, x): return self.base_model(x)
    @torch.no_grad()
    def get_features(self, x): self.base_model.eval(); _ = self.base_model(x); return self.feature

class CrossAttentionRouter(nn.Module):
    def __init__(self, d, n_exp, heads=4, drop=0.1):
        super().__init__()
        self.mha  = nn.MultiheadAttention(d, heads, drop, batch_first=True)
        self.ffn  = nn.Sequential(nn.Linear(d, d*2), nn.GELU(), nn.Linear(d*2, d))
        self.n1   = nn.LayerNorm(d); self.n2 = nn.LayerNorm(d)
        self.to_l = nn.Linear(d, n_exp)
    def forward(self, q, k_stack):
        B,N,HW,C = k_stack.shape
        kv = k_stack.permute(0,2,1,3).reshape(B, HW*N, C)
        a,_ = self.mha(q, kv, kv)
        x = self.n1(q + a); x = self.n2(x + self.ffn(x))
        H = W = int(math.sqrt(HW))
        return self.to_l(x).permute(0,2,1).reshape(B, N, H, W)


class CrossAttentionEnsemble_v2(nn.Module):
    def __init__(self, gr=128, gg=8, gp=32, d=64, n_exp=3, tau=2.0, **kw):
        super().__init__()
        self.n_exp, self.t0, self.t1 = n_exp, tau, 0.5
        self.total_steps = kw.get('total_training_steps', 100_000)
        g = lambda c: nn.Sequential(nn.Conv2d(c, d, 1), nn.GroupNorm(min(32,d//2 or 1), d), nn.ReLU())
        self.proj_gr, self.proj_gg, self.proj_gp = g(gr), g(gg), g(gp)
        self.query_enc = nn.Sequential(
            nn.Conv2d(d*n_exp, d*2, 3, 1, 1),
            nn.GroupNorm(min(32,d), d*2), nn.ReLU(),
            nn.Conv2d(d*2, d, 1)
        )
        self.router = CrossAttentionRouter(d, n_exp)
        self.alpha  = nn.Parameter(torch.tensor(0.3))
        self.pred   = nn.Sequential(
            nn.Conv2d(d, d*2, 3, 1, 1), nn.BatchNorm2d(d*2), nn.ReLU(),
            nn.Conv2d(d*2, 4, 1), nn.Upsample((300,300), mode='bilinear', align_corners=False)
        )
        self.step = 0; self.use_hard = False
        logger.info(f'Champion params: {sum(p.numel() for p in self.parameters() if p.requires_grad):,}')

    def _tau(self):
        prog = min(1., self.step / (0.5*self.total_steps))
        return self.t0 - prog*(self.t0-self.t1)
        
    def forward(self, x_rgbd, feats):
        f_gr = self.proj_gr(feats['gr'])
        tgt  = f_gr.shape[2:]
        f_gg = F.interpolate(self.proj_gg(feats['gg']), tgt); f_gp = F.interpolate(self.proj_gp(feats['gp']), tgt)
        q    = self.query_enc(torch.cat([f_gr, f_gg, f_gp],1))
        B,C,H,W = q.shape
        qf   = q.flatten(2).permute(0,2,1)
        stack= torch.stack([f_gr, f_gg, f_gp],1)
        logits_local = self.router(qf, stack.flatten(3).permute(0,1,3,2))
        logits_global = logits_local.mean((2,3), keepdim=True)
        logits = torch.sigmoid(self.alpha)*logits_global + (1-torch.sigmoid(self.alpha))*logits_local
        
        # Determine gates based on training/eval mode
        if self.training:
            # use_hard is controlled by the training loop for warm-up
            gates = F.gumbel_softmax(logits, tau=self._tau(), dim=1, hard=self.use_hard)
        else:
            # Use standard softmax for deterministic inference
            gates = F.softmax(logits, dim=1)
            
        fused = (gates.unsqueeze(2)*stack).sum(1)
        return self.pred(fused), logits, gates

    def compute_loss(self, x_rgbd, y_true, adapted_experts, expert_features_dict, epoch=0, total_epochs=0, **kw):
        final_prediction, logits, gates = self.forward(x_rgbd, expert_features_dict)
        gt   = torch.cat(y_true,1)
        
        # --- Main Pixel-wise Loss ---
        mask_kernel = kw.get('mask_kernel',5)
        mask = (gt[:,0:1]>0).float()
        mask = F.max_pool2d(mask, mask_kernel, 1, mask_kernel//2)
        denom= mask.sum()+1e-8
        pr_pos,pr_cos,pr_sin,pr_wid = final_prediction.split(1,1)
        gt_pos,gt_cos,gt_sin,gt_wid = gt.split(1,1)
        l_pos = F.mse_loss(pr_pos*mask, gt_pos*mask, reduction='sum')/denom
        ang_e = 1-(pr_cos*gt_cos+pr_sin*gt_sin); l_ang=(ang_e*mask).sum()/denom
        l_wid = F.mse_loss(pr_wid, gt_wid)
        loss_main = 4*l_pos + l_ang + 0.05*l_wid
        
        # --- Soft Oracle Router Loss ---
        with torch.no_grad():
            expert_preds_list = []
            for expert_model in adapted_experts.values():
                pred = expert_model(x_rgbd)
                if isinstance(pred, dict):
                    pred_map = torch.cat(list(pred.values()), dim=1)
                elif isinstance(pred, (list, tuple)):
                    pred_map = torch.cat(pred, dim=1)
                elif isinstance(pred, torch.Tensor) and pred.ndim == 4:
                    pred_map = pred
                else:
                    raise TypeError(f"Unsupported expert output type: {type(pred)}")
                
                expert_preds_list.append(pred_map)
                
            ep = torch.stack(expert_preds_list, dim=1)
            resized_mask = F.interpolate(mask, size=ep.shape[3:], mode='nearest')
            per_expert_error = (((ep - gt.unsqueeze(1))**2) * resized_mask.unsqueeze(1)).mean(dim=2)
            best_expert_per_pixel = per_expert_error.argmin(dim=1)
            
            # Target map for the router
            target_for_router = F.interpolate(
                best_expert_per_pixel.float().unsqueeze(1), 
                size=logits.shape[2:], # Use the logits shape!
                mode='nearest'
            ).long().squeeze(1)
        loss_router = F.cross_entropy(logits, target_for_router)
        # kl_loss = F.kl_div(F.log_softmax(logits.mean((2,3)),1), soft, reduction='batchmean')
        
        # --- Regularizers ---
        usage = gates.mean((0,2,3))
        balance_loss = F.mse_loss(usage, torch.full_like(usage,1/self.n_exp))*min(1.,epoch/20.)
        
        # --- FIXED Entropy Loss ---
        # `gates` is already a probability distribution from softmax/gumbel_softmax.
        # No need to apply another softmax.
        entropy_loss = -(gates * (gates+1e-8).log()).sum(1).mean()
        
        # --- Total Loss ---
        total= loss_main \
             + kw.get('lambda_router',0.1) * loss_router \
             + kw.get('lambda_balance',0.01) * balance_loss \
             - kw.get('lambda_entropy',0.0) * entropy_loss
             
        return {'loss':total,
                'pred': {
                    'pos': pr_pos,
                    'cos': pr_cos,
                    'sin': pr_sin,
                    'width': pr_wid
                },
                'losses':{'main':loss_main.item(),'router':loss_router.item(),'balance':balance_loss.item(),'entropy':entropy_loss.item()},
                'metrics':{'usage':usage.detach()}}

    def set_training_step(self,s): self.step=s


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
    UPDATED smoke test for the Champion/v2 model.
    It now accepts adapted_experts to create the correct dummy feature dictionary.
    """
    logger.info("🚀 Running Smoke Test for Champion/v2 Ensemble 🚀")
    model.to(device).eval()
    try:
        gr_ch = model.proj_gr[0].in_channels
        gg_ch = model.proj_gg[0].in_channels
        gp_ch = model.proj_gp[0].in_channels
        num_experts = model.n_exp
    except AttributeError:
        logger.error("Smoke test failed: The provided model does not seem to be a Champion/v2 model (missing proj_gr or n_exp attributes).")
        raise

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