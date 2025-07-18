# Ensembles/feature_ensemble/feature_ensembles_hcp.py
# ===================================================
# Hybrid-Context-Pixel (HCP) Ensemble - Final Polished Version
# ---------------------------------------------------
# • Implements all final reviewer recommendations
# • Uses a powerful pixel-wise oracle for training
# • Includes a decaying mixer regularization schedule
# • Robust, clean, and ready for production training
# ===================================================

from __future__ import annotations
import torch, torch.nn as nn, torch.nn.functional as F
from typing import Dict, Tuple
import logging
logger = logging.getLogger(__name__)

# ─────────────────────────  ExpertAdapter  ─────────────────────────
class ExpertAdapter(nn.Module):
    """Wraps a frozen expert to extract features and final predictions."""
    def __init__(self, base_model: nn.Module, feat_layer: str):
        super().__init__()
        self.base = base_model.eval()
        for p in self.base.parameters(): p.requires_grad_(False)
        self._feat = None
        hook_fn = lambda _m,_i,o: setattr(self,'_feat',o)
        try:
            dict(self.base.named_modules())[feat_layer].register_forward_hook(hook_fn)
        except KeyError: raise KeyError(f"Layer '{feat_layer}' not found")

    @torch.no_grad()
    def get_features(self, x): self.base(x); return self._feat

    @torch.no_grad()
    def get_pred_map(self, x):
        out = self.base(x)
        if isinstance(out, dict):
            return torch.cat([out[k] for k in ('pos','cos','sin','width')], 1)
        return torch.cat(out, 1) if isinstance(out,(list,tuple)) else out

# ─────────────────────────  HCPRouter  ─────────────────────────────
class HCPRouter(nn.Module):
    """Hybrid router with pixel, context, and image-conditioned mixer branches."""
    def __init__(self, in_ch:int, num_exp:int, hid:int=128):
        super().__init__()
        self.pixel = nn.Sequential(
            nn.Conv2d(in_ch,hid,3,1,1,bias=False), nn.GroupNorm(8,hid),
            nn.ReLU(inplace=True), nn.Conv2d(hid,num_exp,1)
        )
        self.q=nn.Conv2d(in_ch,hid,1); self.k=nn.Conv2d(in_ch,hid,1); self.v=nn.Conv2d(in_ch,hid,1)
        self.pool=nn.AdaptiveAvgPool2d(1)
        self.ctx_head=nn.Sequential(nn.Conv2d(hid,hid,1),nn.ReLU(),nn.Conv2d(hid,num_exp,1))
        self.scale = hid**-0.5
        self.mixer = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Conv2d(in_ch, hid//4, 1),
            nn.ReLU(inplace=True), nn.Conv2d(hid//4, 2, 1), nn.Tanh()
        )

    def forward(self,x)->Tuple[torch.Tensor,torch.Tensor,torch.Tensor]:
        B,_,H,W = x.shape
        pix_logits = self.pixel(x)
        q=self.q(self.pool(x)).view(B,-1,1); k=self.k(x).view(B,-1,H*W); v=self.v(x).view(B,-1,H*W)
        attn = torch.softmax((q.transpose(1,2)@k)*self.scale,-1)
        ctx = (attn@v.transpose(1,2)).transpose(1,2).view(B,-1,1,1)
        glob_logits = self.ctx_head(ctx).expand(-1,-1,H,W)
        α,β = self.mixer(x).chunk(2,1)
        w_g,w_p = torch.sigmoid(α), torch.sigmoid(β)
        logits = w_g*glob_logits + w_p*pix_logits
        return logits, w_g.detach(), w_p.detach()

# ────────────────────────  HCP_Ensemble  ───────────────────────────
class HCP_Ensemble(nn.Module):
    """Top-level ensemble model using the HCPRouter."""
    def __init__(self, gr_ch:int, gg_ch:int, gp_ch:int,
                 unified:int=256, hid:int=128, drop:float=0.1):
        super().__init__()
        self.proj_gr=self._proj(gr_ch,unified); self.proj_gg=self._proj(gg_ch,unified); self.proj_gp=self._proj(gp_ch,unified)
        self.gr_s=nn.Parameter(torch.ones(1,unified,1,1)); self.gg_s=nn.Parameter(torch.ones(1,unified,1,1)); self.gp_s=nn.Parameter(torch.ones(1,unified,1,1))
        self.router = HCPRouter(unified*3, 3, hid)
        self.head = nn.Sequential(
            nn.Conv2d(unified,32,3,1,1), nn.ReLU(inplace=True), nn.Dropout(drop),
            nn.Conv2d(32,4,1), nn.Upsample(size=(300,300), mode='bilinear', align_corners=False)
        )
        self.register_buffer('target_use', torch.tensor([0.5,0.3,0.2]))

    @staticmethod
    def _proj(i,o):
        groups = max(1, min(8, o // 8))
        return nn.Sequential(nn.Conv2d(i,o,1,bias=False), nn.GroupNorm(groups,o), nn.ReLU(inplace=True))

    def forward(self, f:Dict[str,torch.Tensor]):
        g=self.proj_gr(f['gr'])*self.gr_s; gg=self.proj_gg(f['gg'])*self.gg_s; gp=self.proj_gp(f['gp'])*self.gp_s
        tgt=g.shape[2:];
        if gg.shape[2:]!=tgt: gg=F.interpolate(gg,size=tgt,mode='bilinear',align_corners=False)
        if gp.shape[2:]!=tgt: gp=F.interpolate(gp,size=tgt,mode='bilinear',align_corners=False)
        logits,wg,wp = self.router(torch.cat([g,gg,gp],1))
        gates = F.softmax(logits,1)
        fused = (torch.stack([g,gg,gp],1)*gates.unsqueeze(2)).sum(1)
        
        return self.head(fused), gates, logits, wg, wp
    
    def set_training_step(self, step):
        self.training_step = step

    def compute_loss(self, x_rgbd, y_true, adapted_experts:Dict[str,ExpertAdapter],
                     epoch:int, total_epochs:int, mix_coef:float=0.05):
        with torch.no_grad():
            feats = {n:e.get_features(x_rgbd) for n,e in adapted_experts.items()}
        
        pred,gates,logits,wg,wp = self.forward(feats)
        gt = torch.cat(y_true,1)
        main = F.mse_loss(pred, gt)

        with torch.no_grad():
            preds = torch.stack([adapted_experts['gr'].get_pred_map(x_rgbd),
                                 adapted_experts['gg'].get_pred_map(x_rgbd),
                                 adapted_experts['gp'].get_pred_map(x_rgbd)],1)
            per_pix_err = ((preds - gt.unsqueeze(1))**2).mean(2)
            target = F.interpolate(per_pix_err.argmin(1, keepdim=True).float(),
                                   size=logits.shape[2:], mode='nearest').long().squeeze(1)
        oracle = F.cross_entropy(logits, target)

        usage  = gates.mean([0,2,3])
        kld    = F.kl_div(torch.log(usage+1e-8), self.target_use.to(usage), reduction='batchmean')
        mix    = ((wg-0.5).abs()+(wp-0.5).abs()).mean()
        warm = min(1., (epoch+1)/(total_epochs*0.15))
        final_mix_coef = mix_coef * (1.0 - warm)
        loss = main + (0.25*warm*oracle) + (0.05*warm*kld) + (final_mix_coef*mix)
        with torch.no_grad(): gate_entropy = -(gates * torch.log(gates + 1e-8)).sum(1).mean().item()
        
        return {'loss':loss, 'pred':{'pos':pred[:,0:1],'cos':pred[:,1:2],'sin':pred[:,2:3],'width':pred[:,3:4]}, 'metrics':{'main':main.item(),'oracle':oracle.item(),'kld':kld.item(),'mix_reg':mix.item(),'gate_entropy':gate_entropy,'w_g':wg.mean().item(),'w_p':wp.mean().item(),'usage':usage.detach()}}


# ────────────────────── helpers / factory / smoke test ─────────────
def verify_expert_shapes(adapt:Dict[str,ExpertAdapter], sample):
    ch={}; logger.info("🔎 Verifying expert feature shapes…")
    for n,e in adapt.items(): ch[n]=e.get_features(sample).shape[1]; logger.info(f"  • {n}: {ch[n]} channels")
    return ch

def create_ensemble(chan:Dict[str,int], **kwargs):
    return HCP_Ensemble(chan['gr'], chan['gg'], chan['gp'], **kwargs)

def smoke_test(model:HCP_Ensemble, adapt, dev='cuda'):
    logger.info(f"🚀 Smoke-testing HCP_Ensemble on {dev}…")
    try:
        model.to(dev).train()
        x=torch.randn(2,4,300,300,device=dev); y=[torch.rand_like(x[:,0:1]) for _ in range(4)]
        opt=torch.optim.Adam(model.parameters(),1e-4); out=model.compute_loss(x,y,adapt,1,10)
        out['loss'].backward(); opt.step(); logger.info(f"✅ Smoke-test successful. Loss: {out['loss'].item():.4f}")
    except Exception as e:
        logger.error(f"❌ SMOKE TEST FAILED: {e}", exc_info=True); raise e