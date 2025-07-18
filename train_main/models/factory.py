import torch
import logging
import inspect

from Ensembles.FullyGenerative.model import FGENN
from Ensembles.Unet.model_01 import UNetENN
from Ensembles.Unet_pp.Unet_3Plus import UNet_3Plus
from Ensembles.HiFormer.HiFormer import HiFormer
from Ensembles.TransUnet.networks.vit_seg_modeling import VisionTransformer as Trans_Vit, CONFIGS
from Ensembles.feature_ensemble.feature_ensembles_v6 import (
    create_ensemble as create_cbam_ensemble, smoke_test_ensemble as smoke_test_cbam
)
from Ensembles.feature_ensemble.feature_ensembles_hcp import (
    create_ensemble as create_hcp_ensemble, smoke_test as smoke_test_hcp
)
from Ensembles.feature_ensemble.feature_ensembles_v3_rgbd import (
    CrossAttentionEnsemble_v2, smoke_test_ensemble as smoke_test_ca_v2
)
from Ensembles.feature_ensemble.feature_ensembles_sagenet import (
    SAGE_Net, smoke_test_ensemble as smoke_test_sage
)
from Ensembles.feature_ensemble.feature_ensembles_v2 import ExpertAdapter, verify_expert_shapes

from Experts.GPNN.model import GatedPixelCNN
from Experts.Generative.models.ggcnn import GGCNN
from Experts.Residual.inference.models.grconvnet import GenerativeResnet

logger = logging.getLogger(__name__)

SPECIAL = {'CBAMEnsemble','HCP_Ensemble','CrossAttentionEnsemble_v2','SAGE_Net'}

def create_model(model_name, input_channels, img_h, img_w, logger_instance,
                 adapted_experts=None, model_kwargs=None):
    if model_kwargs is None: model_kwargs = {}
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if adapted_experts:
        first = next(iter(adapted_experts.values()))
        device = next(first.parameters()).device

    if model_name in SPECIAL:
        if not adapted_experts:
            raise ValueError(f"Model {model_name} requires adapted_experts")
        sample = torch.randn(2, input_channels, img_h, img_w, device=device)
        detected = verify_expert_shapes(adapted_experts, sample)
        logger_instance.info(f"Detected expert channels: {detected}")
        if model_name == 'CBAMEnsemble':
            net = create_cbam_ensemble(
                expert_channels=detected,
                unified_channels=model_kwargs.get('unified_channels',64),
                router_hidden_dim=model_kwargs.get('router_hidden_dim',128)
            )
            smoke_test_cbam(net, adapted_experts, device)
        elif model_name == 'HCP_Ensemble':
            net = create_hcp_ensemble(
                chan=detected,
                unified=model_kwargs.get('unified_channels',64),
                hid=model_kwargs.get('router_hidden_dim',128)
            )
            smoke_test_hcp(net, adapted_experts, device)
        elif model_name == 'CrossAttentionEnsemble_v2':
            net = CrossAttentionEnsemble_v2(
                gr=detected['gr'], gg=detected['gg'], gp=detected['gp'],
                d=model_kwargs.get('unified_channels',64),
                **model_kwargs
            )
            smoke_test_ca_v2(net, adapted_experts, device)
        else:  # SAGE_Net
            net = SAGE_Net(
                gr_ch=detected['gr'], gg_ch=detected['gg'], gp_ch=detected['gp'],
                **model_kwargs
            )
            smoke_test_sage(net, adapted_experts, device)
        return net.to(device)

    generic = {
        'FGENN': FGENN,
        'UNetENN': UNetENN,
        'GRCNN': GenerativeResnet,
        'GPNN': GatedPixelCNN,
        'GGCNN': GGCNN,
        'HiFormer': HiFormer,
        'UNet_3Plus': UNet_3Plus,
        'TransUnet': Trans_Vit,
    }
    cls = generic.get(model_name)
    if cls is None:
        raise ValueError(f"Unknown model: {model_name}")

    init_kwargs = dict(model_kwargs)
    init_kwargs['input_channels'] = input_channels
    if model_name == 'TransUnet':
        cfg = CONFIGS.get('R50-ViT-B_16', list(CONFIGS.values())[0])
        cfg.n_classes = 4
        init_kwargs['config'] = cfg
        init_kwargs['img_size'] = img_h
    sig = inspect.signature(cls.__init__)
    if 'in_channels' in sig.parameters:
        init_kwargs['in_channels'] = init_kwargs.pop('input_channels')
    elif 'in_chans' in sig.parameters:
        init_kwargs['in_chans'] = init_kwargs.pop('input_channels')
    valid = {k:v for k,v in init_kwargs.items() if k in sig.parameters}
    net = cls(**valid)
    logger_instance.info(f"Initialized {model_name} with {valid}")
    return net.to(device)


def setup_expert_adapters(ggcnn_model, grcnn_model, gpnn_model, device):
    adapted = {}
    if grcnn_model: adapted['gr'] = ExpertAdapter(grcnn_model, 'res5').to(device)
    if ggcnn_model: adapted['gg'] = ExpertAdapter(ggcnn_model, 'conv3').to(device)
    if gpnn_model: adapted['gp'] = ExpertAdapter(gpnn_model, '_head.2').to(device)
    for name, adapter in adapted.items():
        for p in adapter.parameters(): p.requires_grad = False
        logger.info(f"Adapter '{name}' frozen.")
    return adapted