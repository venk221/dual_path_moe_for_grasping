# models/factory.py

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
from Ensembles.feature_ensemble.feature_ensembles_v2 import (
      ImprovedOptimizedEnsemble, ExpertAdapter, verify_expert_shapes, smoke_test_ensemble as smoke_test_ioe
)

from Experts.GPNN.model import GatedPixelCNN
from Experts.Generative.models.ggcnn import GGCNN
from Experts.Residual.inference.models.grconvnet import GenerativeResnet

logger = logging.getLogger(__name__)

SPECIAL = {'CBAMEnsemble','HCP_Ensemble','CrossAttentionEnsemble_v2','SAGE_Net', 'ImprovedOptimizedEnsemble'}

def create_model(model_name,
                 input_channels,
                 img_h,
                 img_w,
                 logger_instance,
                 adapted_experts=None,
                 model_kwargs=None,
                 device=None):        
    if model_kwargs is None:
        model_kwargs = {}

    # default if caller forgot
    if device is None:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    logger.info(f"Adapted experts: {list(adapted_experts.keys()) if adapted_experts else None}")
    if adapted_experts:
        first = next(iter(adapted_experts.values()))
        device = next(first.parameters()).device

    if model_name in SPECIAL:
        if not adapted_experts:
            raise ValueError(f"Model {model_name} requires adapted_experts")
        sample = torch.randn(2, input_channels, img_h, img_w, device=device)
        detected = verify_expert_shapes(adapted_experts, sample)
        logger.info(f"Detected expert channels:============ {detected}")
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
        elif model_name == 'ImprovedOptimizedEnsemble':
            init_params = {
                'gr_jac_ch': detected.get('GRCNN_Jacquard'),
                'gg_jac_ch': detected.get('GGCNN_Jacquard'),
                'gp_jac_ch': detected.get('GPNN_Jacquard'),
                'gr_cor_ch': detected.get('GRCNN_Cornell'),
                'gg_cor_ch': detected.get('GGCNN_Cornell'),
                'gp_cor_ch': detected.get('GPNN_Cornell')
            }
            if any(v is None for v in init_params.values()):
                raise ValueError(f"One or more expert channels were not detected in 'detected' dict: {detected}")

            init_params.update(model_kwargs)
            net = ImprovedOptimizedEnsemble(**init_params)
            
            net = net.to(device) 
            smoke_test_ioe(net, adapted_experts, device)
            logger_instance.info(f"ImprovedOptimizedEnsemble has {sum(p.numel() for p in net.parameters() if p.requires_grad)} trainable parameters")
        else:  # SAGE_Net
            net = SAGE_Net(
                gr_jac_ch=detected['GGCNN_Jacquard'], gg_jac_ch=detected['GRCNN_Jacquard'], gp_jac_ch=detected['GPNN_Jacquard'],
                gr_cor_ch=detected['GGCNN_Cornell'], gg_cor_ch=detected['GRCNN_Cornell'], gp_cor_ch=detected['GPNN_Cornell'],
                **model_kwargs
            )
            smoke_test_sage(net, adapted_experts, device)
            logger_instance.info(f"SAGE_Net has {sum(p.numel() for p in net.parameters() if p.requires_grad)} trainable parameters")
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
    cls = None
    for generic_name, generic_class in generic.items():
        if generic_name in model_name:
            cls = generic_class
            break
    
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


def setup_expert_adapters(all_loaded_experts, device):
    """
    Creates and freezes expert adapters for ALL successfully loaded models.
    This version is dynamic and handles a dictionary of any number of experts.

    Args:
        all_loaded_experts (dict): Dictionary where keys are expert names 
                                   (e.g., 'GGCNN_Jacquard') and values are the loaded models.
        device (torch.device): The device to move adapters to.

    Returns:
        dict: A dictionary of adapter layers, with full expert names as keys.
    """
    ADAPTER_LAYER_MAP = {
        'GRCNN': 'res5',
        'GGCNN': 'conv3',
        'GPNN': '_head.2'
    }

    adapted = {}
    logger.info("--- Creating Expert Adapters ---")
    
    # Loop through all the models that were passed in.
    for expert_name, model in all_loaded_experts.items():
        if model is None:
            # Skip any models that failed to load.
            continue
        
        # Find the correct adapter type (e.g., 'GRCNN', 'GGCNN') from the full name.
        adapter_type = None
        for key in ADAPTER_LAYER_MAP.keys():
            if key in expert_name:
                adapter_type = key
                break

        if adapter_type:
            layer_name = ADAPTER_LAYER_MAP[adapter_type]
            # Create the adapter using the model and its specific layer name.
            # The key in the dictionary will be the full unique name, e.g., 'GGCNN_Jacquard'.
            adapted[expert_name] = ExpertAdapter(model, layer_name).to(device)
            logger.info(f"Adapter created for '{expert_name}' using layer '{layer_name}'.")
        else:
            logger.warning(f"Could not determine adapter type for '{expert_name}'. No adapter created.")

    # Freeze all created adapters.
    for name, adapter in adapted.items():
        for p in adapter.parameters():
            p.requires_grad = False
        logger.info(f"Adapter '{name}' frozen.")
        
    return adapted