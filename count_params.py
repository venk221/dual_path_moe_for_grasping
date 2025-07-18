import torch
import torch.nn as nn
from Ensembles.FullyGenerative.model import FGENN
from Ensembles.FullyGenerative.weighted_model import FGWENN
from Ensembles.Unet.model_01 import UNetENN
from Ensembles.Resnet34.model import GraspResnet34
from Ensembles.Unet_pp.Unet_3Plus import UNet_3Plus
from Ensembles.HiFormer.HiFormer import HiFormer
from Experts.Mamba.vmunet import VMUNet
# from Experts.STAMamba.unet.unet_stvit import UNet_STA
from Experts.STAVSSMamba.unet.unet_stvit import UNet_STA_Mamba
from Experts.STA_Unet.unet.unet_stvit import UNet_STA
from Experts.Generative.models.ggcnn import GGCNN
from Experts.Residual.inference.models.grconvnet import GenerativeResnet
from Experts.GPNN.model import GatedPixelCNN


def count_parameters(model):
    """
    Count the total number of parameters in a PyTorch model.
    Args:
        model (torch.nn.Module): The model to analyze.
    Returns:
        dict: A dictionary containing counts of trainable and non-trainable parameters.
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    non_trainable_params = total_params - trainable_params

    return {
        "total_params": total_params,
        "trainable_params": trainable_params,
        "non_trainable_params": non_trainable_params,
    }

# Example usage with a simple model
if __name__ == "__main__":
    # model = UNetENN(22)
    # model = UNet_3Plus(in_channels=22)
    # model = HiFormer(in_chans=22)
    # model = VMUNet(input_channels=22)
    # model = UNet_STA_Mamba(n_in=22)
    model = UNet_STA(n_in=22)
    param_counts = count_parameters(model)

    print(f"Total Parameters: {param_counts['total_params']}")
    print(f"Trainable Parameters: {param_counts['trainable_params']}")
    print(f"Non-trainable Parameters: {param_counts['non_trainable_params']}")
