import torch
import torch.nn as nn
from Ensembles.Unet.model_01 import UNetENN
from Ensembles.Resnet34.model import GraspResnet34

def count_trainable_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

unet = UNetENN(36)
resnet = GraspResnet34(36, (300,300))

unet_params = count_trainable_parameters(unet)
resnet_params = count_trainable_parameters(resnet)
print("Unet_params: ", unet_params)
print("resnet_params: ", resnet_params)
print(unet_params/resnet_params)