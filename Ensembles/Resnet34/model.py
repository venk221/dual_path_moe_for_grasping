import torch
from torch import nn
import torchvision.models as models
import torch.nn.functional as F

class GraspResnet34(nn.Module):
    def __init__(self, input_channels=36, output_size=(224, 224)):
        super(GraspResnet34, self).__init__()

        self.output_size = output_size  # Desired output size for upsampling

        # Load a pretrained ResNet34 model and modify the first layer
        self.resnet = models.resnet34(pretrained=False)
        self.resnet.conv1 = nn.Conv2d(
            in_channels=input_channels,
            out_channels=self.resnet.conv1.out_channels,
            kernel_size=self.resnet.conv1.kernel_size,
            stride=self.resnet.conv1.stride,
            padding=self.resnet.conv1.padding,
            bias=self.resnet.conv1.bias
        )
        # Remove the fully connected and average pooling layers
        self.resnet.fc = nn.Identity()
        self.resnet.avgpool = nn.Identity()

        # Add 1x1 convolutional layers for each output
        self.pos_output = nn.Conv2d(512, 1, kernel_size=1)
        self.cos_output = nn.Conv2d(512, 1, kernel_size=1)
        self.sin_output = nn.Conv2d(512, 1, kernel_size=1)
        self.width_output = nn.Conv2d(512, 1, kernel_size=1)

        # Upsampling layers to match the output size to the input size
        self.upsample = nn.Upsample(size=output_size, mode='bilinear', align_corners=True)

    def forward(self, x):
        # Pass through the modified ResNet (excluding FC and avgpool)
        x = self.resnet(x)
        x = x.view(-1, 512, 10, 10)

        # Generate the outputs and upsample them to the desired size
        pos_output = self.upsample(self.pos_output(x))
        cos_output = self.upsample(self.cos_output(x))
        sin_output = self.upsample(self.sin_output(x))
        width_output = self.upsample(self.width_output(x))

        return pos_output, cos_output, sin_output, width_output

    def compute_loss(self, xc, yc):
        y_pos, y_cos, y_sin, y_width = yc
        pos_pred, cos_pred, sin_pred, width_pred = self(xc)

        p_loss = F.mse_loss(pos_pred, y_pos)
        cos_loss = F.mse_loss(cos_pred, y_cos)
        sin_loss = F.mse_loss(sin_pred, y_sin)
        width_loss = F.mse_loss(width_pred, y_width)

        return {
            'loss': p_loss + cos_loss + sin_loss + width_loss,
            'losses': {
                'p_loss': p_loss,
                'cos_loss': cos_loss,
                'sin_loss': sin_loss,
                'width_loss': width_loss
            },
            'pred': {
                'pos': pos_pred,
                'cos': cos_pred,
                'sin': sin_pred,
                'width': width_pred
            }
        }
    
    def predict(self, xc):
        pos_pred, cos_pred, sin_pred, width_pred = self(xc)
        return {
            'pos': pos_pred,
            'cos': cos_pred,
            'sin': sin_pred,
            'width': width_pred
        }
