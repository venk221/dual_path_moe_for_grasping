from .vmamba import VSSM
import torch
from torch import nn
import torch.nn.functional as F


class VMUNet(nn.Module):
    def __init__(self, 
                 input_channels=4, 
                 num_classes=64,
                 depths=[2, 2, 9, 2], 
                 depths_decoder=[2, 9, 2, 2],
                 drop_path_rate=0.2,
                 load_ckpt_path=None,
                 dims=[96, 192, 384, 768],
                 dims_decoder=[768, 384, 192, 96]                 
                ):
        super().__init__()

        self.load_ckpt_path = load_ckpt_path
        self.num_classes = num_classes

        self.vmunet = VSSM(in_chans=input_channels,
                           num_classes=num_classes,
                           depths=depths,
                           depths_decoder=depths_decoder,
                           drop_path_rate=drop_path_rate,
                           dims=dims,
                           dims_decoder=dims_decoder
                        )

        self.in_downsample = InConv(in_channels=input_channels)
        self.pos_output = OutConv(in_channels=num_classes, out_channels=1)
        self.width_output = OutConv(in_channels=num_classes, out_channels=1)
        self.sin_output = OutConv(in_channels=num_classes, out_channels=1)
        self.cos_output = OutConv(in_channels=num_classes, out_channels=1)
        
    
    def forward(self, x):
        x = self.in_downsample(x) #changed
        if x.size()[1] == 1:
            x = x.repeat(1,3,1,1)
        logits = self.vmunet(x)
        # print("Shape", logits.shape)
        
        pos_output = self.pos_output(logits)
        cos_output = self.cos_output(logits)
        sin_output = self.sin_output(logits)
        width_output = self.width_output(logits)

        return pos_output, cos_output, sin_output, width_output

    def compute_loss(self, xc, yc):
        y_pos, y_cos, y_sin, y_width = yc
        pos_pred, cos_pred, sin_pred, width_pred = self(xc)

        # p_loss = F.huber_loss(pos_pred, y_pos, delta=0.01)
        # cos_loss = F.huber_loss(cos_pred, y_cos, delta=0.01)
        # sin_loss = F.huber_loss(sin_pred, y_sin, delta=0.01)
        # width_loss = F.huber_loss(width_pred, y_width, delta=0.01)

        # p_loss = F.smooth_l1_loss(pos_pred, y_pos, beta=0.05)
        # cos_loss = F.smooth_l1_loss(cos_pred, y_cos, beta=0.05)
        # sin_loss = F.smooth_l1_loss(sin_pred, y_sin, beta=0.05)
        # width_loss = F.smooth_l1_loss(width_pred, y_width, beta=0.05)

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

    # def compute_loss(self, xc, yc):
    #     # Ground truth
    #     y_pos, y_cos, y_sin, y_width = yc
        
    #     # Predictions
    #     pos_pred, cos_pred, sin_pred, width_pred = self(xc)
        
    #     # Position and width losses
    #     p_loss = F.mse_loss(pos_pred, y_pos)
    #     width_loss = F.mse_loss(width_pred, y_width)
        
    #     # Angle loss
    #     # Compute the predicted and ground truth angles
    #     angle_pred = torch.atan2(sin_pred, cos_pred)  # atan2(sin, cos)
    #     angle_true = torch.atan2(y_sin, y_cos)
        
    #     # Compute the angular difference
    #     angle_loss = F.mse_loss(angle_pred, angle_true)
        
    #     # Combine all losses
    #     total_loss = p_loss + angle_loss + width_loss
        
    #     return {
    #         'loss': total_loss,
    #         'losses': {
    #             'p_loss': p_loss,
    #             'angle_loss': angle_loss,
    #             'width_loss': width_loss
    #         },
    #         'pred': {
    #             'pos': pos_pred,
    #             'cos': cos_pred,
    #             'sin': sin_pred,
    #             'width': width_pred
    #         }
    #     }
    
    def load_from(self):
        if self.load_ckpt_path is not None:
            model_dict = self.vmunet.state_dict()
            modelCheckpoint = torch.load(self.load_ckpt_path)
            pretrained_dict = modelCheckpoint['model']
            # 过滤操作
            new_dict = {k: v for k, v in pretrained_dict.items() if k in model_dict.keys()}
            model_dict.update(new_dict)
            # 打印出来，更新了多少的参数
            print('Total model_dict: {}, Total pretrained_dict: {}, update: {}'.format(len(model_dict), len(pretrained_dict), len(new_dict)))
            self.vmunet.load_state_dict(model_dict)

            not_loaded_keys = [k for k in pretrained_dict.keys() if k not in new_dict.keys()]
            print('Not loaded keys:', not_loaded_keys)
            print("encoder loaded finished!")

            model_dict = self.vmunet.state_dict()
            modelCheckpoint = torch.load(self.load_ckpt_path)
            pretrained_odict = modelCheckpoint['model']
            pretrained_dict = {}
            for k, v in pretrained_odict.items():
                if 'layers.0' in k: 
                    new_k = k.replace('layers.0', 'layers_up.3')
                    pretrained_dict[new_k] = v
                elif 'layers.1' in k: 
                    new_k = k.replace('layers.1', 'layers_up.2')
                    pretrained_dict[new_k] = v
                elif 'layers.2' in k: 
                    new_k = k.replace('layers.2', 'layers_up.1')
                    pretrained_dict[new_k] = v
                elif 'layers.3' in k: 
                    new_k = k.replace('layers.3', 'layers_up.0')
                    pretrained_dict[new_k] = v
            # 过滤操作
            new_dict = {k: v for k, v in pretrained_dict.items() if k in model_dict.keys()}
            model_dict.update(new_dict)
            # 打印出来，更新了多少的参数
            print('Total model_dict: {}, Total pretrained_dict: {}, update: {}'.format(len(model_dict), len(pretrained_dict), len(new_dict)))
            self.vmunet.load_state_dict(model_dict)
            
            # 找到没有加载的键(keys)
            not_loaded_keys = [k for k in pretrained_dict.keys() if k not in new_dict.keys()]
            print('Not loaded keys:', not_loaded_keys)
            print("decoder loaded finished!")


class OutConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(OutConv, self).__init__()

        self.pool1 = nn.AdaptiveMaxPool2d((275, 275))
        self.residual_block1 = ResidualBlock(in_channels, in_channels)

        self.pool2 = nn.AdaptiveMaxPool2d((300, 300))

        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        x = self.pool1(x)
        x = self.residual_block1(x)
        x = self.pool2(x)
        x = self.conv(x)
        
        return x

class InConv(nn.Module):
    def __init__(self, in_channels):
        super(InConv, self).__init__()
        self.pool1 = nn.AdaptiveMaxPool2d((275, 275))
        self.residual_block1 = ResidualBlock(in_channels, in_channels)

        self.pool2 = nn.AdaptiveMaxPool2d((256, 256))

    def forward(self, x):
        x = self.pool1(x)
        x = self.residual_block1(x)
        x = self.pool2(x)

        return x

class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)

        out += identity
        out = self.relu(out)

        return out

# img = torch.rand(16, 3, 256, 256).to("cuda")
# model = VMUNet(input_channels=3).to("cuda")
# y = model(img)
# print(y[0].shape)