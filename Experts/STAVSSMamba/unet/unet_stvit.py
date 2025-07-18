import torch
import torch.nn as nn
from .stvit import BasicLayer
import torch.nn.functional as F
import numpy as np
import os

""" Convolutional block:
    It follows a two 3x3 convolutional layer, each followed by a batch normalization and a relu activation.
"""
class conv_block(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()

        self.conv1 = nn.Conv2d(in_c, out_c, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(out_c)

        self.conv2 = nn.Conv2d(out_c, out_c, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_c)

        self.relu = nn.ReLU()
        # self.gelu = nn.GELU()

    def forward(self, inputs):
        x = self.conv1(inputs)
        x = self.bn1(x)
        x = self.relu(x)
        # x = self.gelu(x)
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu(x)
        # x = self.gelu(x)
        return x

""" Encoder block:
    It consists of an conv_block followed by a max pooling.
    Here the number of filters doubles and the height and width half after every block.
"""
class encoder_block(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()

        self.conv = conv_block(in_c, out_c)
        self.pool = nn.MaxPool2d((2, 2))

    def forward(self, inputs):
        x = self.conv(inputs)
        p = self.pool(x)

        return x, p

""" Decoder block:
    The decoder block begins with a transpose convolution, followed by a concatenation with the skip
    connection from the encoder block. Next comes the conv_block.
    Here the number filters decreases by half and the height and width doubles.
"""
class decoder_block(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()

        self.up = nn.ConvTranspose2d(in_c, out_c, kernel_size=2, stride=2, padding=0)
        self.conv = conv_block(out_c+out_c, out_c)

    def forward(self, inputs, skip):
        x = self.up(inputs)
        x = torch.cat([x, skip], axis=1)
        x = self.conv(x)

        return x

class decoder_block_w_attn(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()

        self.up = nn.ConvTranspose2d(in_c, out_c, kernel_size=2, stride=2, padding=0)
        self.att = AttentionBlock(gate_channels=out_c, inter_channels=out_c // 2, in_channels=out_c)
        self.conv = conv_block(out_c + out_c, out_c)

    def forward(self, inputs, skip):
        x = self.up(inputs)
        x = self.att(x, skip)
        x = torch.cat([x, skip], axis=1)
        x = self.conv(x)

        return x
    
class decoder_block_svit(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()

        # self.up = nn.ConvTranspose2d(in_c, out_c, kernel_size=2, stride=2, padding=0)
        self.conv = conv_block(in_c+in_c, out_c)

    def forward(self, inputs, skip):
        # x = self.up(inputs)
        x = torch.cat([inputs, skip], axis=1)
        x = self.conv(x)

        return x

class AttentionBlock(nn.Module):
    def __init__(self, gate_channels, inter_channels, in_channels):
        super(AttentionBlock, self).__init__()
        self.W_g = nn.Sequential(
            nn.Conv2d(gate_channels, inter_channels, kernel_size=1),
            nn.BatchNorm2d(inter_channels)
        )
        self.W_x = nn.Sequential(
            nn.Conv2d(in_channels, inter_channels, kernel_size=1),
            nn.BatchNorm2d(inter_channels)
        )
        self.psi = nn.Sequential(
            nn.Conv2d(inter_channels, 1, kernel_size=1),
            nn.Sigmoid()
        )

    def forward(self, g, x):
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        psi = self.psi(F.relu(g1 + x1, inplace=True))
        return x * psi
    
class UNet_STA_Mamba(nn.Module):
    def __init__(self, n_in, latent_dim=64):
        super().__init__()

        # 3 and 4
        # # """ Encoder """
        self.e1 = encoder_block(n_in, 64)
        self.e_svl1 = BasicLayer(num_layers=1,
                               dim=[64,64],  
                               mamba_dim=32,                            
                               n_iter=1,
                               stoken_size=[4,4],                                                       
                               num_heads=2
                            )
        self.e2 = encoder_block(64, 128)
        self.e_svl2 = BasicLayer(num_layers=2,
                               dim=[128,128],
                               mamba_dim=32,                              
                               n_iter=1,
                               stoken_size=[2,2],                                                       
                               num_heads=4
                            )
        self.e3 = encoder_block(128, 256)
        self.e_svl3 = BasicLayer(num_layers=3,
                               dim=[256,256],    
                               mamba_dim=32,                          
                               n_iter=1,
                               stoken_size=[1,1],                                                       
                               num_heads=8
                            )
        self.e4 = encoder_block(256, 512)
        self.e_svl4 = BasicLayer(num_layers=4,
                               dim=[512,512], 
                               mamba_dim=16,                             
                               n_iter=1,
                               stoken_size=[1,1],                                                       
                               num_heads=16
                            )

        """ Bottleneck """
        self.b = conv_block(512, 1024)
        # self.b = conv_block(256, 512)

        """ Decoder """
        self.d1 = decoder_block(1024, 512)
        # self.d1 = decoder_block_w_attn(1024,512)
        self.d_svl1 = BasicLayer(num_layers=4,
                               dim=[512,512],
                               mamba_dim=32,                              
                               n_iter=1,
                               stoken_size=[1,1],                                                       
                               num_heads=16
                            )
        self.d2 = decoder_block(512, 256)
        # self.d2 = decoder_block_w_attn(512, 256)
        self.d_svl2 = BasicLayer(num_layers=3,
                               dim=[256,256],    
                               mamba_dim=64,                          
                               n_iter=1,
                               stoken_size=[1,1],                                                       
                               num_heads=8
                            )
        self.d3 = decoder_block(256, 128)
        # self.d3 = decoder_block_w_attn(256, 128)
        self.d_svl3 = BasicLayer(num_layers=2,
                               dim=[128,128],    
                               mamba_dim=64,                          
                               n_iter=1,
                               stoken_size=[2,2],                                                       
                               num_heads=4
                            )
        self.d4 = decoder_block(128, 64)
        # self.d4 = decoder_block_w_attn(128, 64)
        self.d_svl4 = BasicLayer(num_layers=1,
                               dim=[64,64],    
                               mamba_dim=64,                          
                               n_iter=1,
                               stoken_size=[4,4],                                                       
                               num_heads=2
                            )

        """Semantic Segmentation"""
        # self.outputs = nn.Conv2d(64, n_class, kernel_size=1, padding=0)

        self.in_downsample = InConv(in_channels=n_in)
        self.pos_output = OutConv(in_channels=latent_dim, out_channels=1)
        self.width_output = OutConv(in_channels=latent_dim, out_channels=1)
        self.sin_output = OutConv(in_channels=latent_dim, out_channels=1)
        self.cos_output = OutConv(in_channels=latent_dim, out_channels=1)





    def forward(self, inputs):

        inputs = self.in_downsample(inputs) #changed
        
        # os.makedirs("extracted_features/slice_" + str(n_slice) , exist_ok=True)
        
        """ Encoder """
        s1, p1 = self.e1(inputs)
        p1 = self.e_svl1(p1)
        # p_numpy = p1.cpu().detach().numpy()
        # np.save(f'./extracted_features/slice_{n_slice}/e1.npy', p_numpy)
        s2, p2 = self.e2(p1)
        p2 = self.e_svl2(p2)
        # p_numpy = p2.cpu().detach().numpy()
        # np.save(f'./extracted_features/slice_{n_slice}/e2.npy', p_numpy)
        s3, p3 = self.e3(p2)
        p3 = self.e_svl3(p3)
        # p_numpy = p3.cpu().detach().numpy()
        # np.save(f'./extracted_features/slice_{n_slice}/e3.npy', p_numpy)
        s4, p4 = self.e4(p3)
        p4 = self.e_svl4(p4)
        # p_numpy = p4.cpu().detach().numpy()
        # np.save(f'./extracted_features/slice_{n_slice}/e4.npy', p_numpy)
        
        """ Bottleneck """
        b = self.b(p4)
        # b_numpy = b.cpu().detach().numpy()
        # np.save(f'./extracted_features/slice_{n_slice}/b.npy', b_numpy)
        # b = self.b(p3)
        
        """ Decoder """
        d1 = self.d1(b, s4)
        d1 = self.d_svl1(d1)
        # d_numpy = d1.cpu().detach().numpy()
        # np.save(f'./extracted_features/slice_{n_slice}/d1.npy', d_numpy)
        d2 = self.d2(d1,s3)
        d2 = self.d_svl2(d2)
        # d_numpy = d2.cpu().detach().numpy()
        # np.save(f'./extracted_features/slice_{n_slice}/d2.npy', d_numpy)
        d3 = self.d3(d2,s2)
        d3 = self.d_svl3(d3)
        # d_numpy = d3.cpu().detach().numpy()
        # np.save(f'./extracted_features/slice_{n_slice}/d3.npy', d_numpy)
        d4 = self.d4(d3,s1)
        d4 = self.d_svl4(d4)
        # d_numpy = d4.cpu().detach().numpy()
        # np.save(f'./extracted_features/slice_{n_slice}/d4.npy', d_numpy)

        pos_output = self.pos_output(d4)
        cos_output = self.cos_output(d4)
        sin_output = self.sin_output(d4)
        width_output = self.width_output(d4)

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

class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.shortcut = nn.Sequential()
        
        # If the number of channels don't match, use a 1x1 convolution for the shortcut connection
        if in_channels != out_channels:
            self.shortcut = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        residual = x
        out = self.conv1(x)
        out = self.relu(out)
        out = self.conv2(out)
        out += self.shortcut(residual)  # Adding the shortcut connection
        out = self.relu(out)
        return out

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

    
# if __name__ == "__main__":
#     # inputs = torch.randn((2, 32, 256, 256))
#     # e = encoder_block(32, 64)
#     # x, p = e(inputs)
#     # print(x.shape, p.shape)
#     #
#     # d = decoder_block(64, 32)
#     # y = d(p, x)
#     # print(y.shape)

#     inputs = torch.randn((2, 22, 300, 300)).to("cuda")
#     model = UNet_STA_Mamba(22).to("cuda")
#     y = model(inputs)
#     print(y[0].shape)