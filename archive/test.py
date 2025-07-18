import cv2
from Experts.Generative.models.ggcnn2 import GGCNN2
import torch
import sys
import os
sys.path.append(os.path.join(os.getcwd()))

device = "cuda" if torch.cuda.is_available() else "cpu"
net = torch.load('/home/takeoff/ensemble_learning/Experts/Generative/pretrained_weights/cornell/color/epoch_37_iou_0.80', map_location=device)

img = cv2.imread('/home/takeoff/Download/test_img2.jpeg', cv2.IMREAD_COLOR)
img = cv2.resize(img, (640, 480))
x = torch.Tensor(img).permute(2, 0, 1)  # Change from HWC to CHW format
x = x.unsqueeze(0)  # Add a batch dimension

x = x.to(device)
net.eval()
with torch.no_grad():
    output = net(x)
    print(output)

