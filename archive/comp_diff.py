import torch

from Datasets.jacquard import Dataset as CustomJacquardDataset
from Datasets.cornell import Dataset as CustomCornellDataset
from Experts.Generative.utils.data.jacquard_data import JacquardDataset
from Experts.Generative.utils.data.cornell_data import CornellDataset

cjd = CustomJacquardDataset('/data/Jacquard', end=0.9, dep=True, rgb=True)
ccd = CustomCornellDataset('/data/Cornell', end=0.9, dep=True, rgb=True)
jd = JacquardDataset('/data/Jacquard/0', end=0.9, include_depth=True, include_rgb=True)
cd = CornellDataset('/data/Cornell', end=0.9, include_depth=True, include_rgb=True)

# These should all be equal
print(torch.all(torch.eq(cjd[0][0], jd[0][0])))
print(torch.all(torch.eq(cjd[0][1][0], jd[0][1][0])))
print(torch.all(torch.eq(cjd[0][1][1], jd[0][1][1])))
print(torch.all(torch.eq(cjd[0][1][2], jd[0][1][2])))
print(torch.all(torch.eq(cjd[0][1][3], jd[0][1][3])))

# Same for cornell
print(torch.all(torch.eq(ccd[0][0], cd[0][0])))
print(torch.all(torch.eq(ccd[0][1][0], cd[0][1][0])))
print(torch.all(torch.eq(ccd[0][1][1], cd[0][1][1])))
print(torch.all(torch.eq(ccd[0][1][2], cd[0][1][2])))
print(torch.all(torch.eq(ccd[0][1][3], cd[0][1][3])))
