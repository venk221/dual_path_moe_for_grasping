import numpy as np

from Datasets.graspnet import Dataset
from Datasets.expert_out import ExpertOutDataset

grasp_dataset = Dataset('/data/GraspNet/dataset')
# disk_data = np.load('/data/experts/graspnet2/0/data.npy')
expert_dataset = ExpertOutDataset('/data/experts/graspnet2')
print(expert_dataset[0])
data = grasp_dataset[0]
print(data[0])
