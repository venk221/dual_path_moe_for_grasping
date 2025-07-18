from utils.common import dump_dataset_contents_visible
from Datasets.expert_out_alt_2 import ExpertOutDataset

experts_out_dir = '/home/vkapoor/workspace/en_learning/data/Experts/Combined'
target_dir = '/home/vkapoor/workspace/en_learning/data/visible_combined_1'

combined_dataset = ExpertOutDataset(experts_out_dir, experts=[])
dump_dataset_contents_visible(combined_dataset, target_dir)
