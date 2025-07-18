import hiddenlayer as hl
from Ensembles.FullyGenerative.model import FGENN
import torch

model = FGENN()
graph = hl.build_graph(model, torch.zeros([1, 1, 224, 224]))  # Adjust input size
graph.theme = hl.graph.THEMES["blue"].copy()
graph.save("FGENN_hiddenlayer", format="png")