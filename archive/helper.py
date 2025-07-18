import sys
import os

from select_to_remove import parse_mats, average_val

for setup in os.listdir(sys.argv[1]):
    if not os.path.isdir(os.path.join(sys.argv[1], setup)):
        continue

    diversity_filepath = os.path.join(sys.argv[1], setup, 'diversity.csv')
    diversity_data = open(diversity_filepath).read()

    expert_names, diversity_mat = parse_mats(diversity_data)

    print(expert_names, average_val(diversity_mat[sys.argv[2]]))
