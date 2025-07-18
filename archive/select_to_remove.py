import argparse

import numpy as np


def is_closer_to_goal(proposed, best, opt):
    if opt == 'max':
        return proposed > best
    elif opt == 'min':
        return proposed < best
    elif opt == 'zero':
        return np.abs(proposed) < np.abs(best)
    else:
        raise ValueError(f'Invalid optimization option {opt}')


def average_val(div_mat):
    tril_div_mat = np.tril(div_mat)
    return np.sum(tril_div_mat) / np.sum(tril_div_mat != 0)


def get_removed_average(idx, div_mat):
    return average_val(np.delete(np.delete(div_mat, idx, axis=0), idx, axis=1))


def parse_mats(file_data):
    split_data = file_data.split('\n')

    mats = {}
    expert_names = []
    for line in split_data:
        if len(line) > 0:
            # Found a non-zero line, get the key from here
            header = line.split(',')
            expert_names = header[1:]
            break

    idx = 0
    while idx < len(split_data):
        split_line = split_data[idx].split(',')
        if len(split_line) > 1:
            # This is the key
            key = split_line[0]
            mats[key] = []

            # Read the rest of the data as entries
            for i in range(len(expert_names)):
                split_line = split_data[idx + 1].split(',')
                mats[key].append([float(entry) for entry in split_line[1:]])
                idx += 1
        idx += 1

    return expert_names, mats


def get_best_to_remove(mat, expert_count, opt):
    if opt == 'max':
        best = -1000
    else:
        best = 1000
    best_expert_idx = -1

    for idx in range(expert_count):
        avg = get_removed_average(idx, mat)
        if is_closer_to_goal(avg, best, opt):
            best = avg
            best_expert_idx = idx

    return best_expert_idx, best


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('div_mat', type=str, help='Path to diversity matrix csv')
    parser.add_argument('key', type=str, help='Which key to use when optimizing')
    parser.add_argument('--opt', type=str, default='min',
                        help='One of [max, min, zero] which will try to either maximize, minimize, or get to 0')
    args = parser.parse_args()

    print(f'Reading {args.div_mat}')
    file_data = open(args.div_mat).read()

    print(f'Parsing matrices')
    expert_names, mats = parse_mats(file_data)

    # Get average key value
    desired_mat = np.array(mats[args.key], dtype=float)
    print(desired_mat)

    best_expert_idx, best_val = get_best_to_remove(desired_mat, len(expert_names), args.opt)

    print(f'Best expert to remove is {expert_names[best_expert_idx]} from {expert_names}')
    print(f'Diversity will go from {average_val(desired_mat)} to {get_removed_average(best_expert_idx, desired_mat)}')


if __name__ == '__main__':
    main()
