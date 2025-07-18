import sys
import os

import matplotlib.pyplot as plt
import matplotlib.colors as colors
import numpy as np


def main():
    root_path = sys.argv[1]
    expert_number = ''
    if len(sys.argv) == 3:
        expert_number = sys.argv[2]

    if expert_number != '':
        q_img = root_path + expert_number + 'q.npy'
        a_img = root_path + expert_number + 'a.npy'
        w_img = root_path + expert_number + 'w.npy'

        expert_output_images = np.zeros((3, 300, 300))
        expert_output_images[0, :, :] = np.load(q_img)
        expert_output_images[1, :, :] = np.load(a_img)
        expert_output_images[2, :, :] = np.load(w_img)

        # matplotlib will normalize all the input images, so no need to rescale
        print(expert_output_images.shape[0])
        for channel in range(expert_output_images.shape[0]):
            fig, ax = plt.subplots(1, 1)

            # normalizer = colors.Normalize()
            # colorizer = colors.Colormap('jet')

            # ax.imshow(expert_output_images[channel, :, :], norm=normalizer, cmap=colorizer)
            ax.imshow(expert_output_images[channel, :, :])
            ax.axis('off')
            # fig.colorbar(ax.get_images()[0])
            fig.savefig(f'./tmp/expert{expert_number}_fig_{channel}.png', bbox_inches='tight')

    # Display dataset image
    dataset_img = np.load(root_path + 'data.npy')
    fig, ax = plt.subplots(1, 1)
    ax.imshow(np.transpose(dataset_img[1:], [1, 2, 0]))
    fig.savefig('/tmp/data.png')

    sys.exit(0)


if __name__ == '__main__':
    main()
