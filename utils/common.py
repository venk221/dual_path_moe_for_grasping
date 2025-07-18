import os
import errno
import shutil
import pickle

import torch
from skimage.filters import gaussian
from scipy.ndimage import gaussian_filter 
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Process
import cv2

def safe_create_dir(path, prompt_delete=False):
    try:
        os.makedirs(path)
    except OSError as err:
        if err.errno == errno.EEXIST:
            if prompt_delete:
                resp = input(f'Directory {path} already exists, delete? (y/n)')
                if resp == 'y':
                    shutil.rmtree(path)
                    os.makedirs(path)
                elif resp == 'n':
                    print(f'Stopping execution')
                    return False
                else:
                    # Either a no or unrecognized,
                    print(f'Invalid response {resp}, stopping execution')
                    return False
            else:
                # Already exists but we don't care to delete, so overwriting is fine
                return True
        else:
            print(f'Error creating directory: {err}')
            return False
    return True


# def post_process_output(q_img, cos_img, sin_img, width_img):
#     """
#     Post-process the raw output of the GG-CNN, convert to numpy arrays, apply filtering.
#     :param q_img: Q output of GG-CNN (as torch Tensors)
#     :param cos_img: cos output of GG-CNN
#     :param sin_img: sin output of GG-CNN
#     :param width_img: Width output of GG-CNN
#     :return: Filtered Q output, Filtered Angle output, Filtered Width output
#     """
#     q_img = q_img.cpu().numpy().squeeze()
#     ang_img = (torch.atan2(sin_img, cos_img) / 2.0).cpu().numpy().squeeze()
#     width_img = width_img.cpu().numpy().squeeze() * 150.0

#     q_img = gaussian(q_img, 2.0, preserve_range=True)
#     ang_img = gaussian(ang_img, 2.0, preserve_range=True)
#     width_img = gaussian(width_img, 1.0, preserve_range=True)

#     return q_img, ang_img, width_img

import torch
import numpy as np
from scipy.ndimage import gaussian_filter

def post_process_output(q_img, cos_img, sin_img, width_img):
    """
    Post-process the raw output of the GG-CNN, convert to numpy arrays, apply filtering.
    :param q_img: Q output of GG-CNN (as torch Tensors)
    :param cos_img: cos output of GG-CNN
    :param sin_img: sin output of GG-CNN
    :param width_img: Width output of GG-CNN
    :return: Filtered Q output, Filtered Angle output, Filtered Width output
    """
    # Convert to numpy and squeeze
    q_img = q_img.cpu().numpy().squeeze()
    cos_img = cos_img.cpu().numpy().squeeze()
    sin_img = sin_img.cpu().numpy().squeeze()
    width_img = width_img.cpu().numpy().squeeze()

    # # Debug: Print ranges before processing
    # print(f"Before post-processing - q_img min: {q_img.min()}, max: {q_img.max()}")
    # print(f"Before post-processing - cos_img min: {cos_img.min()}, max: {cos_img.max()}")
    # print(f"Before post-processing - sin_img min: {sin_img.min()}, max: {sin_img.max()}")
    # print(f"Before post-processing - width_img min: {width_img.min()}, max: {width_img.max()}")

    # Apply sigmoid to q_img if it looks like logits (e.g., negative values or large range)
    if q_img.min() < 0 or q_img.max() > 1:  # Likely logits
        q_img = 1 / (1 + np.exp(-q_img))  # Sigmoid: Convert logits to [0, 1]

    # Normalize q_img to [0, 1] (in case sigmoid wasn't needed or didn't fully normalize)
    if q_img.max() - q_img.min() > 1e-6:  # Avoid division by zero
        q_img = (q_img - q_img.min()) / (q_img.max() - q_img.min())
    else:
        q_img = np.zeros_like(q_img)  # If flat, set to zero (no grasps)

    # Compute angle
    ang_img = np.arctan2(sin_img, cos_img) / 2.0

    # Scale width_img
    width_img = width_img * 150.0

    # Apply Gaussian filtering (reduced sigma to preserve peaks)
    q_img = gaussian_filter(q_img, sigma=1.0)  # Reduced from 2.0
    ang_img = gaussian_filter(ang_img, sigma=1.0)  # Reduced from 2.0
    width_img = gaussian_filter(width_img, sigma=0.5)  # Reduced from 1.0

    # # Debug: Print ranges after processing
    # print(f"After post-processing - q_img min: {q_img.min()}, max: {q_img.max()}")
    # print(f"After post-processing - ang_img min: {ang_img.min()}, max: {ang_img.max()}")
    # print(f"After post-processing - width_img min: {width_img.min()}, max: {width_img.max()}")

    return q_img, ang_img, width_img

def dump_dataset(dataset, loc, base_idx, end_idx):
    # for temp_idx, data in enumerate(dataset):
    for temp_idx in range(len(dataset)):
        idx = temp_idx + base_idx
        if idx == end_idx:
            break
        data = dataset[idx]
        x = data[0]
        y = data[1]

        target_dir = os.path.join(loc, str(idx))

        print('Safely creating dir')
        safe_create_dir(target_dir)
        print(f'Saving data to {target_dir}')
        
        np.save(os.path.join(target_dir, 'data.npy'), x.cpu().detach().numpy())
        np.save(os.path.join(target_dir, 'gt_pos.npy'), y[0].cpu().detach().numpy())
        np.save(os.path.join(target_dir, 'gt_sin.npy'), y[1].cpu().detach().numpy())
        np.save(os.path.join(target_dir, 'gt_cos.npy'), y[2].cpu().detach().numpy())
        np.save(os.path.join(target_dir, 'gt_wid.npy'), y[3].cpu().detach().numpy())
        pickle.dump(dataset.get_grasps(idx), open(os.path.join(target_dir, 'gt_gsp.pickle'), 'wb'))


def dump_dataset_contents(dataset, loc):
    print("Dumping", len(dataset))
    n_processes = 20
    chunk_size = len(dataset) // n_processes
    
    processes = []
    for i in range(n_processes):
        start_idx = i * chunk_size
        end_idx = len(dataset) if i == n_processes - 1 else (i + 1) * chunk_size
        p = Process(target=dump_dataset, args=(dataset,loc, start_idx, end_idx))
        processes.append(p)
    for p in processes:
        p.start()
    for t in processes:
        p.join()

def dump_dataset_visible(dataset, loc, base_idx, end_idx):    
    for temp_idx in range(len(dataset)):
        idx = temp_idx + base_idx
        if idx == end_idx:
            break
        data = dataset[idx]
        x = data[0]
        y = data[1]

        x = x.cpu().detach().numpy()
        depth_img = x[0]
        depth_img = (depth_img + 1)*127.5
        rgb_img = x[1:4].transpose(1, 2, 0)
        rgb_img = (rgb_img+1)*127.5

        y[0] = y[0].transpose(1,2,0)*255
        y[1] = y[1].transpose(1,2,0)*255
        y[2] = y[2].transpose(1,2,0)*255
        y[3] = y[3].transpose(1,2,0)*255

        target_dir = os.path.join(loc, str(idx))

        print('Safely creating dir')
        safe_create_dir(target_dir)
        print(f'Saving data to {target_dir}')

        cv2.imwrite(os.path.join(target_dir, 'depth.png'), depth_img.astype(np.uint8))
        cv2.imwrite(os.path.join(target_dir, 'rgb.png'), rgb_img.astype(np.uint8))
        cv2.imwrite(os.path.join(target_dir, 'gt_pos.png'), y[0].astype(np.uint8))
        cv2.imwrite(os.path.join(target_dir, 'gt_sin.png'), y[1].astype(np.uint8))
        cv2.imwrite(os.path.join(target_dir, 'gt_cos.png'), y[2].astype(np.uint8))
        cv2.imwrite(os.path.join(target_dir, 'gt_wid.png'), y[3].astype(np.uint8))


def dump_dataset_contents_visible(dataset, loc):
    print("Dumping", len(dataset))
    n_processes = 15
    chunk_size = len(dataset) // n_processes
    
    processes = []
    for i in range(n_processes):
        start_idx = i * chunk_size
        end_idx = len(dataset) if i == n_processes - 1 else (i + 1) * chunk_size
        p = Process(target=dump_dataset_visible, args=(dataset,loc, start_idx, end_idx))
        processes.append(p)
    for p in processes:
        p.start()
    for t in processes:
        p.join()


def load_named_config(key, value, config):
    for item in config[key]:
        if item['name'] == value:
            return item

    return None

def load_dataset_config(dataset_name, config):
    return load_named_config('datasets', dataset_name, config)

def load_expert_config(expert_name, config):
    return load_named_config('experts', expert_name, config)


def save_loss_and_iou_histogram_plot(epoch_losses, p_losses, width_losses, sin_losses, cos_losses, val_iou, val_losses, filename='loss_and_iou_histogram_plot.png', use_log_scale=True):
    """
    Save a plot of training losses with a histogram of validation IoU in the background, starting the x-axis at epoch 1.

    Args:
        epoch_losses (list): Total losses for all epochs.
        p_losses (list): p_loss values for all epochs.
        width_losses (list): width_loss values for all epochs.
        sin_losses (list): sin_loss values for all epochs.
        cos_losses (list): cos_loss values for all epochs.
        val_iou (list): Validation IoU for all epochs.
        filename (str): Name of the file to save the plot.
        use_log_scale (bool): Whether to use logarithmic scale for the loss y-axis.
    """
    import numpy as np
    import matplotlib.pyplot as plt

    # Add a small offset for log scale if necessary
    epsilon = 1e-8
    if use_log_scale:
        epoch_losses = [max(loss, epsilon) for loss in epoch_losses]
        p_losses = [max(loss, epsilon) for loss in p_losses]
        width_losses = [max(loss, epsilon) for loss in width_losses]
        sin_losses = [max(loss, epsilon) for loss in sin_losses]
        cos_losses = [max(loss, epsilon) for loss in cos_losses]
        val_losses = [max(loss, epsilon) for loss in val_losses]

    fig, ax1 = plt.subplots(figsize=(12, 6))

    # Create an epoch range starting from 1
    epochs = range(1, len(epoch_losses) + 1)

    # Plot losses on the primary y-axis
    ax1.plot(epochs, epoch_losses, label='Total Loss', color='blue', linewidth=2)
    ax1.plot(epochs, p_losses, label='p_loss', linestyle='--', color='orange')
    ax1.plot(epochs, width_losses, label='width_loss', linestyle='--', color='green')
    ax1.plot(epochs, sin_losses, label='sin_loss', linestyle='--', color='red')
    ax1.plot(epochs, cos_losses, label='cos_loss', linestyle='--', color='purple')
    ax1.plot(epochs, val_losses, label='val_loss', linestyle=':', color='black')
    ax1.set_xlabel('Epochs')
    ax1.set_ylabel('Loss (Log Scale)' if use_log_scale else 'Loss')

    if use_log_scale:
        ax1.set_yscale('log')

    # Create a secondary y-axis for validation IoU
    ax2 = ax1.twinx()
    ax2.bar(epochs, val_iou, color='gray', alpha=0.3, label='Validation IoU', width=0.8)
    ax2.set_ylabel('Validation IoU')
    ax2.set_ylim(0, 1)  # Set the y-axis limit for IoU

    # Add legends
    ax1.legend(loc='upper left')
    ax2.legend(loc='upper right')

    # Set x-axis ticks to be integers from 1 to the number of epochs
    ax1.set_xticks(range(1, len(epoch_losses) + 1))

    # Set title and save the plot
    plt.title('Training Losses with Validation IoU Histogram')
    fig.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.close()  # Close the figure to free memory


