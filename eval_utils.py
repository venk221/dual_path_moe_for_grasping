import numpy as np
import torch
import matplotlib.pyplot as plt
import os
import gc
from matplotlib.path import Path
from ori_giou.util import box_ops
from scipy.ndimage import gaussian_filter
from matplotlib.path import Path
import numpy as np
import gc
from utils.dataset_processing import grasp
from tqdm import tqdm


def post_process_output(q_img, cos_img, sin_img, width_img):
    """
    Post-process the raw output of the model for batched inputs.
    Supports input tensors of shape [B, 1, H, W] or [1, H, W].
    Returns:
    Tuple of (q_img_batch, ang_img_batch, width_img_batch) as numpy arrays of shape [B, H, W]
    """
    # Check if inputs are PyTorch tensors and convert if needed
    if isinstance(q_img, torch.Tensor):
        # Convert from float16 to float32 if necessary (SciPy doesn't support float16)
        if q_img.dtype == torch.float16:
            q_img = q_img.float()
            cos_img = cos_img.float()
            sin_img = sin_img.float()
            width_img = width_img.float()
        
        # Convert to NumPy arrays
        q_img = q_img.detach().cpu().numpy()
        cos_img = cos_img.detach().cpu().numpy()
        sin_img = sin_img.detach().cpu().numpy()
        width_img = width_img.detach().cpu().numpy()
    elif q_img.dtype == np.float16:
        # If they're already NumPy arrays but still float16, convert to float32
        q_img = q_img.astype(np.float32)
        cos_img = cos_img.astype(np.float32)
        sin_img = sin_img.astype(np.float32)
        width_img = width_img.astype(np.float32)
    
    # Rest of your function remains the same
    if q_img.ndim == 4:  # batched input
        q_img = q_img.squeeze(1)
        cos_img = cos_img.squeeze(1)
        sin_img = sin_img.squeeze(1)
        width_img = width_img.squeeze(1)
    elif q_img.ndim == 3:  # single image
        q_img = np.expand_dims(q_img, axis=0)
        cos_img = np.expand_dims(cos_img, axis=0)
        sin_img = np.expand_dims(sin_img, axis=0)
        width_img = np.expand_dims(width_img, axis=0)
    else:
        raise ValueError(f"Unsupported shape for q_img: {q_img.shape}")
    
    batch_size = q_img.shape[0]
    out_q, out_ang, out_width = [], [], []
    
    for i in range(batch_size):
        q = q_img[i]
        cos = cos_img[i]
        sin = sin_img[i]
        wid = width_img[i]
        
        if q.min() < 0 or q.max() > 1:
            q = 1 / (1 + np.exp(-q))
            
        if q.max() - q.min() > 1e-6:
            q = (q - q.min()) / (q.max() - q.min())
        else:
            q = np.zeros_like(q)
            
        ang = np.arctan2(sin, cos) / 2.0
        wid = wid * 150.0
        
        # These lines now work because the data is float32, not float16
        q = gaussian_filter(q, sigma=1.0)
        ang = gaussian_filter(ang, sigma=1.0)
        wid = gaussian_filter(wid, sigma=0.5)
        
        out_q.append(q)
        out_ang.append(ang)
        out_width.append(wid)
        
    return np.stack(out_q), np.stack(out_ang), np.stack(out_width)

def convert_to_oriented_bbox(grasp_points):
    """
    Convert grasp corner points (4x2) to ORI-GIoU format:
    [center_x, center_y, width, height, cos(angle), sin(angle)]
    """
    grasp_points = np.array(grasp_points)
    center_x = np.mean(grasp_points[:, 0])
    center_y = np.mean(grasp_points[:, 1])
    width = np.linalg.norm(grasp_points[0] - grasp_points[1])
    height = np.linalg.norm(grasp_points[1] - grasp_points[2])
    angle = np.arctan2(grasp_points[1][1] - grasp_points[0][1], 
                       grasp_points[1][0] - grasp_points[0][0])
    return [center_x, center_y, width, height, np.cos(angle), np.sin(angle)]

# --------------------- Grasp Evaluation Metrics ---------------------
def calculate_angle_difference(gt_grasp, pred_grasp):
    """
    Calculate the angle difference in degrees between ground truth and predicted grasp.
    Input grasps are in [center_x, center_y, width, height, cos(angle), sin(angle)] format.
    """
    gt_angle = np.arctan2(gt_grasp[5], gt_grasp[4])
    pred_angle = np.arctan2(pred_grasp[5], pred_grasp[4])
    diff = np.abs(gt_angle - pred_angle) % np.pi
    if diff > np.pi/2:
        diff = np.pi - diff
    return diff * 180.0 / np.pi

def calculate_center_distance(gt_grasp, pred_grasp):
    """
    Calculate the Euclidean distance between the centers of ground truth and predicted grasp.
    Input grasps are in [center_x, center_y, width, height, cos(angle), sin(angle)] format.
    """
    gt_center = np.array([gt_grasp[0], gt_grasp[1]])
    pred_center = np.array([pred_grasp[0], pred_grasp[1]])
    return np.linalg.norm(gt_center - pred_center)

def check_containment_success(gt_grasp, pred_grasp, size_tolerance=1.2):
    """
    Check if ground truth is contained within prediction with acceptable size difference.
    Input grasps are in [center_x, center_y, width, height, cos(angle), sin(angle)] format.
    """
    gt_corners = box_ops.box_center_to_corners(torch.tensor(gt_grasp).unsqueeze(0)).squeeze(0).cpu().numpy()
    pred_corners = box_ops.box_center_to_corners(torch.tensor(pred_grasp).unsqueeze(0)).squeeze(0).cpu().numpy()
    gt_points = gt_corners.reshape(4, 2)
    pred_points = pred_corners.reshape(4, 2)
    pred_path = Path(pred_points)
    contained = pred_path.contains_points(gt_points)
    
    if all(contained):
        gt_area = gt_grasp[2] * gt_grasp[3]
        pred_area = pred_grasp[2] * pred_grasp[3]
        if pred_area <= gt_area * size_tolerance:
            return True
    return False

def ensemble_evaluation(gt_grasp, pred_grasp):
    """
    Evaluate grasp using an ensemble of methods.
    Input grasps are in [center_x, center_y, width, height, cos(angle), sin(angle)] format.
    Returns True if at least 3 evaluation methods are successful.
    """
    angle_diff = calculate_angle_difference(gt_grasp, pred_grasp)
    center_dist = calculate_center_distance(gt_grasp, pred_grasp)
    success_count = 0
    if angle_diff < 30:
        success_count += 1
    if center_dist < 30:
        success_count += 1
    results = {
        'angle_diff': angle_diff,
        'center_dist': center_dist,
        'success_count': success_count,
        'is_success': success_count >= 2
    }
    return results

# --------------------- Grasp Adjustment Utilities ---------------------
def adjust_predicted_grasp(pred_grasp, gt_grasp, min_scale=0.85, max_scale=1.15):
    """
    Adjust the predicted grasp size to match the ground truth size by scaling its width and height.
    Input grasps are in [center_x, center_y, width, height, cos(angle), sin(angle)] format.
    """
    pred_area = pred_grasp[2] * pred_grasp[3]
    gt_area = gt_grasp[2] * gt_grasp[3]
    if pred_area == 0 or gt_area == 0:
        return pred_grasp
    area_ratio = gt_area / pred_area
    scale_factor = np.sqrt(area_ratio)
    scale_factor = np.clip(scale_factor, min_scale, max_scale)
    center_x, center_y, width, height, cos_angle, sin_angle = pred_grasp
    new_width = width * scale_factor
    new_height = height * scale_factor
    return [center_x, center_y, new_width, new_height, cos_angle, sin_angle]


def visualize_grasps(img, gt_grasps, pred_grasps, img_id, device, iou, giou):
    img_np = img.detach().cpu().numpy()
    # print(f"Image Shape: {img_np.shape}")
    # Drop depth channel if present (assumes [D, R, G, B])
    if img_np.shape[0] == 4:
        img_np = img_np[1:, :, :]

    # Convert from CHW to HWC
    img_np = img_np.transpose(1, 2, 0)
    img_np = (img_np - img_np.min()) / (img_np.max() - img_np.min() + 1e-8)
    img_number, split_name, model_name = img_id.split('_')[-1], img_id.split('_')[-2], img_id.split('_')[-3]
    save_dir = f"./{split_name}_grasp_visualizations_{model_name}"
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, f"grasp_{img_number}.png")

    plt.figure(figsize=(6, 6))
    plt.imshow(img_np)
    ax = plt.gca()
    
    # Plot Ground Truth Grasps (green/yellow)
    for gt in gt_grasps:
        if hasattr(gt, 'points'):
            points = gt.points()
        else:
            print(f"[DEBUG] Invalid gt_grasp: {type(gt)} -> {gt}")
            continue
        # points = gt.points()  #[:, [1, 0]]  # Swap to (x, y)
        # print(f"GT Points: {points.shape} and {points}")
        """If not swapped, they are in (y, x) format."""
        ax.plot([points[0, 1], points[3, 1]], [points[0, 0], points[3, 0]], color='green', linewidth=1)
        ax.plot([points[1, 1], points[2, 1]], [points[1, 0], points[2, 0]], color='green', linewidth=1)
        ax.plot([points[0, 1], points[1, 1]], [points[0, 0], points[1, 0]], color='yellow', linewidth=1)
        ax.plot([points[2, 1], points[3, 1]], [points[2, 0], points[3, 0]], color='yellow', linewidth=1)

    # Plot Predicted Grasps (red/blue)
    for pred in pred_grasps:
        # print(f"Pred Points: {pred.shape} and {pred}")
        pred = pred[:, [1, 0]]  # Swap to (y, x) again because we convert to (x, y) above
        ax.plot([pred[0, 1], pred[3, 1]], [pred[0, 0], pred[3, 0]], color='red', linewidth=2)
        ax.plot([pred[1, 1], pred[2, 1]], [pred[1, 0], pred[2, 0]], color='red', linewidth=2)
        ax.plot([pred[0, 1], pred[1, 1]], [pred[0, 0], pred[1, 0]], color='blue', linewidth=2)
        ax.plot([pred[2, 1], pred[3, 1]], [pred[2, 0], pred[3, 0]], color='blue', linewidth=2)

    ax.set_title(f"Image ID: {img_id}")
    ax.text(10, 30, f"IoU: {iou:.2f}", fontsize=12, color='blue', bbox=dict(facecolor='white', alpha=0.7))  
    ax.text(10, img_np.shape[0] - 70, f"GIoU: {giou:.2f}", fontsize=12, color='blue', bbox=dict(facecolor='white', alpha=0.7))
    plt.axis('off')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    # print(f"Saved: {save_path}")

# def post_process_output(q_img, cos_img, sin_img, width_img):
#     """
#     Post-process the raw output of the model for batched inputs.
#     Supports input tensors of shape [B, 1, H, W] or [1, H, W].

#     Returns:
#         Tuple of (q_img_batch, ang_img_batch, width_img_batch) as numpy arrays of shape [B, H, W]
#     """
#     q_img = q_img.detach().cpu().numpy()
#     cos_img = cos_img.detach().cpu().numpy()
#     sin_img = sin_img.detach().cpu().numpy()
#     width_img = width_img.detach().cpu().numpy()

#     if q_img.ndim == 4:  # batched input
#         q_img = q_img.squeeze(1)
#         cos_img = cos_img.squeeze(1)
#         sin_img = sin_img.squeeze(1)
#         width_img = width_img.squeeze(1)
#     elif q_img.ndim == 3:  # single image
#         q_img = np.expand_dims(q_img, axis=0)
#         cos_img = np.expand_dims(cos_img, axis=0)
#         sin_img = np.expand_dims(sin_img, axis=0)
#         width_img = np.expand_dims(width_img, axis=0)
#     else:
#         raise ValueError(f"Unsupported shape for q_img: {q_img.shape}")

#     batch_size = q_img.shape[0]
#     out_q, out_ang, out_width = [], [], []

#     for i in range(batch_size):
#         q = q_img[i]
#         cos = cos_img[i]
#         sin = sin_img[i]
#         wid = width_img[i]

#         if q.min() < 0 or q.max() > 1:
#             q = 1 / (1 + np.exp(-q))

#         if q.max() - q.min() > 1e-6:
#             q = (q - q.min()) / (q.max() - q.min())
#         else:
#             q = np.zeros_like(q)

#         ang = np.arctan2(sin, cos) / 2.0
#         wid = wid * 150.0

#         q = gaussian_filter(q, sigma=1.0)
#         ang = gaussian_filter(ang, sigma=1.0)
#         wid = gaussian_filter(wid, sigma=0.5)

#         out_q.append(q)
#         out_ang.append(ang)
#         out_width.append(wid)

#     return np.stack(out_q), np.stack(out_ang), np.stack(out_width)


# --------------------- Visualization Functions ---------------------
# def visualize_grasps1(vis_data, giou_results, iou_results, adjusted_giou_results, adjusted_predictions, viz_save_dir, dataset_name):
#     """
#     Visualize ground truth and predicted grasps with GIoU and IoU results.
#     """
#     os.makedirs(viz_save_dir, exist_ok=True)
#     if dataset_name not in ["Combined", "Cornell", "Jacquard", "Ensemble"]:
#         return

#     for img_id, data in tqdm(vis_data.items(), desc="Creating visualizations"):
#         if img_id not in giou_results or img_id not in iou_results:
#             continue
#         fig, axes = plt.subplots(1, 1, figsize=(10, 10))
#         axes.imshow(data['img'])
        
#         gt_points_list = data['gt']
#         pred_rect = data['pred'].as_gr.points
        
#         STANDARD_GT_COLORS = {'length': 'red', 'width': 'blue'}
#         STANDARD_PRED_COLORS = {'length': 'green', 'width': 'yellow'}
#         MAX_GIOU_GT_COLORS = {'length': 'purple', 'width': 'pink'}
#         MAX_GIOU_PRED_COLORS = {'length': 'green', 'width': 'yellow'}
#         MAX_IOU_GT_COLORS = {'length': 'cyan', 'width': 'magenta'}
#         MAX_IOU_PRED_COLORS = {'length': 'green', 'width': 'yellow'}
#         ADJUSTED_PRED_COLORS = {'length': 'orange', 'width': 'white'}
        
#         for i, gt_rect in enumerate(gt_points_list):
#             gt_points = gt_rect.points()
#             axes.plot([gt_points[0, 1], gt_points[1, 1]], [gt_points[0, 0], gt_points[1, 0]], 
#                       color=STANDARD_GT_COLORS['length'], linewidth=2)
#             axes.plot([gt_points[2, 1], gt_points[3, 1]], [gt_points[2, 0], gt_points[3, 0]], 
#                       color=STANDARD_GT_COLORS['length'], linewidth=2)
#             axes.plot([gt_points[0, 1], gt_points[3, 1]], [gt_points[0, 0], gt_points[3, 0]], 
#                       color=STANDARD_GT_COLORS['width'], linewidth=2)
#             axes.plot([gt_points[1, 1], gt_points[2, 1]], [gt_points[1, 0], gt_points[2, 0]], 
#                       color=STANDARD_GT_COLORS['width'], linewidth=2)
        
#         axes.plot([pred_rect[0, 1], pred_rect[1, 1]], [pred_rect[0, 0], pred_rect[1, 0]], 
#                   color=STANDARD_PRED_COLORS['length'], linewidth=2)
#         axes.plot([pred_rect[2, 1], pred_rect[3, 1]], [pred_rect[2, 0], pred_rect[3, 0]], 
#                   color=STANDARD_PRED_COLORS['length'], linewidth=2)
#         axes.plot([pred_rect[0, 1], pred_rect[3, 1]], [pred_rect[0, 0], pred_rect[3, 0]], 
#                   color=STANDARD_PRED_COLORS['width'], linewidth=2)
#         axes.plot([pred_rect[1, 1], pred_rect[2, 1]], [pred_rect[1, 0], pred_rect[2, 0]], 
#                   color=STANDARD_PRED_COLORS['width'], linewidth=2)
        
#         max_gt_idx_giou = giou_results[img_id]['max_gt_idx']
#         if max_gt_idx_giou is not None and max_gt_idx_giou < len(gt_points_list):
#             gt_points = gt_points_list[max_gt_idx_giou].points()
#             axes.plot([gt_points[0, 1], gt_points[1, 1]], [gt_points[0, 0], gt_points[1, 0]], 
#                       color=MAX_GIOU_GT_COLORS['length'], linewidth=3, linestyle='--')
#             axes.plot([gt_points[2, 1], gt_points[3, 1]], [gt_points[2, 0], gt_points[3, 0]], 
#                       color=MAX_GIOU_GT_COLORS['length'], linewidth=3, linestyle='--')
#             axes.plot([gt_points[0, 1], gt_points[3, 1]], [gt_points[0, 0], gt_points[3, 0]], 
#                       color=MAX_GIOU_GT_COLORS['width'], linewidth=3, linestyle='--')
#             axes.plot([gt_points[1, 1], gt_points[2, 1]], [gt_points[1, 0], gt_points[2, 0]], 
#                       color=MAX_GIOU_GT_COLORS['width'], linewidth=3, linestyle='--')
#             axes.plot([pred_rect[0, 1], pred_rect[1, 1]], [pred_rect[0, 0], pred_rect[1, 0]], 
#                       color=MAX_GIOU_PRED_COLORS['length'], linewidth=3, linestyle='--')
#             axes.plot([pred_rect[2, 1], pred_rect[3, 1]], [pred_rect[2, 0], pred_rect[3, 0]], 
#                       color=MAX_GIOU_PRED_COLORS['length'], linewidth=3, linestyle='--')
#             axes.plot([pred_rect[0, 1], pred_rect[3, 1]], [pred_rect[0, 0], pred_rect[3, 0]], 
#                       color=MAX_GIOU_PRED_COLORS['width'], linewidth=3, linestyle='--')
#             axes.plot([pred_rect[1, 1], pred_rect[2, 1]], [pred_rect[1, 0], pred_rect[2, 0]], 
#                       color=MAX_GIOU_PRED_COLORS['width'], linewidth=3, linestyle='--')
        
#         max_gt_idx_iou = iou_results[img_id]['max_gt_idx']
#         if max_gt_idx_iou is not None and max_gt_idx_iou < len(gt_points_list):
#             gt_points = gt_points_list[max_gt_idx_iou].points()
#             axes.plot([gt_points[0, 1], gt_points[1, 1]], [gt_points[0, 0], gt_points[1, 0]], 
#                       color=MAX_IOU_GT_COLORS['length'], linewidth=3, linestyle='-.')
#             axes.plot([gt_points[2, 1], gt_points[3, 1]], [gt_points[2, 0], gt_points[3, 0]], 
#                       color=MAX_IOU_GT_COLORS['length'], linewidth=3, linestyle='-.')
#             axes.plot([gt_points[0, 1], gt_points[3, 1]], [gt_points[0, 0], gt_points[3, 0]], 
#                       color=MAX_IOU_GT_COLORS['width'], linewidth=3, linestyle='-.')
#             axes.plot([gt_points[1, 1], gt_points[2, 1]], [gt_points[1, 0], gt_points[2, 0]], 
#                       color=MAX_IOU_GT_COLORS['width'], linewidth=3, linestyle='-.')
#             axes.plot([pred_rect[0, 1], pred_rect[1, 1]], [pred_rect[0, 0], pred_rect[1, 0]], 
#                       color=MAX_IOU_PRED_COLORS['length'], linewidth=3, linestyle='-.')
#             axes.plot([pred_rect[2, 1], pred_rect[3, 1]], [pred_rect[2, 0], pred_rect[3, 0]], 
#                       color=MAX_IOU_PRED_COLORS['length'], linewidth=3, linestyle='-.')
#             axes.plot([pred_rect[0, 1], pred_rect[3, 1]], [pred_rect[0, 0], pred_rect[3, 0]], 
#                       color=MAX_IOU_PRED_COLORS['width'], linewidth=3, linestyle='-.')
#             axes.plot([pred_rect[1, 1], pred_rect[2, 1]], [pred_rect[1, 0], pred_rect[2, 0]], 
#                       color=MAX_IOU_PRED_COLORS['width'], linewidth=3, linestyle='-.')
        
#         adjusted_pred = next((pred for pred in adjusted_predictions if pred['image_id'] == img_id), None)
#         if adjusted_pred:
#             adjusted_pred_box = adjusted_pred['grasp']
#             adjusted_pred_corners = box_ops.box_center_to_corners(
#                 torch.tensor(adjusted_pred_box).unsqueeze(0)
#             ).squeeze(0).cpu().numpy()
#             adjusted_pred_points = adjusted_pred_corners.reshape(4, 2)
#             axes.plot([adjusted_pred_points[0, 0], adjusted_pred_points[1, 0]], 
#                       [adjusted_pred_points[0, 1], adjusted_pred_points[1, 1]], 
#                       color=ADJUSTED_PRED_COLORS['length'], linewidth=3, linestyle=':')
#             axes.plot([adjusted_pred_points[2, 0], adjusted_pred_points[3, 0]], 
#                       [adjusted_pred_points[2, 1], adjusted_pred_points[3, 1]], 
#                       color=ADJUSTED_PRED_COLORS['length'], linewidth=3, linestyle=':')
#             axes.plot([adjusted_pred_points[0, 0], adjusted_pred_points[3, 0]], 
#                       [adjusted_pred_points[0, 1], adjusted_pred_points[3, 1]], 
#                       color=ADJUSTED_PRED_COLORS['width'], linewidth=3, linestyle=':')
#             axes.plot([adjusted_pred_points[1, 0], adjusted_pred_points[2, 0]], 
#                       [adjusted_pred_points[1, 1], adjusted_pred_points[2, 1]], 
#                       color=ADJUSTED_PRED_COLORS['width'], linewidth=3, linestyle=':')
        
#         giou_info = giou_results[img_id]
#         adjusted_giou_info = adjusted_giou_results.get(img_id, {'score': None, 'is_tp': False})
#         giou_status = "TP" if giou_info.get('is_tp', False) else "FP"
#         adjusted_giou_status = "TP" if adjusted_giou_info.get('is_tp', False) else "FP"
#         iou_status = "Success" if iou_results[img_id].get('success', False) else "Failure"
#         axes.set_title(f"Image {img_id}: GIoU={giou_info['score']:.3f} ({giou_status}), "
#                        f"Adjusted GIoU={adjusted_giou_info['score']:.3f} ({adjusted_giou_status}), "
#                        f"IOU score={iou_results[img_id]['max_iou_score']}")
#         axes.text(10, 30, f"IoU: {iou_status}", fontsize=12, color='blue', 
#                   bbox=dict(facecolor='white', alpha=0.7))
#         axes.text(10, data['img'].shape[0] - 70, 
#                   "Standard GT: Red/Blue | Pred: Green/Yellow\n"
#                   "Max GIoU GT: Purple/Pink | Max IoU GT: Cyan/Magenta\n"
#                   "Adjusted Pred: Dotted Orange/White",
#                   fontsize=10, color='black', bbox=dict(facecolor='white', alpha=0.7))
        
#         plt.tight_layout()
#         plt.savefig(os.path.join(viz_save_dir, f"comparison_{img_id}.png"), dpi=200)
#         plt.close(fig)
#         plt.close('all')  
#         gc.collect()