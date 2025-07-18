import os
from ori_giou.util import box_ops, matching
import torch
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
import random
from eval_utils import convert_to_oriented_bbox, ensemble_evaluation, adjust_predicted_grasp, visualize_grasps, post_process_output
from utils.dataset_processing import grasp


def calculate_giou(img_id, i, ang_out, q_out, w_out, grasps, device, giou_thresholds=[0.25]):
    result_flags = {th: False for th in giou_thresholds}
    # print(f"Image ID: {img_id}, Index: {i}")
    gs = grasp.detect_grasps(q_out[i], ang_out[i], width_img=w_out[i], no_grasps=2)
    # print(f"Grasps: {gs}")
    if not gs:
        return result_flags

    prediction_grs = []
    for gr in gs:
        grasp_points_xy = gr.as_gr.points[:, [1, 0]]
        prediction_grs.append(grasp_points_xy)

    # print(f"Predicted Grasp: {prediction_grs}")
    pred_boxes = [convert_to_oriented_bbox(grasp_xy) for grasp_xy in prediction_grs if grasp_xy.shape[0] > 0]
    ground_truth = grasps
    gt_points_list = ground_truth if isinstance(ground_truth, list) else ground_truth.grasp_arr
    # print(f"Ground Truth Grasp: {gt_points_list[0].points()}")
    gt_boxes = [convert_to_oriented_bbox(gt_grasp.points()[:, [1, 0]]) for gt_grasp in gt_points_list if len(gt_grasp.points()) > 0]   #[:, [1, 0]]
    # print(f"GT Boxes: {gt_boxes}")
    # print(f"Pred Boxes: {pred_boxes}")
    if not (pred_boxes and gt_boxes):
        return result_flags

    gt_boxes_tensor = torch.tensor(gt_boxes, dtype=torch.float32).to(device)

    max_giou = -float("inf")
    best_pred_box = None
    best_gt_box = None

    for pred_box in pred_boxes:
        pred_box_tensor = torch.tensor([pred_box], dtype=torch.float32).to(device)

        giou_scores = box_ops.generalized_box_iou(
            box_ops.box_center_to_corners(gt_boxes_tensor),
            box_ops.box_center_to_corners(pred_box_tensor)
        )[:, 0]

        giou_val = giou_scores.max().item()
        giou_idx = giou_scores.argmax().item()

        if giou_val > max_giou:
            max_giou = giou_val
            best_pred_box = pred_box
            best_gt_box = gt_boxes[giou_idx]
        
    # print(f"GT Box: {best_gt_box}, Pred Box: {best_pred_box}")

    

    ensemble_results = ensemble_evaluation(best_gt_box, best_pred_box)

    for th in giou_thresholds:
        if (max_giou >= th) and ensemble_results['is_success']:
            result_flags[th] = True

    # for th in giou_thresholds:
    #     if max_giou >= th:
    #         result_flags[th] = True
    return result_flags




