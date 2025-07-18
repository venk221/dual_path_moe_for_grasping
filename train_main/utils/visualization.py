# File: utils/visualization.py
import os
import matplotlib.pyplot as plt
from utils.dataset_processing import grasp

def visualize_all_networks_composite(
    image_tensor,
    pred_maps_dict,
    gt_grasps,
    img_id,
    epoch,
    batch_id,
    device,
    save_dir="./CBAM_composite_grasp_visualizations_sanity_check_v7"
):
    """
    Visualizes predicted and GT grasps for GG-CNN, GR-CNN, GP-NN, and Ensemble in a 2x2 grid.
    """
    os.makedirs(save_dir, exist_ok=True)

    img_np = image_tensor.detach().cpu().numpy()
    if img_np.shape[0] == 4:  # Drop depth if present
        img_np = img_np[1:]
    img_np = img_np.transpose(1, 2, 0)
    img_np = (img_np - img_np.min()) / (img_np.max() - img_np.min() + 1e-8)

    networks = ['ggcnn', 'gpnn', 'grcnn', 'ensemble']
    fig, axes = plt.subplots(2, 2, figsize=(12, 12))
    axes = axes.flatten()

    for idx, net in enumerate(networks):
        ax = axes[idx]
        ax.imshow(img_np)
        ax.set_title(net.upper(), fontsize=10)

        # GT Grasp Rectangles (green/yellow)
        for gt in gt_grasps:
            if hasattr(gt, 'points'):
                pts = gt.points()
                ax.plot([pts[0, 1], pts[3, 1]], [pts[0, 0], pts[3, 0]], color='green')
                ax.plot([pts[1, 1], pts[2, 1]], [pts[1, 0], pts[2, 0]], color='green')
                ax.plot([pts[0, 1], pts[1, 1]], [pts[0, 0], pts[1, 0]], color='yellow')
                ax.plot([pts[2, 1], pts[3, 1]], [pts[2, 0], pts[3, 0]], color='yellow')

        # Predicted Grasp Rectangles (red/blue)
        try:
            pred_grasps = grasp.detect_grasps(pred_maps_dict[net]['q'], pred_maps_dict[net]['ang'], pred_maps_dict[net]['width'], no_grasps=2)
            for pred in pred_grasps:
                pts = pred.as_gr.points
                ax.plot([pts[0, 1], pts[3, 1]], [pts[0, 0], pts[3, 0]], color='red')
                ax.plot([pts[1, 1], pts[2, 1]], [pts[1, 0], pts[2, 0]], color='red')
                ax.plot([pts[0, 1], pts[1, 1]], [pts[0, 0], pts[1, 0]], color='blue')
                ax.plot([pts[2, 1], pts[3, 1]], [pts[2, 0], pts[3, 0]], color='blue')
        except Exception as e:
            print(f"⚠️ Could not visualize {net} for img {img_id}: {e}")

        ax.axis('off')

    plt.tight_layout()
    out_path = os.path.join(save_dir, f"ep{epoch}_b{batch_id}_id{img_id}.png")
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"✅ Saved composite image: {out_path}")