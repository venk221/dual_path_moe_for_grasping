# File: utils/visualization.py
import os
import math
import matplotlib.pyplot as plt
from utils.dataset_processing import grasp

def visualize_all_networks_composite(
    image_tensor,
    pred_maps_dict: dict,
    gt_grasps,
    img_id: int | str,
    epoch: int,
    batch_id: int,
    device,
    save_dir: str = "./composite_visualizations",
):
    """
    Show GT (green/yellow) and predicted (red/blue) grasps for an *arbitrary*
    number of expert networks + the ensemble in a single figure.

    • `pred_maps_dict` must look like:
        {
            "GGCNN_Jacquard": {"q": q_np, "ang": ang_np, "width": w_np},
            ...
            "ensemble":       {"q": q_np, "ang": ang_np, "width": w_np}
        }
    """
    os.makedirs(save_dir, exist_ok=True)

    # ─── 1. Prepare the RGB image ──────────────────────────────────────────
    img_np = image_tensor.detach().cpu().numpy()
    if img_np.shape[0] == 4:           # drop depth if CHW == 4
        img_np = img_np[1:]
    img_np = img_np.transpose(1, 2, 0)
    img_np = (img_np - img_np.min()) / (img_np.max() - img_np.min() + 1e-8)

    # ─── 2. Decide which networks to plot & lay out the grid ──────────────
    networks = list(pred_maps_dict.keys())          # dynamic!
    n_nets   = len(networks)
    n_cols   = math.ceil(math.sqrt(n_nets))         # square-ish grid
    n_rows   = math.ceil(n_nets / n_cols)

    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(4 * n_cols, 4 * n_rows))
    axes = axes.flatten()

    # ─── 3. Plot each network ─────────────────────────────────────────────
    for ax, net in zip(axes, networks):
        ax.imshow(img_np)
        ax.set_title(net.upper(), fontsize=9)

        # ── GT grasp rectangles (green / yellow) ──
        for gt in gt_grasps:
            if hasattr(gt, "points"):
                pts = gt.points()
                ax.plot([pts[0, 1], pts[3, 1]], [pts[0, 0], pts[3, 0]], c="green")
                ax.plot([pts[1, 1], pts[2, 1]], [pts[1, 0], pts[2, 0]], c="green")
                ax.plot([pts[0, 1], pts[1, 1]], [pts[0, 0], pts[1, 0]], c="yellow")
                ax.plot([pts[2, 1], pts[3, 1]], [pts[2, 0], pts[3, 0]], c="yellow")

        # ── Predicted rectangles (red / blue) ──
        try:
            pred = pred_maps_dict[net]
            grasps_pred = grasp.detect_grasps(
                pred["q"], pred["ang"], pred["width"], no_grasps=2
            )
            for g in grasps_pred:
                pts = g.as_gr.points
                ax.plot([pts[0, 1], pts[3, 1]], [pts[0, 0], pts[3, 0]], c="red")
                ax.plot([pts[1, 1], pts[2, 1]], [pts[1, 0], pts[2, 0]], c="red")
                ax.plot([pts[0, 1], pts[1, 1]], [pts[0, 0], pts[1, 0]], c="blue")
                ax.plot([pts[2, 1], pts[3, 1]], [pts[2, 0], pts[3, 0]], c="blue")
        except Exception as e:
            print(f"⚠️  Could not visualise {net} for img {img_id}: {e}")

        ax.axis("off")

    # Hide any leftover empty axes (if n_rows*n_cols > n_nets)
    for ax in axes[n_nets:]:
        ax.axis("off")

    plt.tight_layout()
    out_path = os.path.join(save_dir, f"ep{epoch}_b{batch_id}_id{img_id}.png")
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"✅ Saved composite image: {out_path}")