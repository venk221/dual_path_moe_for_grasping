import torch
import torch.nn as nn
import torch.nn.functional as F

class SimpleSoftMoE1(nn.Module):
    """
    A robust and fast baseline for ensembling 2D grasp expert predictions.

    This model solves the slow IOU calculation and low accuracy problems by using
    a proven CNN architecture to learn a spatial fusion of expert maps.

    - Input: A stack of 9 channels (Q, Angle, Width from 3 experts).
    - Output: Four separate, clean grasp prediction maps (pos, cos, sin, width).
    """
    def __init__(self, num_experts: int = 3, channels_per_expert: int = 3, max_grasp_width: float = 150.0):
        super().__init__()
        
        input_channels = num_experts * channels_per_expert
        self.max_grasp_width = max_grasp_width

        # --- The Learnable "Engine" ---
        # This shallow CNN is the key to solving the speed and accuracy issues.
        # It has a spatial receptive field (3x3 and 5x5 kernels) to learn how to
        # combine the expert maps, suppress noise, and create sparse quality maps.
        self.processor = nn.Sequential(
            nn.Conv2d(input_channels, 32, kernel_size=5, padding=2),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )

        # --- Proven Output Heads ---
        # This pattern, borrowed from successful models like GRCNN, uses 1x1 convolutions
        # to generate the final prediction maps from the processed feature space.
        self.pos_head = nn.Conv2d(32, 1, kernel_size=1)
        self.cos_head = nn.Conv2d(32, 1, kernel_size=1)
        self.sin_head = nn.Conv2d(32, 1, kernel_size=1)
        self.width_head = nn.Conv2d(32, 1, kernel_size=1)

        # --- Standard Loss Functions ---
        self.bce_loss_fn = nn.BCEWithLogitsLoss()
        self.mse_loss_fn = nn.MSELoss()

        # Initialize weights for better starting performance
        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.xavier_uniform_(m.weight, gain=nn.init.calculate_gain('relu'))
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, expert_qaw_stack: torch.Tensor):
        """
        Processes the stacked expert maps and returns the final raw predictions.
        
        Args:
            expert_qaw_stack (torch.Tensor): A tensor of shape [B, 9, H, W].

        Returns:
            Tuple[torch.Tensor, ...]: A tuple of four tensors for pos_logits, 
                                      cos_output, sin_output, and width_raw.
        """
        # 1. Spatially process the combined expert maps to create refined features.
        processed_features = self.processor(expert_qaw_stack)
        
        # 2. Generate the raw outputs from the independent heads.
        pos_logits = self.pos_head(processed_features)
        cos_output = self.cos_head(processed_features)
        sin_output = self.sin_head(processed_features)
        width_raw = self.width_head(processed_features)
        
        return pos_logits, cos_output, sin_output, width_raw

    def compute_loss(self, xc: torch.Tensor, yc_list: list):
        """
        Calculates the training loss and prepares the final predictions for evaluation.

        Args:
            xc (torch.Tensor): The full input tensor (e.g., [B, 13, H, W]).
                            This model only uses the first 9 channels.
            yc_list (list): A list of ground truth tensors [pos, cos, sin, width].

        Returns:
            dict: A dictionary containing the total loss and final predictions.
        """
        # This model only operates on the expert outputs.
        expert_qaw_stack = xc[:, :self.processor[0].in_channels]
        
        # Get the raw model outputs (logits).
        pos_logits, pred_cos, pred_sin, pred_width_raw = self.forward(expert_qaw_stack)

        # --- START OF FIX ---
        # Prepare ground truth tensors carefully to ensure correct dimensions.
        gt_pos, gt_cos, gt_sin, gt_width = yc_list

        # Ensure ground truths have a channel dimension (B, C, H, W)
        if gt_pos.ndim == 3: gt_pos = gt_pos.unsqueeze(1)
        if gt_cos.ndim == 3: gt_cos = gt_cos.unsqueeze(1)
        if gt_sin.ndim == 3: gt_sin = gt_sin.unsqueeze(1)
        if gt_width.ndim == 3: gt_width = gt_width.unsqueeze(1)
        
        # Ensure they are the correct float type
        gt_pos = gt_pos.float()
        gt_cos = gt_cos.float()
        gt_sin = gt_sin.float()
        gt_width = gt_width.float()
        # --- END OF FIX ---

        # --- Loss Calculation ---
        # Use the raw logits for stable and correct loss computation.
        pos_loss = self.bce_loss_fn(pos_logits, gt_pos)
        cos_loss = self.mse_loss_fn(pred_cos, gt_cos)
        sin_loss = self.mse_loss_fn(pred_sin, gt_sin)
        width_loss = self.mse_loss_fn(F.relu(pred_width_raw), gt_width)

        total_loss = pos_loss + cos_loss + sin_loss + width_loss

        # --- Final Predictions for Evaluation ---
        # Apply activations and clamps here to create physically plausible outputs.
        final_pos = torch.sigmoid(pos_logits)
        final_cos = torch.clamp(pred_cos, -1.0, 1.0)
        final_sin = torch.clamp(pred_sin, -1.0, 1.0)
        final_width = torch.clamp(F.relu(pred_width_raw), min=0.0, max=self.max_grasp_width)

        eval_preds = {
            'pos': final_pos,
            'cos': final_cos,
            'sin': final_sin,
            'width': final_width
        }
        
        return {'loss': total_loss, 'pred': eval_preds}

















# import torch
# import torch.nn as nn
# import torch.nn.functional as F


# class RawOutputExpertPathway(nn.Module):
#     def __init__(self, hidden_channels: int = 32):
#         super().__init__()
#         self.conv1 = nn.Conv2d(4, hidden_channels, 3, padding=1)  # Q, cos(A), sin(A), W
#         self.conv2 = nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1)
#         self.conv3 = nn.Conv2d(hidden_channels, 4, 1)  # pos, cos, sin, width
#         self.skip_conv = nn.Conv2d(4, 4, 1)

#     def forward(self, x):  # x: (B, 3, H, W)
#         q, a_rad, w = x[:, 0:1], x[:, 1:2], x[:, 2:3]
#         x_eff = torch.cat([q, torch.cos(a_rad), torch.sin(a_rad), w], dim=1)
#         identity = self.skip_conv(x_eff)
#         out = F.relu(self.conv1(x_eff))
#         out = F.relu(self.conv2(out))
#         out = self.conv3(out)
#         return out + identity


# class SimpleSoftMoE(nn.Module):
#     def __init__(self, num_experts: int = 3, original_img_channels: int = 4,
#                  gate_temperature: float = 0.5):
#         super().__init__()
#         self.num_experts = num_experts
#         self.total_iters = 0
#         self.gate_temperature = gate_temperature

#         self.experts = nn.ModuleList([RawOutputExpertPathway() for _ in range(num_experts)])
#         for p in self.experts.parameters():
#             p.requires_grad_(False)

#         gate_in_channels = num_experts * 3 + original_img_channels
#         self.gate_conv = nn.Sequential(
#             nn.Conv2d(gate_in_channels, 64, 3, padding=1),
#             nn.ReLU(inplace=True),
#             nn.Conv2d(64, num_experts, 1)
#         )

#         self.bce = nn.BCEWithLogitsLoss()
#         self.mse = nn.MSELoss()

#     def forward(self, expert_qaw_stack: torch.Tensor, rgbd: torch.Tensor):
#         self.total_iters += 1
#         gate_input = torch.cat([expert_qaw_stack, rgbd], dim=1)
#         gate_logits = self.gate_conv(gate_input) / self.gate_temperature
#         gate_weights = F.softmax(gate_logits, dim=1)

#         outputs = []
#         for i in range(self.num_experts):
#             x_i = expert_qaw_stack[:, i * 3:(i + 1) * 3]
#             y_i = self.experts[i](x_i)
#             outputs.append(y_i)
#         outputs = torch.stack(outputs, dim=1)
#         g = gate_weights.unsqueeze(2)
#         fused = torch.sum(outputs * g, dim=1)
#         return fused, gate_weights

#     # Inside SimpleSoftMoE class
#     def compute_loss(self, xc: torch.Tensor, yc_list: list): # Changed signature
#         # Split xc into expert_qaw_stack and rgbd
#         # Assuming num_experts and original_img_channels are correctly set in __init__
#         # and xc is structured as [expert_outputs_flat, rgbd_flat]
#         expert_total_channels = self.num_experts * 3 # 3 channels (Q,A,W) per expert
        
#         if xc.shape[1] != (expert_total_channels + self.original_img_channels): # self.original_img_channels needs to be set in __init__
#             raise ValueError(f"Input xc channel count {xc.shape[1]} does not match expected "
#                             f"{expert_total_channels + self.original_img_channels}")

#         expert_qaw_stack = xc[:, :expert_total_channels]
#         rgbd_input = xc[:, expert_total_channels:]

#         fused_outputs, gate_weights = self.forward(expert_qaw_stack, rgbd_input)

#         # Prepare GT tensors
#         gt_pos   = yc_list[0]
#         gt_cos   = yc_list[1]
#         gt_sin   = yc_list[2]
#         gt_width = yc_list[3]

#         # Ensure GTs have shape (B,H,W) for loss calculation if predictions are (B,C=1,H,W)
#         # The BCEWithLogitsLoss and MSELoss can handle target (B,H,W) if input is (B,1,H,W) by broadcasting,
#         # but it's often clearer if shapes match perfectly. Or ensure predictions are (B,H,W) for loss.
#         # Current fused is (B,4,H,W). Slicing for loss:
        
#         # Make sure gt shapes are (B, H, W) if they arrive as (B, 1, H, W)
#         if gt_pos.ndim == 4 and gt_pos.shape[1] == 1: gt_pos = gt_pos.squeeze(1)
#         if gt_cos.ndim == 4 and gt_cos.shape[1] == 1: gt_cos = gt_cos.squeeze(1)
#         if gt_sin.ndim == 4 and gt_sin.shape[1] == 1: gt_sin = gt_sin.squeeze(1)
#         if gt_width.ndim == 4 and gt_width.shape[1] == 1: gt_width = gt_width.squeeze(1)
        
#         # Ensure predictions for loss are (B,H,W) to match GT if GT was squeezed
#         loss_val = (self.bce(fused_outputs[:, 0], gt_pos) + # fused_outputs[:,0] is (B,H,W)
#                     self.mse(fused_outputs[:, 1], gt_cos) +
#                     self.mse(fused_outputs[:, 2], gt_sin) +
#                     self.mse(fused_outputs[:, 3], gt_width))

#         # For returning 'pred' to your training loop, ensure it's in the expected (B,C,H,W) format
#         eval_preds = {
#             'pos': torch.sigmoid(fused_outputs[:, 0:1]), # Keep channel dim
#             'cos': fused_outputs[:, 1:2],
#             'sin': fused_outputs[:, 2:3],
#             'width': fused_outputs[:, 3:4]
#         }
        
#         return {'loss': loss_val, 'pred': eval_preds, 'gating_weights': gate_weights.detach()}

