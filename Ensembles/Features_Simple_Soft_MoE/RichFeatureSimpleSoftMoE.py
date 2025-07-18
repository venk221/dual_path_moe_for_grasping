# File: Ensembles/SoftMoE/rich_feature_soft_moe.py
import torch
import torch.nn as nn
import torch.nn.functional as F

class RichFeatureExpertPathway(nn.Module): # Name kept, but logic adapted
    """
    ADAPTED: Processes a 3-channel QAW input from one raw expert,
    learns a richer intermediate representation, and then outputs 4 grasp parameter maps.
    """
    def __init__(self,
                 in_expert_feature_channels=3,  # NOW EXPECTING 3 (Q,A,W)
                 out_grasp_channels=4,          # pos, cos, sin, width
                 intermediate_channels_pathway_1=16, # For internal enrichment
                 intermediate_channels_pathway_2=32, # For internal enrichment
                 img_h=300, img_w=300):
        super().__init__()
        # This pathway now creates "rich features" internally from the 3-channel input
        self.conv_block1 = nn.Sequential(
            nn.Conv2d(in_expert_feature_channels, intermediate_channels_pathway_1, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(intermediate_channels_pathway_1, intermediate_channels_pathway_1, kernel_size=3, padding=1),
            nn.ReLU(inplace=True)
        )
        self.conv_block2 = nn.Sequential(
            nn.Conv2d(intermediate_channels_pathway_1, intermediate_channels_pathway_2, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(intermediate_channels_pathway_2, intermediate_channels_pathway_2, kernel_size=3, padding=1),
            nn.ReLU(inplace=True)
        )
        # Final projection to grasp parameters
        self.output_head = nn.Conv2d(intermediate_channels_pathway_2, out_grasp_channels, kernel_size=1)

    def forward(self, raw_expert_qaw_maps): # Input is now the 3-channel QAW
        # raw_expert_qaw_maps: (batch_size, 3, H, W)
        x = self.conv_block1(raw_expert_qaw_maps)
        x = self.conv_block2(x)
        x_grasp_params = self.output_head(x) # (batch_size, 4, H, W)
        return x_grasp_params

class RichFeatureSimpleSoftMoE(nn.Module): # Name kept, but logic adapted
    """
    ADAPTED: Simple SoftMoE that takes 3-channel (QAW) maps from N raw experts
    plus the original image input.
    Each pathway (RichFeatureExpertPathway, now adapted) processes one expert's
    3-channel QAW map, internally creating richer features.
    A global gate weights the outputs of these pathways.
    """
    def __init__(self,
                 num_raw_experts,
                 original_img_channels,
                 channels_per_expert_feature_map, # THIS WILL BE 3 when called from create_model
                 final_output_grasp_channels=4,
                 img_h=300, img_w=300,
                 # Parameters for the adapted RichFeatureExpertPathway's internal layers
                 pathway_intermediate_channels_1=16,
                 pathway_intermediate_channels_2=32,
                 gating_hidden_dim=64, # Adjusted as gating input is based on 3-ch QAWs
                 use_original_img_for_gating=True):
        super().__init__()

        # Assertion to ensure this class is used correctly with 3-channel expert inputs
        # if channels_per_expert_feature_map != 3:
        #     print(f"Warning: {self.__class__.__name__} is adapted for 3-channel QAW inputs per expert, "
        #                  f"but received channels_per_expert_feature_map={channels_per_expert_feature_map}. "
        #                  f"Ensure create_model passes 3 for this parameter.")
            # Or raise ValueError if strictness is desired:
            # raise ValueError(f"{self.__class__.__name__} expects channels_per_expert_feature_map=3 "
            #                  f"due to dataset constraint. Got {channels_per_expert_feature_map}")


        self.num_raw_experts = num_raw_experts
        self.original_img_channels = original_img_channels
        # This parameter name is kept for consistency with your call, but it refers to the 3-channel QAW input block
        self.channels_per_expert_input_block = channels_per_expert_feature_map # Should be 3
        self.final_output_grasp_channels = final_output_grasp_channels
        self.img_h = img_h
        self.img_w = img_w
        self.use_original_img_for_gating = use_original_img_for_gating

        # Total channels from all raw experts' QAW input blocks
        self.total_raw_expert_input_channels = num_raw_experts * self.channels_per_expert_input_block # num_experts * 3

        # 1. Expert Pathways (using the adapted RichFeatureExpertPathway)
        self.expert_pathways = nn.ModuleList(
            [RichFeatureExpertPathway( # This pathway now takes 3 channels and enriches internally
                in_expert_feature_channels=self.channels_per_expert_input_block, # Will be 3
                intermediate_channels_pathway_1=pathway_intermediate_channels_1,
                intermediate_channels_pathway_2=pathway_intermediate_channels_2,
                out_grasp_channels=self.final_output_grasp_channels,
                img_h=img_h, img_w=img_w
            ) for _ in range(num_raw_experts)]
        )

        # 2. Gating Network (Router)
        # Input to gate is based on the 3-channel QAWs and original image
        gating_input_feature_dim = self.total_raw_expert_input_channels
        if self.use_original_img_for_gating and self.original_img_channels > 0:
            gating_input_feature_dim += original_img_channels
        
        if gating_input_feature_dim <= 0:
            raise ValueError("gating_input_feature_dim must be > 0. Check expert/original image channel configs.")

        self.gate_fc1 = nn.Linear(gating_input_feature_dim, gating_hidden_dim)
        self.gate_fc2 = nn.Linear(gating_hidden_dim, num_raw_experts)

        # Loss functions
        self.bce_loss = nn.BCEWithLogitsLoss()
        self.mse_loss = nn.MSELoss()

    def forward(self, x_combined):
        batch_size = x_combined.shape[0]

        # Separate raw expert QAW inputs and original image
        # Assumes expert QAW inputs are first, then original image channels
        raw_expert_qaw_all_stacked = x_combined[:, :self.total_raw_expert_input_channels, :, :]
        original_image_features = x_combined[:, self.total_raw_expert_input_channels:, :, :]

        # --- Gating Mechanism ---
        gating_tokens = []
        # Use the raw QAW for gating (as it's the direct expert output signal)
        pooled_raw_expert_qaw = F.adaptive_avg_pool2d(raw_expert_qaw_all_stacked, (1, 1)).view(batch_size, -1)
        gating_tokens.append(pooled_raw_expert_qaw)
        
        if self.use_original_img_for_gating and self.original_img_channels > 0:
            pooled_original_img = F.adaptive_avg_pool2d(original_image_features, (1, 1)).view(batch_size, -1)
            gating_tokens.append(pooled_original_img)
        
        gating_input_mlp = torch.cat(gating_tokens, dim=1)

        gate_logits = self.gate_fc2(F.relu(self.gate_fc1(gating_input_mlp)))
        gating_weights = F.softmax(gate_logits, dim=1)

        # --- Process through Expert Pathways and Combine ---
        all_pathway_processed_outputs = []
        for i in range(self.num_raw_experts):
            start_channel = i * self.channels_per_expert_input_block # Slicing 3 channels
            end_channel = start_channel + self.channels_per_expert_input_block
            
            single_expert_qaw_input = raw_expert_qaw_all_stacked[:, start_channel:end_channel, :, :]
            
            # This pathway now takes 3 channels and enriches internally
            pathway_processed_output = self.expert_pathways[i](single_expert_qaw_input)
            all_pathway_processed_outputs.append(pathway_processed_output)

        stacked_pathway_outputs = torch.stack(all_pathway_processed_outputs, dim=1)
        g_w = gating_weights.view(batch_size, self.num_raw_experts, 1, 1, 1)
        final_output_map_logits = torch.sum(stacked_pathway_outputs * g_w, dim=1)

        pred_pos_logits = final_output_map_logits[:, 0:1, :, :]
        pred_cos = final_output_map_logits[:, 1:2, :, :]
        pred_sin = final_output_map_logits[:, 2:3, :, :]
        pred_width_logits = final_output_map_logits[:, 3:4, :, :]

        return {
            'pos_logits': pred_pos_logits,
            'cos': pred_cos,
            'sin': pred_sin,
            'width_logits': pred_width_logits,
            'gating_weights': gating_weights
        }

    def compute_loss(self, x_combined, y_true_list):
        # Assuming y_true_list[i] elements are (B, 1, H, W) or (B,H,W)
        # If (B,H,W) -> unsqueeze. If (B,1,H,W) -> use directly.
        gt_pos = y_true_list[0]
        gt_sin = y_true_list[1]
        gt_cos = y_true_list[2]
        gt_width = y_true_list[3]

        # Defensive check for gt shapes (if they are (B,H,W) then unsqueeze)
        # This should be handled by your dataloader or earlier in the train loop ideally,
        # but can be put here if gt_true_list structure is variable.
        if gt_pos.ndim == 3: gt_pos = gt_pos.unsqueeze(1)
        if gt_sin.ndim == 3: gt_sin = gt_sin.unsqueeze(1)
        if gt_cos.ndim == 3: gt_cos = gt_cos.unsqueeze(1)
        if gt_width.ndim == 3: gt_width = gt_width.unsqueeze(1)

        predictions = self.forward(x_combined)

        loss_pos = self.bce_loss(predictions['pos_logits'], gt_pos)
        loss_cos = self.mse_loss(predictions['cos'], gt_cos)
        loss_sin = self.mse_loss(predictions['sin'], gt_sin)
        loss_width = self.mse_loss(predictions['width_logits'], gt_width)

        total_loss = loss_pos + loss_cos + loss_sin + loss_width
        
        eval_preds = {
            'pos': torch.sigmoid(predictions['pos_logits']),
            'cos': predictions['cos'],
            'sin': predictions['sin'],
            'width': predictions['width_logits'] # Adjust based on how width is predicted/normalized
        }
        
        return {
            'loss': total_loss,
            'loss_pos': loss_pos.detach(),
            'loss_cos': loss_cos.detach(),
            'loss_sin': loss_sin.detach(),
            'loss_width': loss_width.detach(),
            'pred': eval_preds,
            'gating_weights': predictions['gating_weights'].detach()
        }