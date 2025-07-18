# File: utils/sanity_checks.py
import torch
import logging

logger = logging.getLogger(__name__)

def apply_sanity_check(expert_features_dict, sanity_check_mode):
    """
    Modifies the expert features dictionary for sanity checking.
    This function operates IN-PLACE on the dictionary.
    """
    if sanity_check_mode is None:
        return # Do nothing for normal run

    logger.warning(f"!!! RUNNING SANITY CHECK: '{sanity_check_mode}' !!!")

    if sanity_check_mode == 'garbage_features':
        for key in expert_features_dict:
            expert_features_dict[key] = torch.randn_like(expert_features_dict[key])
    
    elif sanity_check_mode == 'zero_features':
        for key in expert_features_dict:
            expert_features_dict[key] = torch.zeros_like(expert_features_dict[key])
            
    elif 'single_expert' in sanity_check_mode:
        active_expert = sanity_check_mode.split('_')[-1]
        
        for key in expert_features_dict:
            if key != active_expert:
                logger.info(f"  > Zeroing out features for expert '{key}'")
                expert_features_dict[key] = torch.zeros_like(expert_features_dict[key])
            else:
                logger.info(f"  > Keeping features for active expert '{key}'")