# File: utils/logging_setup.py
import os
import sys
import logging

def setup_logging(args, curr_time):
    """Sets up logging configuration."""
    log_dir = os.path.join(args.log_base_dir, args.net_type, args.model, curr_time)
    os.makedirs(log_dir, exist_ok=True)
    log_filename = os.path.join(log_dir, f"train_study_{args.model}_{curr_time}.log")

    logger = logging.getLogger() # Get root logger
    if logger.hasHandlers():
        for handler in logger.handlers[:]:
            logger.removeHandler(handler)
            handler.close()

    logger.setLevel(logging.INFO)
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')

    file_handler = logging.FileHandler(log_filename, mode='w')
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    logging.info(f"Logging configured. Log file: {log_filename}")