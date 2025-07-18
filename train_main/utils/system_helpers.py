import os, random, numpy as np, torch, logging, subprocess
logger = logging.getLogger(__name__)

def set_seed(seed: int, deterministic: bool=False):
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        logger.warning('Deterministic mode enabled (may reduce speed).')
    else:
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True
    logger.info(f"Seeds set to {seed}, deterministic={deterministic}")


def make_worker_init_fn(seed:int):
    def _fn(worker_id):
        s = seed + worker_id
        random.seed(s); np.random.seed(s); torch.manual_seed(s)
        if torch.cuda.is_available(): torch.cuda.manual_seed(s)
    return _fn


def dump_environment(path: str):
    try:
        out = subprocess.check_output(['python','-m','pip','freeze'], text=True)
        with open(path,'w') as f: f.write(out)
        logger.info(f"Environment freeze saved to {path}")
    except Exception as e:
        logger.error(f"Failed to freeze environment: {e}")


def save_trial_metadata(path: str, meta: dict):
    import json
    with open(path,'w') as f: json.dump(meta, f, indent=2, sort_keys=True)