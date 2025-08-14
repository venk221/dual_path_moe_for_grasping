import os, torch, torch.distributed as dist, logging
log = logging.getLogger(__name__)

def init(args):
    if not args.distributed:
        args.rank, args.world_size = 0, 1
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    if args.local_rank == -1:
        args.local_rank = int(os.getenv('LOCAL_RANK', 0))

    dist.init_process_group(args.dist_backend, init_method=args.dist_url)
    torch.cuda.set_device(args.local_rank)

    args.rank       = dist.get_rank()
    args.world_size = dist.get_world_size()
    log.info(f'DDP initialised | rank {args.rank}/{args.world_size} on cuda:{args.local_rank}')
    return torch.device(f'cuda:{args.local_rank}')
