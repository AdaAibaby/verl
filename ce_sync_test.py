import asyncio, os, sys, time, ray
from tests.checkpoint_engine.test_utils import create_rollout_worker_group, create_trainer_worker_group
from verl.checkpoint_engine import CheckpointEngineManager
from verl.single_controller.ray.base import RayResourcePool, split_resource_pool
from verl.utils.device import get_device_name
from verl.workers.config import CheckpointEngineConfig, HFModelConfig, RolloutConfig
BACKEND = sys.argv[1] if len(sys.argv) > 1 else 'nccl'
MODEL = sys.argv[2] if len(sys.argv) > 2 else os.getenv('MODEL', os.getenv('MODEL', '/root/work/sglang-npu-0.5.16/models/Qwen3-0.6B'))
NT, NR, SYNCS = int(os.getenv('NT', 2)), int(os.getenv('NR', 6)), int(os.getenv('SYNCS', 3))
BUCKET = int(os.getenv('BUCKET_MB', 1024))
async def main():
    ray.init(runtime_env={'env_vars': {'HCCL_CONNECT_TIMEOUT': '1500', 'VERL_LOGGING_LEVEL': 'INFO'}})
    cfg = CheckpointEngineConfig(backend=BACKEND, engine_kwargs={BACKEND: {'rebuild_group': False}}, update_weights_bucket_megabytes=BUCKET)
    mc = HFModelConfig(path=MODEL, use_remove_padding=True)
    rc = RolloutConfig(name='vllm', checkpoint_engine=cfg)
    nodes = [int(x) for x in os.getenv('NODES', str(NT + NR)).split(',')]  # e.g. NODES=8,8 for 2 nodes
    pool = RayResourcePool(process_on_nodes=nodes, max_colocate_count=3)
    pool.get_placement_groups(device_name=get_device_name())
    tp, rp = split_resource_pool(pool, [NT, NR])
    actor_wg = create_trainer_worker_group(tp, mc, cfg)
    actor_wg.reset()
    rollout, replicas = await create_rollout_worker_group(rp, mc, rc, True)
    mgr = CheckpointEngineManager(config=cfg, actor_wg=actor_wg, replicas=replicas)
    for i in range(SYNCS):
        t = time.perf_counter()
        await mgr.update_weights()
        dt = time.perf_counter() - t
        rollout.check_weights()
        print(f'[RESULT {BACKEND} NT={NT} NR={NR} bucket={BUCKET}MB] sync {i}: {dt:.2f}s weights_check=PASS', flush=True)
    ray.shutdown()
asyncio.run(main())
