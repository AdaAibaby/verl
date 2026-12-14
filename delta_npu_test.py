import asyncio, hashlib, os, sys, time, json, ray, torch
from tests.checkpoint_engine.test_utils import MockReplica, MockServerAdapter, TrainingWorkerTest
from verl.checkpoint_engine import CheckpointEngineManager, CheckpointEngineWorker
from verl.single_controller.base.decorator import Dispatch, register
from verl.single_controller.ray import RayClassWithInitArgs, RayResourcePool, RayWorkerGroup
from verl.single_controller.ray.base import split_resource_pool
from verl.utils.device import get_device_name
from verl.workers.config import CheckpointEngineConfig, FSDPEngineConfig, HFModelConfig, RolloutConfig
from verl.workers.engine_workers import TrainingWorkerConfig
def h(t):
    return hashlib.md5(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()[:12]
class DeltaTrainer(TrainingWorkerTest):
    @register(dispatch_mode=Dispatch.ONE_TO_ALL, blocking=False)
    async def update_weights(self, global_steps=None, mode='auto'):
        return await self.checkpoint_engine.send_weights(self.engine, global_steps=global_steps)
    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def perturb(self, density=0.001, seed=0):
        g = torch.Generator().manual_seed(seed * 100 + torch.distributed.get_rank())
        n = 0
        with torch.no_grad():
            for p in self.engine.module.parameters():
                d = p.data
                t = d.to_local() if hasattr(d, 'to_local') else d
                if t.numel() == 0 or t.element_size() not in (2, 4):
                    continue
                itype = torch.int16 if t.element_size() == 2 else torch.int32
                k = max(1, int(t.numel() * density))
                idx = torch.randint(0, t.numel(), (k,), generator=g).to(t.device)
                t.reshape(-1).view(itype)[idx] += (1 << 16) if itype is torch.int32 else 1
                n += k
        return n
    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def export_hash(self):
        params, _ = self.engine.get_per_tensor_param()
        out = {name: h(t.to(torch.bfloat16)) for name, t in params}
        return out if torch.distributed.get_rank() == 0 else None
class DeltaAdapter(MockServerAdapter):
    def __init__(self, config, model_config):
        super().__init__(config, model_config, False)
        self.mirror = {}
        self.stats = {}
    async def update_weights(self, weights, **kwargs):
        assert kwargs.get('wire_format') == 'delta_flush', kwargs
        nf = nchg = nb = 0
        for named, is_last in weights:
            parts = dict(named)
            spec = json.loads(bytes(parts['__delta_spec__'].cpu().tolist()).decode())
            vals = parts['__values__'].cpu()
            pos = parts['__positions__'].cpu() if '__positions__' in parts else None
            nf += 1
            nb += vals.numel() * vals.element_size() + (pos.numel() if pos is not None else 0)
            for prm in spec['params']:
                v = vals[prm['val_start']:prm['val_end']]
                if spec['encoding'] == 'dense':
                    self.mirror[prm['name']] = v.clone().view(prm['shape'])
                else:
                    idx = pos[prm['pos_start']:prm['pos_end']].view(torch.int32).long()
                    self.mirror[prm['name']].reshape(-1)[idx] = v
                    nchg += idx.numel()
        self.stats = {'flushes': nf, 'changed_elems': nchg, 'wire_bytes': nb}
class DeltaCEWorker(CheckpointEngineWorker):
    def __init__(self, rollout_config, model_config, *a, **kw):
        super().__init__(rollout_config, model_config, DeltaAdapter(rollout_config, model_config), *a, **kw)
    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def mirror_hash(self):
        return {k: h(v) for k, v in self.server_adapter.mirror.items()}, self.server_adapter.stats
NT, NR, SYNCS = int(os.getenv('NT', 2)), int(os.getenv('NR', 6)), int(os.getenv('SYNCS', 4))
DENS = float(os.getenv('DENS', 0.001))
MODEL = os.getenv('MODEL', '/root/work/sglang-npu-0.5.16/models/Qwen3-0.6B')
async def main():
    ray.init(runtime_env={'env_vars': {'HCCL_CONNECT_TIMEOUT': '1500', 'VERL_LOGGING_LEVEL': 'WARN'}})
    cfg = CheckpointEngineConfig(backend='delta_sharded', update_weights_bucket_megabytes=1024)
    mc = HFModelConfig(path=MODEL, use_remove_padding=True)
    rc = RolloutConfig(name='vllm', checkpoint_engine=cfg)
    nodes = [int(x) for x in os.getenv('NODES', str(NT + NR)).split(',')]  # e.g. NODES=8,8 for 2 nodes
    pool = RayResourcePool(process_on_nodes=nodes, max_colocate_count=3)
    pool.get_placement_groups(device_name=get_device_name())
    tpool, rpool = split_resource_pool(pool, [NT, NR])
    eng = FSDPEngineConfig(forward_only=True, fsdp_size=tpool.world_size, strategy='fsdp')
    tcfg = TrainingWorkerConfig(model_type='language_model', model_config=mc, engine_config=eng)
    tinit = RayClassWithInitArgs(cls=ray.remote(DeltaTrainer), config=tcfg, checkpoint_engine_config=cfg)
    actor_wg = RayWorkerGroup(resource_pool=tpool, ray_cls_with_init=tinit, device_name=get_device_name())
    actor_wg.reset()
    rinit = RayClassWithInitArgs(cls=ray.remote(DeltaCEWorker), model_config=mc, rollout_config=rc)
    rwg = RayWorkerGroup(resource_pool=rpool, ray_cls_with_init=rinit, device_name=get_device_name())
    replicas = [MockReplica(replica_rank=i, config=rc, model_config=mc) for i in range(rwg.world_size)]
    await asyncio.gather(*[r.init_hybrid(rwg) for r in replicas])
    mgr = CheckpointEngineManager(config=cfg, actor_wg=actor_wg, replicas=replicas)
    for i in range(SYNCS):
        if i:
            nch = actor_wg.perturb(DENS, i)
            print(f'perturb {i}: {sum(x for x in nch if x)} elems changed on trainer shards', flush=True)
        t = time.perf_counter()
        await mgr.update_weights(global_steps=i)
        dt = time.perf_counter() - t
        ref = [x for x in actor_wg.export_hash() if x][0]
        got = rwg.mirror_hash()
        bad = [(w, k) for w, (mh, st) in enumerate(got) for k, v in ref.items() if mh.get(k) != v]
        st = got[0][1]
        print(f'[RESULT delta_sharded NT={NT} NR={NR} dens={DENS}] sync {i}: {dt:.2f}s flushes={st["flushes"]} changed={st["changed_elems"]} wire={st["wire_bytes"]/2**20:.2f}MiB tensors={len(ref)} mismatch={len(bad)} {bad[:3]}', flush=True)
    ray.shutdown()
asyncio.run(main())
