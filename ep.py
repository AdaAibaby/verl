import re
p = 'verl/checkpoint_engine/delta_checkpoint_engine.py'
s = open(p).read()
NEW_IMPORTS = '''from unittest.mock import patch

import torch
import zmq

from verl.utils.device import get_device_name

from .base import CheckpointEngineRegistry
from .delta_sync.encode import DeltaFlush, DeltaParam
from .delta_sync.encode import checksum as _checksum
from .delta_sync.sparse_gather import gather_slot_entries_to_rank0

try:
    import ray.util.collective as collective

    with patch("importlib.metadata.distributions", return_value=[]):
        import cupy as cp

    from .nccl_checkpoint_engine import MasterMetadata, NCCLCheckpointEngine
except ImportError:
    # Ascend: no cupy / ray NCCL collective. The delta protocol is device-agnostic, so build on
    # HCCLCheckpointEngine (zmq + StatelessProcessGroup) and override only the broadcast seam.
    cp = collective = None
    from .hccl_checkpoint_engine import HCCLCheckpointEngine as NCCLCheckpointEngine
    from .hccl_checkpoint_engine import MasterMetadata
'''
s = re.sub(r'from unittest\.mock import patch.*?from \.nccl_checkpoint_engine import MasterMetadata, NCCLCheckpointEngine\n', NEW_IMPORTS, s, count=1, flags=re.S)
s = s.replace('@CheckpointEngineRegistry.register("delta_sharded")\nclass DeltaShardedCheckpointEngine', 'class DeltaShardedCheckpointEngine', 1)
SEAM = '''        self._bcast_send(pos_u8)
        self._bcast_send(val_u8)

    # Transport seam: the only two methods that touch the broadcast backend.
    def _bcast_send(self, t: torch.Tensor) -> None:
        # Stage into cupy-owned buffers: ray's NCCL broadcast runs on a separate stream with no
        # recordStream on its inputs, so a zero-copy view of a torch tensor freed right after
        # this call would race with allocator reuse.
        arr = cp.empty(t.numel(), dtype=cp.uint8)
        arr[:] = cp.asarray(t)
        collective.broadcast(arr, src_rank=0, group_name=self.group_name)

    def _bcast_recv(self, t: torch.Tensor) -> None:
        collective.broadcast(t, src_rank=0, group_name=self.group_name)
'''
s = re.sub(r'        # Stage into cupy-owned buffers.*?collective\.broadcast\(val_cp, src_rank=0, group_name=self\.group_name\)\n(?=\n    def _publish_values_flush)', SEAM, s, count=1, flags=re.S)
s = re.sub(r'        # cupy-owned staging: same lifetime rationale as _publish_flush\.\n.*?collective\.broadcast\(val_cp, src_rank=0, group_name=self\.group_name\)\n', '        self._bcast_send(val_u8)\n', s, count=1, flags=re.S)
s = s.replace('''        pool = cp.get_default_memory_pool()''', '''        if cp is None:  # HCCL stages plain torch tensors: no cupy pool to release
            return
        pool = cp.get_default_memory_pool()''', 1)
s = s.replace('''                collective.broadcast(val_u8, src_rank=0, group_name=self.group_name)
            else:
                pos = torch.empty(meta["pos_numel"], dtype=torch.uint8, device=get_device_name())
                collective.broadcast(pos, src_rank=0, group_name=self.group_name)
                collective.broadcast(val_u8, src_rank=0, group_name=self.group_name)''', '''                self._bcast_recv(val_u8)
            else:
                pos = torch.empty(meta["pos_numel"], dtype=torch.uint8, device=get_device_name())
                self._bcast_recv(pos)
                self._bcast_recv(val_u8)''', 1)
TAIL = '''

class HCCLDeltaShardedCheckpointEngine(DeltaShardedCheckpointEngine):
    """``delta_sharded`` on Ascend: same delta protocol, HCCL transport.

    On NPU the base class resolves to HCCLCheckpointEngine (see the guarded imports), which already
    provides the zmq PUB/SUB metadata channel, the StatelessProcessGroup rendezvous and the
    rank0 -> rollout topology. This class only swaps the broadcast seam.
    """

    def prepare(self) -> MasterMetadata | None:
        if not self.is_master:
            return None
        return MasterMetadata(zmq_ip=self.ip, zmq_port=self.zmq_port, dist_ip=self.ip, dist_port=self.dist_port)

    def finalize(self):
        if self.rebuild_group and getattr(self, "rank", None) is not None:
            if self.rank >= 0 and self.pyhccl is not None:
                self.pyhccl.destroyComm(self.pyhccl.comm)
                self.pyhccl = None
            self.rank = None
            self.world_size = None
        torch.npu.empty_cache()

    def _bcast_send(self, t: torch.Tensor) -> None:
        # c10d tracks the stream for torch tensors, so no cupy staging; synchronize so the caller
        # may free the buffer on return (mirrors HCCLCheckpointEngine).
        self.pyhccl.broadcast(t, src=0)
        torch.npu.synchronize()

    def _bcast_recv(self, t: torch.Tensor) -> None:
        self.pyhccl.broadcast(t, src=0)
        torch.npu.synchronize()


CheckpointEngineRegistry.register("delta_sharded")(
    DeltaShardedCheckpointEngine if cp is not None else HCCLDeltaShardedCheckpointEngine
)
'''
s = s.rstrip('\n') + '\n' + TAIL
s = s.replace('"cuda"', 'get_device_name()')
open(p, 'w').write(s)
print('engine patched')

p2 = 'verl/checkpoint_engine/base.py'
s = open(p2).read()
s = s.replace('''        if backend == "delta_sharded" and self.rollout_config.name != "sglang":''', '''        if backend == "delta_sharded" and self.rollout_config.name not in ("sglang", "vllm"):''', 1)
open(p2, 'w').write(s)
print('base patched')
