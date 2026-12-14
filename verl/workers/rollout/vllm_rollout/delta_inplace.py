"""In-place sparse delta apply for vLLM workers: no load_weights, no full reload.

The receiver gets (hf_name, flat_idx, value) triples and has to find where each HF
element lives in the *live* vLLM parameters (TP slicing, qkv / gate_up fusion,
MoE expert stacking, and on Ascend the post-load MoE transpose). Instead of
re-deriving every model's loader rules, build_map() asks the model itself:

  1. swap every parameter for a CPU int64 probe filled with -1
  2. push each HF tensor through model.load_weights() with value
     code = (hf_id << 32) | flat_index
  3. compress each probe into runs (hf_id, hf_start, pos_start, length); params that
     vllm-ascend stores transposed after loading (FusedMoE w13/w2: transpose(1, 2)) are
     mapped in their pre-transpose layout and converted at apply time
  4. probe only one representative per distinct layer structure and replicate its runs
     to the other layers (memory/time ~ one layer instead of the whole model)
  5. verify sampled runs of every parameter bit-for-bit against the live weights and the
     HF checkpoint the engine booted from

Params that fail verification are reported and their HF tensors go to the
caller's fallback (full-tensor reload). apply() then is one searchsorted over
the runs plus one index_put_ per touched parameter, on device.

All functions run inside a vLLM worker via LLM.collective_rpc(fn, args=...);
state is kept on the worker object as ``self._delta_map``.
"""
import glob
import logging
import math
import re
from contextlib import contextmanager
import os
import time

import torch

logger = logging.getLogger(__file__)

_MOE_TRANSPOSED = ("w13_weight", "w2_weight")  # vllm-ascend AscendUnquantizedFusedMoEMethod


def _sync():
    try:
        torch.npu.synchronize()
    except Exception:
        pass


def _hf_index(model_dir):
    names, shapes, files = [], [], []
    from safetensors import safe_open
    for f in sorted(glob.glob(os.path.join(model_dir, "*.safetensors"))):
        with safe_open(f, framework="pt", device="cpu") as fh:
            for k in fh.keys():
                names.append(k)
                shapes.append(tuple(fh.get_slice(k).get_shape()))
                files.append(f)
    return names, shapes, files


def _runs(code):
    """1-D int64 probe -> maximal runs where the code grows by exactly 1 per position."""
    n = code.numel()
    valid = code >= 0
    brk = torch.ones(n, dtype=torch.bool)
    if n > 1:
        brk[1:] = ((code[1:] - code[:-1]) != 1) | (valid[1:] != valid[:-1])
    starts = brk.nonzero().view(-1)
    ends = torch.cat([starts[1:], torch.tensor([n], dtype=starts.dtype)])
    keep = valid[starts]
    starts, ends = starts[keep], ends[keep]
    c = code[starts]
    return c >> 32, c & 0xFFFFFFFF, starts, ends - starts


def _expand(hs, ps, ln):
    """runs -> (hf flat idx, param flat pos) for every element."""
    tot = int(ln.sum())
    rep = torch.repeat_interleave(torch.arange(ln.numel()), ln)
    off = torch.arange(tot) - torch.repeat_interleave(torch.cumsum(ln, 0) - ln, ln)
    return hs[rep] + off, ps[rep] + off


def _hidden_size(worker):
    mc = getattr(worker.model_runner, "model_config", None) or worker.model_runner.vllm_config.model_config
    cfg = getattr(mc, "hf_text_config", None) or mc.hf_config
    return int(cfg.hidden_size)


def _moe_transposed(pname, live, hidden):
    """vllm-ascend stores w13 as [E, H, 2I] and w2 as [E, I, H] after loading; stock loaders expect
    [E, 2I, H] / [E, H, I]. Decided from the shape so it also holds where no transpose happened."""
    if live.dim() != 3:
        return False
    leaf = pname.rsplit(".", 1)[-1]
    if leaf == "w13_weight":
        return live.shape[1] == hidden and live.shape[2] != hidden
    if leaf == "w2_weight":
        return live.shape[2] == hidden and live.shape[1] != hidden
    return False


def _patch_moe_loaders(model):
    """Post-load MoE Parameters lose weight_loader on vllm-ascend; point them back at FusedMoE's."""
    n = 0
    for _, mod in model.named_modules():
        wl = getattr(mod, "weight_loader", None)
        if callable(wl):
            for an in _MOE_TRANSPOSED:
                q = getattr(mod, an, None)
                if isinstance(q, torch.nn.Parameter) and not hasattr(q, "weight_loader"):
                    q.weight_loader = wl
                    n += 1
    return n


@contextmanager
def moe_reload_views(worker):
    """Make a stock model.load_weights() correct on vllm-ascend MoE: patch the lost weight_loader and
    hand the loaders a transpose(1, 2) *view* of the live storage, so they write the pre-transpose
    layout straight into the post-transpose buffer (no copy, no second process_weights_after_loading)."""
    model = worker.model_runner.model
    _patch_moe_loaders(model)
    hidden = _hidden_size(worker)
    swapped = []
    for pn, p in model.named_parameters():
        if _moe_transposed(pn, p.data, hidden):
            swapped.append((p, p.data))
            p.data = p.data.transpose(1, 2)
    try:
        yield len(swapped)
    finally:
        for p, d in swapped:
            p.data = d


def _sample_runs(hs, ps, ln, max_runs=16, max_elems=1 << 16):
    """Layout mistakes are systematic, so a spread of whole runs (first, last, evenly spaced)
    plus an element cap is enough to catch them without reading the full checkpoint."""
    n = hs.numel()
    if n > max_runs:
        sel = torch.linspace(0, n - 1, max_runs).round().long().unique()
        hs, ps, ln = hs[sel], ps[sel], ln[sel]
    hidx, pos = _expand(hs, ps, ln)
    if hidx.numel() > max_elems:
        sel = torch.randperm(hidx.numel())[:max_elems]
        hidx, pos = hidx[sel], pos[sel]
    return hidx, pos


def build_map(self, model_dir, verify="sample"):
    """verify: "sample" (default, seconds), "full" (every element; slow on big models) or "" (off)."""
    t0 = time.perf_counter()
    # vLLM workers run torch with 1 intra-op thread; the probe is pure CPU work, so borrow cores.
    n_threads = torch.get_num_threads()
    torch.set_num_threads(int(os.getenv("DELTA_MAP_THREADS", "16")))
    try:
        return _build_map(self, model_dir, verify, t0)
    finally:
        torch.set_num_threads(n_threads)


_LAYER = re.compile(r"(?:^|\.)layers\.(\d+)\.")


def _split_layer(name):
    """'model.layers.7.mlp.w' -> (7, 'model.layers.{}.mlp.w'); non-layer names -> (None, name)."""
    m = _LAYER.search(name)
    if not m:
        return None, name
    return int(m.group(1)), name[: m.start(1)] + "{}" + name[m.end(1) :]


def _live_pos(pos, pid, tr_a, tr_b):
    """Pre-transpose flat position -> live flat position for params stored transpose(1, 2)."""
    a, b = tr_a[pid], tr_b[pid]
    t = a > 0
    if bool(t.any()):
        p, aa, bb = pos[t], a[t], b[t]
        e, r = p // (aa * bb), p % (aa * bb)
        pos = pos.clone()
        pos[t] = e * aa * bb + (r % bb) * aa + r // bb
    return pos


def _build_map(self, model_dir, verify, t0):
    from safetensors import safe_open

    model = self.model_runner.model
    params = dict(model.named_parameters())
    pnames = list(params)
    pid_of = {n: i for i, n in enumerate(pnames)}
    names, shapes, files = _hf_index(model_dir)
    id_of = {n: i for i, n in enumerate(names)}
    patched = _patch_moe_loaders(model)
    hidden = _hidden_size(self)
    formats = {}
    try:
        import torch_npu

        for pn, p in params.items():
            f = torch_npu.get_npu_format(p.data)
            if f != 2:  # 2 = ACL_FORMAT_ND
                formats[pn] = int(f)
    except Exception:
        pass

    # Layers with the same (param, HF tensor) structure share one map up to the layer index:
    # probe one representative per structure, replicate to the rest.
    p_layer = {pn: _split_layer(pn) for pn in pnames}
    h_layer = {n: _split_layer(n) for n in names}
    sig = {}
    for pn, (L, tm) in p_layer.items():
        if L is not None:
            sig.setdefault(L, [set(), set()])[0].add((tm, tuple(params[pn].shape)))
    for n, sh in zip(names, shapes):
        L, tm = h_layer[n]
        if L is not None and L in sig:
            sig[L][1].add((tm, sh))
    rep_of, first = {}, {}
    for L in sorted(sig):
        key = (frozenset(sig[L][0]), frozenset(sig[L][1]))
        rep_of[L] = first.setdefault(key, L)
    probe_layers = {None} | set(first.values())

    # transposed MoE params are probed (and addressed) in their pre-transpose layout
    tr_a = torch.zeros(len(pnames), dtype=torch.int64)
    tr_b = torch.zeros(len(pnames), dtype=torch.int64)
    live, grad = {}, {}
    probe_p = [pn for pn in pnames if p_layer[pn][0] in probe_layers]
    for pn in probe_p:
        p = params[pn]
        live[pn], grad[pn] = p.data, p.requires_grad
        p.requires_grad_(False)  # int64 probes cannot carry requires_grad
        shp = list(p.shape)
        if _moe_transposed(pn, p.data, hidden):
            shp[1], shp[2] = shp[2], shp[1]
        p.data = torch.full(shp, -1, dtype=torch.int64)
    for pn in pnames:
        lv = live.get(pn, params[pn].data)
        if _moe_transposed(pn, lv, hidden):  # live [E, B, A] = pre-transpose [E, A, B].transpose(1, 2)
            tr_a[pid_of[pn]], tr_b[pid_of[pn]] = lv.shape[2], lv.shape[1]
    load_errors = {}
    try:
        for n, shp in zip(names, shapes):
            if h_layer[n][0] not in probe_layers:
                continue
            t = torch.arange(math.prod(shp), dtype=torch.int64).add_(id_of[n] << 32).view(shp)
            try:
                model.load_weights([(n, t)])
            except Exception as e:  # noqa: BLE001 - report, the tensor falls back to reload
                load_errors[n] = f"{type(e).__name__}: {e}"[:160]
    finally:
        probes = {pn: params[pn].data for pn in probe_p}
        for pn in probe_p:
            params[pn].data = live[pn]
            params[pn].requires_grad_(grad[pn])
    t_probe = time.perf_counter() - t0

    runs, bad_params = [], {}
    for pn in probe_p:
        code = probes.pop(pn)
        lv = live[pn]
        if code.numel() != lv.numel():
            bad_params[pn] = f"probe {tuple(code.shape)} vs live {tuple(lv.shape)}"
            continue
        if not lv.is_contiguous():
            bad_params[pn] = "live param not contiguous"
            continue
        hid, hs, ps, ln = _runs(code.view(-1))
        del code
        if hid.numel():
            runs.append((torch.full_like(hid, pid_of[pn]), hid, hs, ps, ln))
    del probes

    # replicate representative-layer runs to every layer with the same structure
    rep_runs = {}
    for r in runs:
        L = p_layer[pnames[int(r[0][0])]][0]
        if L is not None:
            rep_runs.setdefault(L, []).append(r)
    n_hf = len(names)
    for L, R in rep_of.items():
        if L == R:
            continue
        pmap = torch.arange(len(pnames))
        hmap = torch.arange(n_hf)
        for pn, (l, tm) in p_layer.items():
            if l == R and tm.format(L) in pid_of:
                pmap[pid_of[pn]] = pid_of[tm.format(L)]
        for n, (l, tm) in h_layer.items():
            if l == R and tm.format(L) in id_of:
                hmap[id_of[n]] = id_of[tm.format(L)]
        for pid, hid, hs, ps, ln in rep_runs.get(R, []):
            if pnames[int(pid[0])] in bad_params:
                bad_params[pnames[int(pmap[pid[0]])]] = "representative layer failed"
                continue
            runs.append((pmap[pid], hmap[hid], hs, ps, ln))

    pid, hid, hs, ps, ln = (torch.cat(x) for x in zip(*runs))
    order = torch.argsort((hid << 32) | hs)
    pid, hid, hs, ps, ln = pid[order], hid[order], hs[order], ps[order], ln[order]

    # verify: mapped live elements must equal the HF checkpoint the engine booted from
    t1 = time.perf_counter()
    if verify:
        handles = {}
        h_ids, h_cnt = torch.unique_consecutive(hid, return_counts=True)
        checked = {}  # sample mode: layout errors are per-parameter, a few HF sources each suffice
        cap = 0 if verify == "full" else int(os.getenv("DELTA_VERIFY_PER_PARAM", "4"))
        s0 = 0
        for h, c in zip(h_ids.tolist(), h_cnt.tolist()):
            sl = slice(s0, s0 + c)
            s0 += c
            todo = [p for p in torch.unique(pid[sl]).tolist() if not cap or checked.get(p, 0) < cap]
            if not todo:
                continue
            f = files[h]
            fh = handles.get(f) or handles.setdefault(f, safe_open(f, framework="pt", device="cpu"))
            ref_all = fh.get_tensor(names[h]).view(-1)
            for p_i in todo:
                checked[p_i] = checked.get(p_i, 0) + 1
                pn = pnames[p_i]
                if pn in bad_params:
                    continue
                m = pid[sl] == p_i
                if verify == "full":
                    hidx, pos = _expand(hs[sl][m], ps[sl][m], ln[sl][m])
                else:
                    hidx, pos = _sample_runs(hs[sl][m], ps[sl][m], ln[sl][m])
                pos = _live_pos(pos, torch.full_like(pos, p_i), tr_a, tr_b)
                lv = params[pn].data.view(-1)
                ref = ref_all[hidx]
                got = lv[pos.to(lv.device)].cpu().to(ref.dtype)
                if not torch.equal(got, ref):
                    bad_params[pn] = f"value mismatch vs {names[h]} ({int((got != ref).sum())}/{ref.numel()})"
        handles.clear()
    t_verify = time.perf_counter() - t1

    fallback_hf = set(load_errors)
    if bad_params:
        bad_t = torch.zeros(len(pnames), dtype=torch.bool)
        bad_t[[pid_of[n] for n in bad_params]] = True
        keep = ~bad_t[pid]
        fallback_hf |= {names[h] for h in torch.unique(hid[~keep]).tolist()}
        pid, hid, hs, ps, ln = pid[keep], hid[keep], hs[keep], ps[keep], ln[keep]
    mapped = set(torch.unique(hid).tolist())
    unmapped = [n for i, n in enumerate(names) if i not in mapped and n not in fallback_hf]

    self._delta_map = {
        "pnames": pnames, "params": params, "id_of": id_of, "tr_a": tr_a, "tr_b": tr_b,
        "key": (hid << 32) | hs, "end": hs + ln, "pid": pid, "ps": ps, "hs": hs, "hid": hid,
    }
    return {
        "hf_tensors": len(names), "params": len(pnames), "runs": int(pid.numel()),
        "probed_layers": sorted(x for x in probe_layers if x is not None), "layers": len(rep_of),
        "fallback_hf": sorted(fallback_hf), "unmapped_hf": unmapped,
        "bad_params": bad_params, "load_errors": load_errors,
        "non_nd_formats": formats, "patched_moe_loaders": patched,
        "probe_s": t_probe, "verify_s": t_verify, "verify": verify, "total_s": time.perf_counter() - t0,
    }


def apply(self, names, idx_list, val_list, check=True):
    """names[i]: HF tensor; idx_list[i]: int32/int64 flat positions; val_list[i]: new values."""
    t0 = time.perf_counter()
    st = self._delta_map
    ids = torch.cat([torch.full((i.numel(),), st["id_of"][n], dtype=torch.int64) for n, i in zip(names, idx_list)])
    idx = torch.cat([i.to(torch.int64) for i in idx_list])
    val = torch.cat(val_list)
    q = (ids << 32) | idx
    j = torch.searchsorted(st["key"], q, right=True) - 1
    jc = j.clamp(min=0)
    ok = (j >= 0) & (st["hid"][jc] == ids) & (idx < st["end"][jc])
    j, idx, val = j[ok], idx[ok], val[ok]
    pid = st["pid"][j]
    pos = _live_pos(st["ps"][j] + (idx - st["hs"][j]), pid, st["tr_a"], st["tr_b"])
    order = torch.argsort(pid)
    pid, pos, val = pid[order], pos[order], val[order]
    uniq, counts = torch.unique_consecutive(pid, return_counts=True)
    t_map = time.perf_counter() - t0
    bad, s = 0, 0
    for p_i, c in zip(uniq.tolist(), counts.tolist()):
        flat = st["params"][st["pnames"][p_i]].data.view(-1)
        dpos = pos[s : s + c].to(flat.device, non_blocking=True)
        dval = val[s : s + c].to(device=flat.device, dtype=flat.dtype, non_blocking=True)
        flat.index_put_((dpos,), dval)
        if check:
            bad += int((flat[dpos] != dval).sum())
        s += c
    _sync()
    return {"applied": int(pos.numel()), "dropped": int((~ok).sum()), "params_touched": int(uniq.numel()),
            "readback_mismatch": bad, "map_s": t_map, "total_s": time.perf_counter() - t0}


def apply_file(self, path, check=True):
    """Payload file written by the receiver: '<name>#idx' / '<name>#val' pairs."""
    from safetensors import safe_open
    names, idxs, vals = [], [], []
    with safe_open(path, framework="pt", device="cpu") as fh:
        for k in fh.keys():
            if k.endswith("#idx"):
                n = k[:-4]
                names.append(n); idxs.append(fh.get_tensor(k)); vals.append(fh.get_tensor(n + "#val"))
    return apply(self, names, idxs, vals, check=check) if names else {"applied": 0}


# --------------------------------------------------------------------------- verl receive path
# These three functions are the whole delta_sharded receive path for the vLLM rollout. They live
# here (rather than in vllm_rollout.py / utils.py) so the touch on verl's own files stays tiny.


def _decode_delta_stream(flushes, timing: dict):
    """DeltaShardedCheckpointEngine flushes -> named tensors for the bucketed IPC channel.

    Seed flushes ("dense") become full ``(name, tensor)``; steady flushes become
    ``(name#idx, int32 positions)`` + ``(name#val, values)`` pairs, which
    :func:`worker_update_weights` scatters into the live parameters. ``timing["wire_s"]`` is the
    time blocked on the engine (zmq manifest + HCCL/NCCL broadcast).
    """
    import json

    it = iter(flushes)
    while True:
        t0 = time.perf_counter()
        try:
            named, _is_last = next(it)
        except StopIteration:
            timing["wire_s"] = timing.get("wire_s", 0.0) + time.perf_counter() - t0
            return
        t1 = time.perf_counter()
        timing["wire_s"] = timing.get("wire_s", 0.0) + t1 - t0
        parts = dict(named)
        spec = json.loads(bytes(parts["__delta_spec__"].cpu().tolist()).decode())
        values = parts["__values__"]
        positions = parts.get("__positions__")
        timing["flushes"] = timing.get("flushes", 0) + 1
        for prm in spec["params"]:
            vals = values[prm["val_start"] : prm["val_end"]]
            if spec["encoding"] == "dense":
                yield prm["name"], vals.view(prm["shape"])
            else:
                assert prm["pos_width"] == 4, prm
                yield prm["name"] + "#idx", positions[prm["pos_start"] : prm["pos_end"]].view(torch.int32)
                yield prm["name"] + "#val", vals
                timing["changed_elems"] = timing.get("changed_elems", 0) + vals.numel()
        timing["decode_s"] = timing.get("decode_s", 0.0) + time.perf_counter() - t1


async def update_weights_delta(adapter, flushes, global_steps: int = None, **kwargs):
    """``ServerAdapter.update_weights`` hook for ``wire_format="delta_flush"``.

    Phases logged per sync (seconds): map (first sync only: probe-built HF->vLLM position map,
    verified against the boot checkpoint), stream (wire + decode + IPC + apply, overlapped),
    reset (KV / prefix cache), plus the worker-side apply and fallback-load times.
    """
    from verl.workers.rollout.vllm_rollout.bucketed_weight_transfer import BucketedWeightSender

    t_start = time.perf_counter()
    timing: dict = {}
    if not getattr(adapter, "_delta_map_built", False):
        # Must run before the seed lands: verification compares the live weights with the
        # checkpoint the server booted from.
        t0 = time.perf_counter()
        infos = await adapter._execute_method("build_delta_map", kwargs={"model_dir": adapter.model_config.local_path})
        adapter._delta_map_built = True
        timing["map_s"] = time.perf_counter() - t0
        for info in infos or []:
            if info.get("fallback_hf") or info.get("bad_params"):
                logger.warning(
                    "delta in-place map: %d HF tensors fall back to full-tensor reload (bad params: %s)",
                    len(info["fallback_hf"]),
                    list(info["bad_params"].items())[:3],
                )

    future = await adapter._execute_method(
        "update_weights_from_ipc_delta", non_block=True, kwargs={"use_shm": adapter.use_shm}
    )
    sender = BucketedWeightSender(
        zmq_handle=adapter.zmq_handle,
        bucket_size_mb=adapter.config.checkpoint_engine.update_weights_bucket_megabytes,
        use_shm=adapter.use_shm,
    )
    t0 = time.perf_counter()
    await sender.async_send_weights(_decode_delta_stream(flushes, timing))
    worker = await future if future is not None else None
    timing["stream_s"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    if adapter._has_server:
        await adapter.server_handle.clear_kv_cache.remote()
        if global_steps is not None:
            await adapter.server_handle.set_global_steps.remote(global_steps)
    timing["reset_s"] = time.perf_counter() - t0
    timing["total_s"] = time.perf_counter() - t_start
    if worker:
        timing["worker_apply_s"] = max(w.get("apply_s", 0.0) for w in worker)
        timing["worker_load_s"] = max(w.get("load_s", 0.0) for w in worker)
        timing["applied"] = sum(w.get("applied", 0) for w in worker)
        timing["dropped"] = sum(w.get("dropped", 0) for w in worker)
    adapter.last_delta_timing = timing
    if adapter.replica_rank == 0 and adapter.rollout_rank == 0:
        logger.warning(
            "delta update v=%s " + " ".join(
                f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in timing.items()
            ),
            global_steps,
        )


def worker_build_map(worker, model_dir: str, verify: str = "sample") -> dict:
    """vLLM worker hook: probe-build the HF -> live-param position map (see :func:`build_map`).

    Must run while the live weights still equal ``model_dir`` (before the first sync). HF tensors
    the map cannot verify keep a CPU mirror here and are reloaded as full tensors when they change.
    """
    from safetensors import safe_open

    info = build_map(worker, model_dir, verify=verify)
    worker._delta_fallback = {}
    if info["fallback_hf"]:
        names, _, files = _hf_index(model_dir)
        want = set(info["fallback_hf"])
        for n, f in zip(names, files):
            if n in want:
                with safe_open(f, framework="pt", device="cpu") as fh:
                    worker._delta_fallback[n] = fh.get_tensor(n)
    return info


def worker_update_weights(worker, use_shm: bool = False) -> dict:
    """vLLM worker hook: receive one delta_sharded sync over the bucketed IPC channel, apply in place.

    Bucket entries are either full tensors (the seed sync) or ``name#idx`` / ``name#val`` pairs
    (steady syncs). Full tensors go through load_weights with the vllm-ascend MoE layout handled
    (:func:`moe_reload_views`); pairs are scattered straight into the live parameters.
    ``process_weights_after_loading`` is deliberately NOT re-run: the live parameters are already in
    their post-processed layout and the map targets exactly that layout.
    """
    from verl.utils.device import get_device_name
    from verl.workers.rollout.vllm_rollout.bucketed_weight_transfer import BucketedWeightReceiver

    if worker.device is None:
        worker.device = torch.device(f"{get_device_name()}:{worker.local_rank}")
    stats = {"apply_s": 0.0, "load_s": 0.0, "applied": 0, "dropped": 0, "full_tensors": 0}
    fallback = getattr(worker, "_delta_fallback", {})
    model = worker.model_runner.model

    def on_bucket(weights):
        names, idxs, vals, full = [], [], [], []
        pending = {}
        for name, t in weights:
            if name.endswith("#idx") or name.endswith("#val"):
                base, kind = name[:-4], name[-3:]
                pending.setdefault(base, {})[kind] = t
                if len(pending[base]) == 2:
                    d = pending.pop(base)
                    if base in fallback:
                        m = fallback[base]
                        m.view(-1)[d["idx"].long().cpu()] = d["val"].cpu().to(m.dtype)
                        full.append((base, m))
                    else:
                        names.append(base)
                        idxs.append(d["idx"].cpu())
                        vals.append(d["val"].cpu())
            else:
                if name in fallback:
                    fallback[name].copy_(t.view(fallback[name].shape))
                full.append((name, t))
        assert not pending, f"unpaired delta entries in one bucket: {list(pending)[:3]}"
        if names:
            t0 = time.perf_counter()
            r = apply(worker, names, idxs, vals, check=False)
            stats["apply_s"] += time.perf_counter() - t0
            stats["applied"] += r["applied"]
            stats["dropped"] += r["dropped"]
        if full:
            t0 = time.perf_counter()
            with moe_reload_views(worker):
                model.load_weights(full)
            stats["load_s"] += time.perf_counter() - t0
            stats["full_tensors"] += len(full)

    BucketedWeightReceiver(zmq_handle=worker._get_zmq_handle(), device=worker.device, use_shm=use_shm).receive_weights(
        on_bucket_received=on_bucket
    )
    return stats
