"""Experiment-only DiT observability; no changes to model mathematics."""
import json, os, time
from contextlib import contextmanager, nullcontext
from pathlib import Path
import torch
_ROOT=Path('/run-h3/vdn-usp8.TQChra/lab')
_events=[]
_current_step=None
_captured=set()
_vdn_compact=False
_vdn_full=False
_vdn_full_calls=0

def full_vdn_requested():
    return _vdn_full

def record_full_vdn():
    global _vdn_full_calls
    _vdn_full_calls += 1
_vdn_tile_counts=[0,0]
_vdn_loaded_files=None

def select_vdn_compact(frontend, applicable):
    global _vdn_loaded_files
    if not _vdn_compact:
        return None
    if _vdn_loaded_files is None:
        import hashlib
        import inspect
        actual=Path(inspect.getfile(frontend)).resolve()
        _vdn_loaded_files={name:hashlib.sha256(actual.with_name(name).read_bytes()).hexdigest()
                           for name in ('frontend.py','forward.py','_core.py')}
        assert _vdn_loaded_files == {'frontend.py': '5152e8825a4e269a6222166a827f794ef6f079536e5057ceec889ee866f68c1a', 'forward.py': '94ec4f681df5a0ab31f744d65e071cc057d1010b91e6fdb3d80e1a6f3bd5c571', '_core.py': '8ed3f32b2fe63f70530b3d164a40745c4673e8c04388297d244d72b21a566927'}
    _vdn_tile_counts[0 if applicable else 1] += 1
    return applicable

_video_nz=False
_tile_calls=[0,0]
_q_tiles=[0,0]
_nz_calls=[0,0]

def record_q_tile(selected):
    _q_tiles[0 if selected else 1] += 1

def record_tile(selected):
    _tile_calls[0 if selected else 1] += 1

def video_nz_enabled():
    return _video_nz

def record_nz(selected):
    _nz_calls[0 if selected else 1] += 1

_adaln_off = False
_adaln_batch = False
_adaln_start = None
_adaln_events = []


def prepare_adaln_cache(cache, embedding, model):
    global _adaln_start
    assert _adaln_start is None
    _adaln_start = (cache, cache.hits, cache.misses)
    cache._rsi_prepared_votes = None
    if not _adaln_off:
        cache.prepare(embedding)
        if _adaln_batch:
            _prepare_batched_votes(cache, embedding, model)
        return
    # Invoke the existing no-cache branch in prepare(). Keep any baseline-owned
    # entries available for baseline requests in the same A/B server.
    assert not cache.offload_weights and cache.sidecar is None
    budget = cache.max_bytes
    try:
        cache.max_bytes = 0
        cache.prepare(embedding)
    finally:
        cache.max_bytes = budget

def _prepare_batched_votes(cache, embedding, model):
    import torch
    from torch import nn
    from vllm.distributed import get_tensor_model_parallel_world_size, get_tp_group
    from vllm.model_executor.layers.linear import ColumnParallelLinear

    assert embedding.device.type == 'npu' and len(model.blocks) == 50
    assert get_tensor_model_parallel_world_size() == 8
    modules = tuple(b.adaln_proj for b in model.blocks) + (model.final_layer.adaln_proj,)
    names = tuple(proj._cache_name for proj in modules)
    assert len(set(names)) == 51
    projectors = tuple(proj.linear for proj in modules)
    guarded = (cache._key is not None and cache._input is not None and cache._input() is embedding
               and not cache.offload_weights and cache.sidecar is None
               and not nn.modules.module._global_forward_hooks and not nn.modules.module._global_forward_pre_hooks
               and all(type(p) is ColumnParallelLinear and p.gather_output and p.tp_size == 8 for p in projectors)
               and all(not p._forward_hooks and not p._forward_pre_hooks
                       for p in (model, *model.blocks, model.final_layer, *modules, *projectors)))
    local_hits = [False] * len(names)
    if guarded:
        settings = cache._numerical_settings(embedding.device.type)
        for i, (name, projection) in enumerate(zip(names, projectors)):
            entry = cache._entries.get((cache._key, name, settings))
            if entry is not None:
                try:
                    local_hits[i] = entry[0] == cache._signature(projection)
                except RuntimeError:
                    guarded = False
                    break
    local = torch.tensor([int(guarded), *map(int, local_hits)], dtype=torch.int32, device=embedding.device)
    consensus = get_tp_group().all_reduce(local).tolist()
    if consensus[0] == 8:
        cache._rsi_prepared_votes = dict(zip(names, (vote == 8 for vote in consensus[1:])))


def _control():
    p=Path(os.environ["K5_CAPTURE_CONTROL"])
    return json.loads(p.read_text()) if p.exists() else {}
def _rank():
    import torch.distributed as dist
    return dist.get_rank() if dist.is_initialized() else 0
@contextmanager
def step_context(index):
    global _current_step, _adaln_start
    _current_step=index
    c=_control()
    profiler=nullcontext()
    profile_step = c.get('profile') and index == 3 and _rank() == 0
    if profile_step:
        import torch_npu
        path=_ROOT/'results'/c['attempt']/'step4-traces'/('rank'+str(_rank()))
        path.mkdir(parents=True,exist_ok=True)
        profiler=torch_npu.profiler.profile(
            activities=[torch_npu.profiler.ProfilerActivity.CPU,torch_npu.profiler.ProfilerActivity.NPU],
            schedule=torch_npu.profiler.schedule(wait=0,warmup=0,active=1,repeat=1),
            experimental_config=torch_npu.profiler._ExperimentalConfig(profiler_level=torch_npu.profiler.ProfilerLevel.Level1, aic_metrics=torch_npu.profiler.AiCMetrics.PipeUtilization),
            record_shapes=True,with_stack=False,profile_memory=False,
            on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(str(path),analyse_flag=True))
    with profiler as active_profile:
        start=torch.npu.Event(enable_timing=True);stop=torch.npu.Event(enable_timing=True)
        start.record()
        with torch.profiler.record_function('VDN_RSI_DiT_step_'+str(index+1)):
            yield
        stop.record()
        _events.append((index,start,stop))
        if _adaln_start is not None:
            cache, hits, misses = _adaln_start
            _adaln_events.append({
                "index": index, "disabled": _adaln_off, "hits": cache.hits-hits,
                "misses": cache.misses-misses, "resident_bytes": cache._bytes,
                "batched": _adaln_batch,
                "globally_agreed_hits": (sum(cache._rsi_prepared_votes.values())
                                          if cache._rsi_prepared_votes is not None else None),
            })
            cache._rsi_prepared_votes = None
            _adaln_start = None
        if profile_step:active_profile.step()
_step_context_without_frame_arrivals = step_context

@contextmanager
def step_context(index):
    from frame_reduce_arrivals import observe

    from k5_gc_observe import trace_step

    control = _control()
    with trace_step(index, control, _rank()):
        with observe(index, control.get("profile"), receipt_dir=_ROOT / "results" / control["attempt"] if control.get("profile") else None):
            with _step_context_without_frame_arrivals(index):
                yield

def finish(video,audio):
    global _vdn_full_calls
    from k5_gc_observe import flush

    c=_control()
    flush(c)
    from vllm_omni.diffusion.models.minimax_h3 import vdn_readout_fused as rsi_readout
    if c:
        path=_ROOT/'results'/c['attempt']/f"{c['label']}-readout-dispatch-rank{_rank()}.json"
        path.write_text(json.dumps({'enabled':rsi_readout._ENABLED, **rsi_readout.snapshot_stats()}))
    if not c:
        _events.clear()
        return
    rank=_rank()
    if c.get('label'):
        out=_ROOT/'results'/c['attempt']
        from fla_npu.ops.vdn import _manual as vdn_manual
        cache_info = getattr(getattr(vdn_manual, "_device_bounds", None), "cache_info", None)
        (out/f"static-bounds-rank{rank}.json").write_text(json.dumps({
            "rank": rank,
            "wrapper": str(Path(vdn_manual.__file__).resolve()),
            "bounds_cache": cache_info()._asdict() if callable(cache_info) else None,
        }))
        (out/f"{c['label']}-vdn-tile-rank{rank}.json").write_text(json.dumps({
            "compact_calls": _vdn_tile_counts[0], "compact_fallback": _vdn_tile_counts[1],
            "loaded_files": _vdn_loaded_files if _vdn_compact else None,
        }))
        _vdn_tile_counts[:]=[0,0]
        (out/f"{c['label']}-full-vdn-rank{rank}.json").write_text(json.dumps({
            "calls": _vdn_full_calls, "torch_deterministic": torch.are_deterministic_algorithms_enabled(),
        }))
        _vdn_full_calls=0
    if c.get('label'):
        out=_ROOT/'results'/c['attempt']
        (out/f"{c['label']}-tile-nz-rank{rank}.json").write_text(json.dumps({
            "tile_writes": _tile_calls[0], "tile_fallback": _tile_calls[1],
            "q_tiles": _q_tiles[0], "q_fallback": _q_tiles[1],
            "nz_calls": _nz_calls[0], "nz_fallback": _nz_calls[1],
        }))
        _tile_calls[:]=[0,0]
        _q_tiles[:]=[0,0]
        _nz_calls[:]=[0,0]
    if _events:
        _events[-1][2].synchronize()
        row={'label':c.get('label'),'rank':rank,'profile':bool(c.get('profile')),
             'steps':[{'index':i,'ms':a.elapsed_time(b)} for i,a,b in _events],
             'first_to_last_ms':_events[0][1].elapsed_time(_events[-1][2]),
             'laser_variant':c.get('laser_variant')}
        out=_ROOT/'results'/c['attempt']
        out.mkdir(parents=True,exist_ok=True)
        with (out/('dit-events-rank'+str(rank)+'.jsonl')).open('a') as f:f.write(json.dumps(row)+'\n')
        if rank==0: print('VDN_RSI_DIT_EVENTS',json.dumps(row),flush=True)
    _events.clear()
    if _adaln_events:
        (out/f"{c['label']}-adaln-rank{rank}.json").write_text(json.dumps(_adaln_events))
        _adaln_events.clear()
    if c.get('quality') and rank==0:
        out=_ROOT/'results'/c['attempt']/(c['label']+'-denoised.pt')
        torch.save({'video':video.detach().cpu(),'audio':audio.detach().cpu()},out)
        print('VDN_RSI_QUALITY_DUMP',out,flush=True)


def capture_laser_inputs(query,key,value,window,scale,input_scale):
    if _current_step!=3 or _rank()!=0:return
    c=_control()
    if not c.get('quality'):return
    token=(c['attempt'],c['label'])
    if token in _captured:return
    _captured.add(token)
    from dataclasses import asdict
    import hashlib
    tensors={name:t.detach().cpu().contiguous() for name,t in [('query',query),('key',key),('value',value)]}
    hashes={name:hashlib.sha256(t.view(torch.uint8).numpy().tobytes()).hexdigest() for name,t in tensors.items()}
    out=_ROOT/'results'/c['attempt']
    (out/(c['label']+'-laser-input-hashes.json')).write_text(json.dumps({'window':asdict(window),'scale':scale,'input_scale':input_scale,'hashes':hashes},indent=2))
    if c['label']=='quality-01':
        torch.save({**tensors,'window':asdict(window),'scale':scale,'input_scale':input_scale},out/'step4-block1-laser-inputs.pt')


def capture_dit_start(inputs):
    c=_control()
    if not c.get('quality') and c.get('boundary')!='record':return
    import hashlib
    rows={}
    def walk(name,value):
        if isinstance(value,torch.Tensor):
            t=value.detach().cpu().contiguous()
            rows[name]={'shape':list(t.shape),'dtype':str(t.dtype),'sha256':hashlib.sha256(t.view(torch.uint8).numpy().tobytes()).hexdigest()}
        elif isinstance(value,dict):
            for k,v in value.items():walk(name+'.'+str(k),v)
        elif isinstance(value,(list,tuple)):
            for k,v in enumerate(value):walk(name+'.'+str(k),v)
    for name in ['video_rows','audio_rows','cond_anchor','audio_anchor','sigmas_video','sigmas_audio']:walk(name,inputs[name])
    walk('branch.static_kwargs',inputs['branch'].static_kwargs)
    out=_ROOT/'results'/c['attempt']/(c['label']+'-dit-input-hashes-rank'+str(_rank())+'.json')
    out.write_text(json.dumps(rows,indent=2))


def prepare_dit_inputs(inputs):
    global _vdn_compact, _vdn_full
    global _video_nz
    global _adaln_off, _adaln_batch
    c=_control()
    from vllm_omni.diffusion.attention.backends.vdnh3_npu import select_laser_for_request
    laser_variant=c.get("laser_variant", "FUSED")
    assert laser_variant in ("FUSED", "BATCH", "FULL")
    _vdn_full = laser_variant == "FULL"
    _vdn_compact = laser_variant in ("BATCH", "FULL")
    _adaln_off = True
    _adaln_batch = False
    from vllm_omni.diffusion.models.minimax_h3 import vdn_readout_fused as rsi_readout
    rsi_readout._ENABLED = True
    rsi_readout.reset_stats()
    _video_nz = laser_variant == "BATCH" and False
    provider = "P0" if laser_variant == "FUSED" else "TILEQ"
    if os.environ.get("K5_VDN_NPU_PROVIDER") != "eagle_bsa":
        select_laser_for_request(provider)
    mode = c.get("midblock_native_prefetch", 0)
    if mode not in (0, 1):
        raise ValueError(f"Invalid K5 joint configuration: {mode}")
    for name in ('K5_NATIVE_BLOCK9_ACTIVE', 'K5_NATIVE_HOT_ACTIVE', 'K5_NATIVE_FIXED_TAIL_ACTIVE', 'K5_STATIC_VDN_BOUNDS', 'K5_COALESCE_LASER_GUARDS', 'K5_SP8_GUARD_READBACK_STREAM', 'K5_SP8_TARGETED_H2D_QUEUE'):
        os.environ[name] = str(mode if name == "K5_SP8_TARGETED_H2D_QUEUE" else 1)
    mid_tail_lane = c.get("mid_tail_copy_lane", 0)
    if mid_tail_lane not in (0, 1):
        raise ValueError(f"Invalid K5 B24–B30 H2D configuration: {mid_tail_lane}")
    os.environ["K5_MID_TAIL_COPY_LANE"] = str(mid_tail_lane)
    head_native = c.get("head_native_h2d", 0)
    if head_native not in (0, 1):
        raise ValueError(f"Invalid K5 B1–B2 H2D configuration: {head_native}")
    os.environ["K5_HEAD_NATIVE_H2D"] = str(head_native)
    carry_first = c.get("carry_first_weight", 0)
    if carry_first not in (0, 1):
        raise ValueError(f"Invalid K5 cross-step prefetch configuration: {carry_first}")
    os.environ["K5_CROSS_STEP_PREFETCH"] = str(carry_first)
    residual_copy = c.get("residual_copy", 0)
    if residual_copy not in (0, 1):
        raise ValueError(f"Invalid K5 residual copy configuration: {residual_copy}")
    os.environ["K5_RESIDUAL_COPY"] = str(residual_copy)
    late_shared = c.get("late_shared_lane", 0)
    if late_shared not in (0, 1):
        raise ValueError(f"Invalid K5 late shared lane configuration: {late_shared}")
    os.environ["K5_LATE_SHARED_LANE"] = str(late_shared)
    os.environ["VDN_RSI_ASYNC_SOFTMAX_AR"] = "0"
    if c.get("laser_variant"):
        out=_ROOT/'results'/c['attempt']
        (out/f"{c['label']}-selection-rank{_rank()}.json").write_text(json.dumps({
            "rank":_rank(), "label":c["label"], "variant":laser_variant, "provider":provider,
            "hccl_deterministic":os.environ.get("HCCL_DETERMINISTIC"),
            "async_softmax_ar":os.environ["VDN_RSI_ASYNC_SOFTMAX_AR"],
        }))
    if c.get('boundary'):
        assert c['attempt'].startswith('K4-')
        directory=_ROOT/'results'/c['attempt']/'quality-boundary';directory.mkdir(exist_ok=True)
        assert c['boundary_set'] in ('first','second')
        path=directory/(c['boundary_set']+'-rank'+str(_rank())+'.pt')
        if c['boundary']=='record':
            assert not path.exists(), 'do not replace frozen DiT boundary'
            temporary=path.with_suffix('.tmp')
            torch.save(inputs,temporary);temporary.replace(path)
        elif c['boundary']=='replay':
            assert path.is_file(), 'missing frozen DiT boundary'
            # Trusted file created by this campaign, never an external pickle.
            inputs=torch.load(path,weights_only=False)
        else:raise ValueError('unknown boundary mode')
    capture_dit_start(inputs)
    return inputs
