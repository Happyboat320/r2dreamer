import mmap
import warnings
from collections import deque
from pathlib import Path

import torch
from tensordict import TensorDict
from torchrl.data.replay_buffers import LazyMemmapStorage, LazyTensorStorage, ReplayBuffer
from torchrl.data.replay_buffers.samplers import SliceSampler

# Compact storage dtypes used inside the replay buffer to cut host/GPU RAM and PCIe traffic.
# Sampled batches are unpacked back to float32 on the learner device before entering the model.
COMPACT_STORAGE_DTYPES = {
    "deter": torch.bfloat16,
    "stoch": torch.uint8,
    "equipped": torch.uint8,
    "inventory": torch.int16,
    "inventory_max": torch.int16,
}

REPLAY_RAW_FORMAT = "raw_v1"
REPLAY_MEMMAP_FORMAT = "memmap_v1"


def _pack_tensor(key: str, tensor: torch.Tensor) -> torch.Tensor:
    target_dtype = COMPACT_STORAGE_DTYPES.get(key)
    if target_dtype is None or tensor.dtype == target_dtype:
        return tensor
    if target_dtype == torch.int16:
        info = torch.iinfo(torch.int16)
        return tensor.clamp(info.min, info.max).to(target_dtype)
    return tensor.to(target_dtype)


def _pack_tensordict(data: TensorDict) -> TensorDict:
    """Shallow-pack selected replay fields into compact storage dtypes without mutating `data`."""
    packed = {key: _pack_tensor(key, value) for key, value in data.items()}
    return TensorDict(packed, batch_size=data.batch_size, device=data.device)


def _unpack_tensordict(data: TensorDict, device: torch.device) -> TensorDict:
    """Restore compact replay fields to float32 on the compute device after sampling."""
    unpacked = {
        key: (value.to(torch.float32) if key in COMPACT_STORAGE_DTYPES and value.dtype != torch.float32 else value)
        for key, value in data.items()
    }
    return TensorDict(unpacked, batch_size=data.batch_size, device=device)


def _dtype_from_name(name: str) -> torch.dtype:
    dtype = getattr(torch, name, None)
    if not isinstance(dtype, torch.dtype):
        raise ValueError(f"Unsupported replay tensor dtype: {name}")
    return dtype


class OnlineQueue:
    """Windows set aside at collection time so training can use them immediately.

    Holds the data itself rather than reading it back from storage, whose layout does not
    keep an env's consecutive steps adjacent.
    """

    def __init__(self, window, max_windows):
        self.window = int(window)
        self._pending = {}
        # Keep at most two training batches; drop the oldest windows if collection
        # outruns training so the queue cannot grow without bound.
        self.queue = deque(maxlen=int(max_windows))

    def push(self, data, coords):
        # env identity is the row position in `data`; coords only says where it landed
        where = {int(env): int(row) for row, env in coords.tolist()}
        for env in range(data.batch_size[0]):
            pending = self._pending.setdefault(env, [])
            pending.append((data[env].clone(), where[env]))
            if len(pending) == self.window:
                steps, rows = zip(*pending)
                self.queue.append((torch.stack(steps), env, torch.tensor(rows)))
                pending.clear()

    def take(self, count):
        """Stacked (data, env, rows) for `count` windows, or None while fewer are ready."""
        if len(self.queue) < count:
            return None
        windows = [self.queue.popleft() for _ in range(count)]
        data, envs, rows = zip(*windows)
        return torch.stack(data), torch.tensor(envs), torch.stack(rows)


class Buffer:
    def __init__(self, config, logdir=None):
        self.device = torch.device(config.device)
        self.batch_size = int(config.batch_size)
        self.batch_length = int(config.batch_length)
        self.num_eps = 0
        max_size = int(config.max_size)

        storage_spec = str(config.storage_device)
        if storage_spec.lower() == "disk":
            # Disk-backed mmap storage keeps large replay buffers on NVMe SSD without eating container RAM.
            self.is_disk_storage = True
            self.storage_device = torch.device("cpu")
            memmap_dir = getattr(config, "memmap_dir", None)
            if memmap_dir is not None:
                self._memmap_dir = Path(memmap_dir).expanduser()
            elif logdir is not None:
                self._memmap_dir = Path(logdir).expanduser() / "replay_memmap"
            else:
                raise ValueError("buffer.storage_device='disk' requires buffer.memmap_dir or logdir")
            self._memmap_dir.mkdir(parents=True, exist_ok=True)
            storage = LazyMemmapStorage(
                max_size=max_size,
                scratch_dir=str(self._memmap_dir),
                device="cpu",
                ndim=2,
                existsok=True,
            )
        else:
            self.is_disk_storage = False
            self._memmap_dir = None
            self.storage_device = torch.device(storage_spec)
            storage = LazyTensorStorage(max_size=max_size, device=self.storage_device, ndim=2)

        self._buffer = ReplayBuffer(
            storage=storage,
            sampler=SliceSampler(
                num_slices=self.batch_size, end_key=None, traj_key="episode", truncated_key=None, strict_length=True
            ),
            prefetch=0,
            batch_size=self.batch_size * (self.batch_length + 1),  # +1 for context
        )
        self._online = OnlineQueue(self.batch_length + 1, 2 * self.batch_size) if config.online else None
        self._update_latents = bool(config.update_latents)

    def _ensure_memmap_subdirs(self, keys):
        """Create parent directories for flat keys containing '/' (e.g., Minecraft's log_inventory/*)."""
        if not self.is_disk_storage or self._buffer.storage.initialized:
            return
        for key in keys:
            if "/" in key:
                (self._memmap_dir / key).parent.mkdir(parents=True, exist_ok=True)

    def add_transition(self, data):
        # Pack before moving/writing to storage so both RAM footprint and PCIe traffic stay minimal.
        packed = _pack_tensordict(data)
        self._ensure_memmap_subdirs(packed.keys())
        # (B, ...) -> (B, 1, ...)
        coords = self._buffer.extend(packed.unsqueeze(1))
        if self._online is not None:
            self._online.push(packed, coords)

    def sample(self, prefer_online=True):
        # Freshly collected windows take precedence for training. Logging can sample
        # regular replay without consuming a window reserved for learning.
        ready = self._online.take(self.batch_size) if prefer_online and self._online is not None else None
        if ready is not None:
            return self._online_batch(ready)
        sample_td, info = self._buffer.sample(return_info=True)
        # The sampler returns a flattened batch of length B*(T+1).
        # (B*(T+1), ...) -> (B, T+1, ...)
        sample_td = sample_td.view(-1, self.batch_length + 1)
        sample_td = _unpack_tensordict(self._to_device(sample_td), self.device)
        # The initial ones are used only to extract the latent vector
        initial = (sample_td["stoch"][:, 0], sample_td["deter"][:, 0])
        data = sample_td[:, 1:]
        data.set_("action", sample_td["action"][:, :-1].clone())  # action is 1 step back
        index = [ind.view(-1, self.batch_length + 1)[:, 1:] for ind in info["index"]]
        return data, index, initial

    def _to_device(self, sample_td):
        # A stacked TensorDict reports device None, so read it off an entry: the configured
        # storage device is not necessarily where the data actually sits.
        src_dev = sample_td.device or next(iter(sample_td.values())).device
        if src_dev == self.device:
            return sample_td
        if src_dev.type == "cpu" and self.device.type == "cuda":
            return sample_td.pin_memory().to(self.device, non_blocking=True)
        return sample_td.to(self.device, non_blocking=True)

    def _online_batch(self, ready):
        sample_td, envs, rows = ready
        sample_td = _unpack_tensordict(self._to_device(sample_td), self.device)
        initial = (sample_td["stoch"][:, 0], sample_td["deter"][:, 0])
        data = sample_td[:, 1:]
        data.set_("action", sample_td["action"][:, :-1].clone())
        envs = envs.to(self.device).unsqueeze(-1).expand(-1, self.batch_length)
        return data, [rows[:, 1:].to(self.device), envs], initial

    def update(self, index, stoch, deter):
        # Off means training keeps seeing the latents recorded at collection time.
        if not self._update_latents:
            return
        # Flatten the data
        index = [ind.reshape(-1) for ind in index]
        # (B, T, S, K) -> (B*T, S, K)
        stoch = _pack_tensor("stoch", stoch.reshape(-1, *stoch.shape[2:])).to(self.storage_device)
        # (B, T, D) -> (B*T, D)
        deter = _pack_tensor("deter", deter.reshape(-1, *deter.shape[2:])).to(self.storage_device)
        # In storage, the length is the first dimension, and the batch (number of environments) is the second dimension.
        n = index[0].shape[0]
        self._buffer[index[1], index[0]] = TensorDict(
            {"stoch": stoch, "deter": deter}, batch_size=(n,), device=self.storage_device
        )

    def count(self):
        if self._buffer.storage.shape is None:
            return 0
        return self._buffer.storage.shape.numel()

    def save_to_disk(self, replay_path: Path, chunk_rows: int = 1024):
        """Persist replay metadata for disk-backed memmap storage, or stream RAM/GPU rows directly to disk."""
        storage = self._buffer.storage
        if not len(storage):
            return None
        if self.is_disk_storage:
            # The memmap tensors already live on disk under self._memmap_dir; avoid duplicating them.
            rows, env_num = int(storage.shape[0]), int(storage.shape[1])
            memmap_resolved = self._memmap_dir.resolve()
            ckpt_dir = replay_path.parent.resolve()
            saved_dir = (
                str(memmap_resolved.relative_to(ckpt_dir))
                if memmap_resolved.is_relative_to(ckpt_dir)
                else str(memmap_resolved)
            )
            return {
                "format": REPLAY_MEMMAP_FORMAT,
                "dir": saved_dir,
                "rows": rows,
                "env_num": env_num,
                "len": int(storage._len),
                "writer_cursor": int(self._buffer._writer._cursor),
                "write_count": int(self._buffer.write_count),
            }
        # `storage[:]` is a zero-copy view over only the populated rows (used_rows, env_num, ...).
        data = storage[:]
        rows, env_num = int(data.shape[0]), int(data.shape[1])
        manifest = {
            "format": REPLAY_RAW_FORMAT,
            "file": replay_path.name,
            "rows": rows,
            "env_num": env_num,
            "cursor": int(self._buffer.write_count % rows),
            "tensors": {},
        }
        temporary = replay_path.with_suffix(replay_path.suffix + ".tmp")
        offset = 0
        try:
            with temporary.open("wb") as handle:
                for key, tensor in data.items():
                    nbytes = int(tensor.numel() * tensor.element_size())
                    manifest["tensors"][key] = {
                        "shape": list(tensor.shape),
                        "dtype": str(tensor.dtype).removeprefix("torch."),
                        "offset": offset,
                        "nbytes": nbytes,
                    }
                    for start in range(0, rows, chunk_rows):
                        chunk = tensor[start : start + chunk_rows].detach().to("cpu", non_blocking=False).contiguous()
                        raw = chunk.reshape(-1).view(torch.uint8).numpy()
                        handle.write(memoryview(raw))
                    offset += nbytes
            temporary.replace(replay_path)
        finally:
            temporary.unlink(missing_ok=True)
        return manifest

    def load_from_disk(self, state, checkpoint_dir: Path, env_num: int):
        """Restore replay rows from memmap metadata, streaming raw binary file, or a legacy dict."""
        if state is None:
            return
        if "data" in state:
            self.load_state_dict(state, env_num)
            return

        fmt = state.get("format")
        if fmt == REPLAY_MEMMAP_FORMAT:
            rows = int(state["rows"])
            saved_env_num = int(state["env_num"])
            if saved_env_num != env_num:
                raise ValueError(f"Checkpoint replay has {saved_env_num} environments, expected {env_num}")
            capacity = (int(self._buffer.storage.max_size) + env_num - 1) // env_num
            if rows > capacity:
                raise ValueError("buffer.max_size is too small for the checkpoint replay")

            saved_dir = Path(state["dir"])
            if not saved_dir.is_absolute():
                saved_dir = checkpoint_dir / saved_dir
            loaded = TensorDict.load_memmap(str(saved_dir))
            if self.is_disk_storage and self._memmap_dir.resolve() == saved_dir.resolve():
                if int(loaded.shape[0]) != capacity:
                    raise ValueError(
                        "Cannot reattach memmap in-place with a different buffer.max_size; "
                        "keep max_size unchanged or point buffer.memmap_dir to a new directory."
                    )
                storage = self._buffer.storage
                storage._storage = loaded
                storage.initialized = True
                storage._len = int(state["len"])
                self._buffer._writer._cursor = int(state["writer_cursor"])
                self._buffer._write_count = int(state["write_count"])
                return
            self._reinsert_rows(loaded[:rows], int(state["writer_cursor"]) % rows)
            return

        if fmt != REPLAY_RAW_FORMAT:
            raise ValueError(f"Unsupported replay checkpoint format: {fmt}")

        rows = int(state["rows"])
        saved_env_num = int(state["env_num"])
        if saved_env_num != env_num:
            raise ValueError(f"Checkpoint replay has {saved_env_num} environments, expected {env_num}")
        capacity = (int(self._buffer.storage.max_size) + env_num - 1) // env_num
        if rows > capacity:
            raise ValueError("buffer.max_size is too small for the checkpoint replay")

        replay_path = checkpoint_dir / state["file"]
        with replay_path.open("rb") as handle:
            mm = mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ)
            try:
                tensors = {}
                with warnings.catch_warnings():
                    # We only read slices from the read-only mmap when reinserting into storage.
                    warnings.simplefilter("ignore", UserWarning)
                    for key, meta in state["tensors"].items():
                        dtype = _dtype_from_name(meta["dtype"])
                        raw = torch.frombuffer(
                            mm,
                            dtype=torch.uint8,
                            count=int(meta["nbytes"]),
                            offset=int(meta["offset"]),
                        )
                        tensors[key] = raw.view(dtype).view(*meta["shape"])
                data = TensorDict(tensors, batch_size=(rows, saved_env_num))
                self._reinsert_rows(data, int(state["cursor"]))
            finally:
                mm.close()

    def state_dict(self):
        storage = self._buffer.storage
        if not len(storage):
            return None
        data = storage[:]
        if len(storage) < storage.max_size:
            # Copy just the used rows. Saving a slice would serialize its entire backing allocation.
            data = data.apply(lambda tensor: tensor.to("cpu", copy=True), device="cpu")
        return {
            "data": data.state_dict(keep_vars=True),
            "cursor": self._buffer.write_count % len(data),
        }

    def load_state_dict(self, state, env_num):
        if state is None:
            return
        data = TensorDict().load_state_dict(state["data"], strict=False, assign=True)
        rows, saved_env_num = data.shape
        if saved_env_num != env_num:
            raise ValueError(f"Checkpoint replay has {saved_env_num} environments, expected {env_num}")
        capacity = (int(self._buffer.storage.max_size) + env_num - 1) // env_num
        if rows > capacity:
            raise ValueError("buffer.max_size is too small for the checkpoint replay")
        self._reinsert_rows(data, int(state["cursor"]))

    def _reinsert_rows(self, data: TensorDict, cursor: int):
        # Reinsert the oldest rows first. Online windows start fresh with the reset environments.
        self._ensure_memmap_subdirs(data.keys())
        for part in (data[cursor:], data[:cursor]):
            for start in range(0, len(part), 256):
                batch = _pack_tensordict(part[start : start + 256]).to(self.storage_device)
                self._buffer.extend(batch.transpose(0, 1))
