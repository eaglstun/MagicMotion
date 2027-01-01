"""Per-render status shared by the editor's worker, timer and Cancel button."""

import os
import threading
import time
from contextlib import ExitStack, contextmanager

import torch

# Single stage 2 runs on the 64 GB M4 Max, including loading and export.
BENCHMARK_SECONDS = {"preview": 988, "balanced": 1496, "quality": 7614}


def duration(seconds):
    minutes, seconds = divmod(max(0, round(seconds)), 60)
    if minutes >= 60:
        return f"{minutes // 60} h {minutes % 60:02d} min {seconds:02d} s"
    return f"{minutes} min {seconds:02d} s" if minutes else f"{seconds} s"


def gpu_memory(device):
    try:
        if device.type == "mps":
            return f"MPS driver {torch.mps.driver_allocated_memory() / 1e9:.1f} GB"
        if device.type == "cuda":
            return f"CUDA allocated {torch.cuda.memory_allocated(device) / 1e9:.1f} GB"
    except (AttributeError, RuntimeError):
        # Missing counters on older backends should never abort a render.
        return "GPU memory unavailable"
    return "CPU"


class RenderCancelled(Exception):
    pass


class RenderProgress:
    def __init__(self):
        self.lock = threading.Lock()
        self.cancelled = threading.Event()
        self.started = None
        self.ended = None
        self.stage = "Queued"
        self.step = 0
        self.total = 0
        self.block_index = 0
        self.block_count = 0
        self.denoising_started = None
        self.estimated_end = None
        self.memory = ""
        self.sampled_at = 0

    def start(self, device, preset):
        with self.lock:
            self.device = device
            self.started = time.monotonic()
            if device.type == "mps" and preset in BENCHMARK_SECONDS:
                self.estimated_end = self.started + BENCHMARK_SECONDS[preset]
        self.update("Loading models")

    def cancel(self):
        with self.lock:
            if self.ended is None:
                self.cancelled.set()

    def check(self):
        if self.cancelled.is_set():
            raise RenderCancelled

    @contextmanager
    def watch_blocks(self, pipe):
        # A guided step can take minutes. Check both denoisers even when
        # ControlNet and the transformer run interleaved on MPS.
        blocks = [*pipe.controlnet.transformer_blocks, *pipe.transformer.transformer_blocks]
        self.block_count = len(blocks)
        mps = self.device.type == "mps"
        fence = torch.mps.Event() if mps and hasattr(torch.mps, "Event") else None

        def on_block(module, inputs):
            self.check()
            # MPS can enqueue a whole step in seconds, then hold Python for
            # minutes waiting for the GPU. Bound the backlog in the editor
            # and let the timer and Cancel handlers run while Metal works.
            if mps and self.block_index and self.block_index % 4 == 0:
                if fence is None:
                    torch.mps.synchronize()
                else:
                    fence.record()
                    while not fence.query():
                        if self.cancelled.wait(0.05):
                            raise RenderCancelled
                self.check()
            now = time.monotonic()
            memory = gpu_memory(self.device) if now - self.sampled_at >= 2 else None
            with self.lock:
                self.block_index += 1
                if memory is not None:
                    self.memory = memory
                    self.sampled_at = now

        with ExitStack() as hooks:
            for block in blocks:
                hooks.enter_context(block.register_forward_pre_hook(on_block))
            yield

    def update(self, stage, step=0, total=0):
        """Called at stage boundaries and before each step, including cache hits."""
        self.check()
        now = time.monotonic()
        memory = gpu_memory(self.device)
        with self.lock:
            if step == 1:
                self.denoising_started = now
            elif step > 1:
                average = (now - self.denoising_started) / (step - 1)
                self.estimated_end = now + average * (total - step + 1)
            elif self.step:
                self.estimated_end = None
            self.stage, self.step, self.total = stage, step, total
            self.block_index = 0
            self.memory = memory
            self.sampled_at = now

    def finish(self, stage):
        with self.lock:
            self.stage = stage
            self.ended = time.monotonic()

    def elapsed(self):
        now = self.ended if self.ended is not None else time.monotonic()
        return now - self.started

    def publish(self, source, destination, *, archive=None):
        # Cancel and publication are mutually exclusive. A late click must
        # never replace the last good video and then report cancellation.
        with self.lock:
            self.check()
            if archive:
                os.rename(*archive)
            try:
                os.replace(source, destination)
            except OSError:
                if archive:
                    os.rename(archive[1], archive[0])
                raise
            self.stage = "Complete"
            self.ended = time.monotonic()

    def status(self):
        with self.lock:
            if self.ended is None and self.cancelled.is_set():
                return "Cancelling… Waiting for the current operation to finish."
            if self.started is None:
                return self.stage
            now = self.ended if self.ended is not None else time.monotonic()
            elapsed = now - self.started
            if self.ended is not None:
                return f"{self.stage} · {duration(elapsed)} elapsed"
            label = self.stage
            bar = ""
            if self.step:
                label += f" · Step {self.step} of {self.total}"
                completed = self.step - 1
                if self.block_count:
                    completed += max(0, self.block_index - 1) / self.block_count
                bar = (
                    f'<progress aria-label="Denoising" value="{completed:.3f}" '
                    f'max="{self.total}"></progress>'
                )
            parts = [f"{duration(elapsed)} elapsed"]
            if self.estimated_end is not None:
                remaining = self.estimated_end - now
                target = "denoising left" if self.step > 1 else "left (M4 Max reference)"
                if remaining > 0:
                    parts.append(f"About {duration(remaining)} {target}")
                else:
                    parts.append("Updating estimate…")
            parts.append(self.memory)
            return f"<strong>{label}</strong><br>{bar}" + " · ".join(parts)
