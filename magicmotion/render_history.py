"""Local editor history. Only finished render directories are visible to readers."""

import re
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal
from uuid import uuid4

from pydantic import AwareDatetime, BaseModel, ConfigDict, NonNegativeFloat
from render_presets import RenderSettings


class RenderRecord(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)

    version: Literal[1] = 1
    completed_at: AwareDatetime
    elapsed_seconds: NonNegativeFloat
    prompt: str
    seed: int
    preset: Literal["preview", "balanced", "quality", "custom"]
    settings: RenderSettings
    device: str
    fps: int
    num_frames: int
    weight: float
    guidance_scale: float
    use_dynamic_cfg: bool
    model: str
    controlnet: str
    perception_head: str | None

    @property
    def step_label(self):
        return "1 step" if self.settings.steps == 1 else f"{self.settings.steps} steps"


class RenderHistory:
    def __init__(self, output_path):
        self.root = Path(output_path).parent / "history"

    def publish(self, job, bundle, latest, **metadata):
        """Prepare both outputs before the final cancellation check and renames."""
        now = datetime.now(timezone.utc)  # noqa: UP017 - Python 3.10
        key = f"{now:%Y%m%dT%H%M%S%fZ}-{uuid4().hex[:12]}"
        record = RenderRecord(completed_at=now, elapsed_seconds=job.elapsed(), **metadata)
        (bundle / "render.json").write_text(record.model_dump_json(indent=2), encoding="utf8")
        # The conventional latest filename remains independently writable.
        pending = bundle.parent / "latest.mp4"
        shutil.copyfile(bundle / "output.mp4", pending)
        self.root.mkdir(exist_ok=True)
        job.publish(pending, latest, archive=(bundle, self.root / key))

    def read(self, key):
        # A selection is an opaque ID, never a browser-supplied path.
        if not isinstance(key, str) or not re.fullmatch(r"[0-9]{8}T[0-9]{12}Z-[a-f0-9]{12}", key):
            raise ValueError("Invalid render ID")
        folder = self.root / key
        if self.root.is_symlink() or folder.is_symlink():
            raise ValueError("Invalid render folder")
        for name in ("render.json", "first_frame.png", "trajectory.mp4", "output.mp4"):
            path = folder / name
            if path.is_symlink() or not path.is_file() or not path.stat().st_size:
                raise ValueError("Incomplete render")
        record = RenderRecord.model_validate_json((folder / "render.json").read_bytes())
        if record.settings.steps < 1:
            raise ValueError("Invalid step count")
        return folder, record

    def choices(self):
        choices = []
        if not self.root.is_dir() or self.root.is_symlink():
            return choices
        for folder in sorted(self.root.iterdir(), reverse=True):
            try:
                _, record = self.read(folder.name)
            except (ValueError, OSError):
                # A removed clip or damaged manifest must not hide other renders.
                continue
            stamp = record.completed_at.astimezone().strftime("%b %d, %Y · %H:%M:%S")
            prompt = " ".join(record.prompt.split())
            if len(prompt) > 45:
                prompt = prompt[:44] + "…"
            label = f"{stamp} · {record.preset.title()} · {record.step_label}"
            choices.append((f"{label} · {prompt}" if prompt else label, folder.name))
        return choices
