# Copyright 2024 The HuggingFace Team.
# All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os

import pandas as pd
import torch
from accelerate import init_empty_weights
from args import get_args
from device_utils import get_device, pick_dtype, place_pipeline
from diffusers.models import AutoencoderKLCogVideoX
from diffusers.schedulers import CogVideoXDPMScheduler
from diffusers.utils import export_to_video, load_image, load_video
from models.magicmotion_transformer_3d import MagicMotionTransformer3DModel
from models.trajectory_controlnet import TrajectoryControlnet
from pipelines.denoising_cache import cache_from_env, cache_suffix
from pipelines.pipeline_magicmotion import MagicMotionPipeline
from transformers import T5EncoderModel, T5Tokenizer


def load_pipeline(args, *, windowed_attention=None, int8_weights=None):
    """Build the inference pipeline shared by the command line and Gradio."""
    device = get_device()
    print(f"[ MagicMotion ] Using device: {device}")

    # Load weights directly in the target dtype (see device_utils.pick_dtype:
    # fp32-then-cast strands ghost fp32 copies in the MPS allocator and OOMs the encode).
    dtype = pick_dtype(args.pretrained_model_name_or_path)

    tokenizer = T5Tokenizer.from_pretrained(
        "THUDM/CogVideoX-5b-I2V", subfolder="tokenizer"
    )
    # Kept on CPU here; the offload strategy below places each model on the device.
    text_encoder = T5EncoderModel.from_pretrained(
        "THUDM/CogVideoX-5b-I2V", subfolder="text_encoder", torch_dtype=dtype
    )
    vae = AutoencoderKLCogVideoX.from_pretrained(
        "THUDM/CogVideoX-5b-I2V", subfolder="vae", torch_dtype=dtype
    )
    transformer = MagicMotionTransformer3DModel.from_pretrained(
        args.pretrained_model_name_or_path,
        subfolder="transformer",
        torch_dtype=dtype,
        revision=args.revision,
        variant=args.variant,
        use_perception_head=args.use_perception_head,
    )
    if args.use_perception_head:
        head = torch.load(
            args.pretrained_perception_head_path,
            map_location="cpu",
            weights_only=True,
            mmap=True,
        )
        transformer.perception_head.load_state_dict(head["state_dict"], assign=True)

    # The released checkpoints already contain bf16 tensors. Avoid allocating
    # a full fp32 ControlNet and copying 12 GB of weights into it on startup.
    controlnet_config = {
        k: v for k, v in transformer.config.items() if k != "use_perception_head"
    }
    with init_empty_weights():
        controlnet = TrajectoryControlnet(**controlnet_config)
    ckpt = torch.load(
        args.pretrained_controlnet_path,
        map_location="cpu",
        weights_only=True,
        mmap=True,
    )
    controlnet.load_state_dict(ckpt["state_dict"], assign=True)
    del ckpt
    print(f"[ MagicMotion ] Loaded {args.pretrained_controlnet_path}")

    scheduler = CogVideoXDPMScheduler.from_pretrained(
        "THUDM/CogVideoX-5b-I2V", subfolder="scheduler"
    )
    pipe = MagicMotionPipeline(
        vae=vae,
        text_encoder=text_encoder,
        tokenizer=tokenizer,
        transformer=transformer,
        controlnet=controlnet,
        scheduler=scheduler,
    ).to(torch.bfloat16)

    if device.type == "mps":
        from models.mps_attention import enable_mps_attention
        from models.mps_feed_forward import enable_mps_feed_forward
        from models.mps_vae import enable_mps_vae

        enable_mps_vae(pipe.vae)
        enable_mps_attention(pipe, windowed=windowed_attention)
        enable_mps_feed_forward(pipe)
        if int8_weights is None:
            int8_weights = os.environ.get("MAGICMOTION_MPS_INT8") == "1"
        if int8_weights:
            from models.mps_int8 import quantize_denoisers

            count = quantize_denoisers(pipe)
            if not count:
                raise ValueError("No compatible BF16 projections for MPS INT8")
            print(f"[ MagicMotion ] Packed {count} projections with INT8 weights")
    place_pipeline(pipe, device)
    return pipe


def main(args):
    latents_only = os.environ.get("MAGICMOTION_LATENTS_ONLY")
    if not args.validation_args_csv or args.num_validation_videos < 1:
        if latents_only:
            raise ValueError(
                "Latent export requires a validation CSV and an enabled render."
            )
        return
    validation_args = pd.read_csv(args.validation_args_csv)
    if latents_only and len(validation_args) != 1:
        raise ValueError("MAGICMOTION_LATENTS_ONLY requires exactly one CSV row.")

    pipe = load_pipeline(args)
    model_config = pipe.transformer.config
    num_frames = 49
    fps = 8

    num_inference_steps = int(os.environ.get("MAGICMOTION_STEPS", "50"))
    denoising_cache = cache_from_env()
    cfg_cutoff = os.environ.get("MAGICMOTION_CFG_CUTOFF") == "1"
    suffix = cache_suffix(denoising_cache) + ("_cfg_cutoff" if cfg_cutoff else "")
    if os.environ.get("MAGICMOTION_MPS_INT8") == "1" and get_device().type == "mps":
        suffix += "_int8"
    for row in validation_args.itertuples(index=False):
        output_path = row.output_path
        if not latents_only:
            if suffix:
                stem, extension = os.path.splitext(output_path)
                output_path = f"{stem}{suffix}{extension}"
            if os.path.exists(output_path):
                print(f"Output path {output_path} already exists. Skipping.")
                continue
            os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        print("Generating:", row.validation_prompt)
        result = pipe(
            image=load_image(row.validation_images),
            prompt=row.validation_prompt,
            guidance_scale=args.guidance_scale,
            use_dynamic_cfg=args.use_dynamic_cfg,
            height=args.height,
            width=args.width,
            max_sequence_length=model_config.max_text_seq_length,
            trajectory_maps=load_video(row.validation_trajectory_maps),
            controlnet_weights=float(row.controlnet_weights),
            num_frames=num_frames,
            num_inference_steps=num_inference_steps,
            denoising_cache=denoising_cache,
            cfg_cutoff=cfg_cutoff,
            generator=torch.Generator().manual_seed(int(row.seed)),
            output_type="latent" if latents_only else "np",
            offload_after_inference=not (latents_only and pipe.stream_controlnet),
        )
        if latents_only:
            os.makedirs(os.path.dirname(latents_only) or ".", exist_ok=True)
            torch.save(result.frames.cpu(), latents_only)
        else:
            export_to_video(result.frames[0], output_path, fps=fps)


if __name__ == "__main__":
    args = get_args()
    main(args)
