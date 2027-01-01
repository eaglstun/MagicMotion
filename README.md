# MagicMotion on Apple Silicon

**MagicMotion turns a still picture into a short video. You decide what moves and where it goes.** Try it with the [inflatable unicorn](assets/images/condition/floatie.jpg). Click the float in the editor, draw a path across the pool, and type “A unicorn drifts gently to the right.” MagicMotion uses your path to guide the motion as it generates each frame.

**Why this fork?** The [original MagicMotion](https://github.com/quanhaol/MagicMotion) uses NVIDIA’s CUDA. This fork runs the same models locally on an Apple Silicon Mac using PyTorch’s MPS backend. Since the Mac’s CPU and GPU share memory, the editor saves its work and unloads the big models before decoding the video. If the GPU still runs out of room, the CPU can finish the job without starting over.

☞ **[Set up your Mac](#apple-silicon-mps--cpu) and try Preview first.** Run `bash magicmotion/scripts/app/app.sh --preset preview` to check the motion in 10 steps. Switch to Balanced or Quality in the editor when you like the path. (The unicorn still takes six seconds to cross the pool.)

<img src="assets/teaser2.webp" width="100%" alt="Teaser Image">
<br>
<a href="https://arxiv.org/pdf/2503.16421"><img src="https://img.shields.io/static/v1?label=Paper&message=2503.16421&color=red&logo=arxiv" alt="Paper"></a>
<a href="https://quanhaol.github.io/magicmotion-site/"><img src="https://img.shields.io/static/v1?label=Project&message=Page&color=green&logo=github-pages" alt="Project Page"></a>
<a href="https://huggingface.co/quanhaol/MagicMotion"><img src="https://img.shields.io/badge/🤗_HuggingFace-Model-ffbd45.svg" alt="HuggingFace"></a>
<a href="https://huggingface.co/datasets/quanhaol/MagicData"><img src="https://img.shields.io/badge/🤗_HuggingFace-Dataset-ffbd45.svg" alt="HuggingFace"></a>
<a href="https://huggingface.co/datasets/quanhaol/MagicBench"><img src="https://img.shields.io/badge/🤗_HuggingFace-Benchmark-ffbd45.svg" alt="HuggingFace"></a>

> **MagicMotion: Controllable Video Generation with Dense-to-Sparse Trajectory Guidance**
> <br>
> [Quanhao Li\*](https://github.com/quanhaol), [Zhen Xing\*](https://chenhsing.github.io/), [Rui Wang](https://scholar.google.com/citations?user=116smmsAAAAJ&hl=en), [Hui Zhang](https://huizhang0812.github.io/), [Qi Dai](https://daiqi1989.github.io/), and [Zuxuan Wu](https://zxwu.azurewebsites.net/)
> <br> \* equal contribution

## 💡 Abstract

Recent advances in video generation have led to remarkable improvements in visual quality and temporal coherence. Upon this, trajectory-controllable video generation has emerged to enable precise object motion control through explicitly defined spatial paths.
However, existing methods struggle with complex object movements and multi-object motion control, resulting in imprecise trajectory adherence, poor object consistency, and compromised visual quality.
Furthermore, these methods only support trajectory control in a single format, limiting their applicability in diverse scenarios.
Additionally, there is no publicly available dataset or benchmark specifically tailored for trajectory-controllable video generation, hindering robust training and systematic evaluation.
To address these challenges, we introduce **MagicMotion**, a novel image-to-video generation framework that enables trajectory control through three levels of conditions from dense to sparse: masks, bounding boxes, and sparse boxes. Given an input image and trajectories, MagicMotion seamlessly animates objects along defined trajectories while maintaining object consistency and visual quality.
Furthermore, we present **MagicData**, a large-scale trajectory-controlled video dataset, along with an automated pipeline for annotation and filtering.
We also introduce **MagicBench**, a comprehensive benchmark that assesses both video quality and trajectory control accuracy across different numbers of objects.
Extensive experiments demonstrate that MagicMotion outperforms previous methods across various metrics.

<img src="assets/teaser.webp" width="100%" alt="Teaser Image">

## 📣 Updates

- `2026/07/10` 🍎🍎Added **Apple Silicon (MPS)** and CPU inference support — MagicMotion now runs on Mac. See [Apple Silicon (MPS) / CPU](#apple-silicon-mps--cpu).
- `2026/02/11` 🔥🔥MagicBench has been released [`here`](https://huggingface.co/datasets/quanhaol/MagicBench).
- `2025/07/28` 🔥🔥MagicData has been released [`here`](https://huggingface.co/datasets/quanhaol/MagicData). Welcome to use our dataset!
- `2025/06/26` 🔥🔥MagicMotion has been accepted by ICCV2025!🎉🎉🎉
- `2025/03/28` 🔥🔥We released interactive demo with gradio for MagicMotion.
- `2025/03/27` MagicMotion can now perform inference on a single 4090 GPU (with less than 24GB of GPU memory).
- `2025/03/21` 🔥🔥We released MagicMotion, including inference code and model weights.

## 📑 Table of Contents

- [💡 Abstract](#-abstract)
- [📣 Updates](#-updates)
- [📑 Table of Contents](#-table-of-contents)
- [✅ TODO List](#-todo-list)
- [🐍 Installation](#-installation)
- [📦 Model Weights](#-model-weights)
  - [Folder Structure](#folder-structure)
  - [Download Links](#download-links)
- [🔄 Inference](#-inference)
  - [Scripts](#scripts)
  - [Apple Silicon (MPS) / CPU](#apple-silicon-mps--cpu)
- [🖥️ Gradio Demo](#️-gradio-demo)
- [🤝 Acknowledgements](#-acknowledgements)
- [📚 Contact](#-contact)

## ✅ TODO List

- [x] Release our inference code and model weights
- [x] Release gradio demo
- [x] Release MagicData
- [ ] Release MagicBench and evaluation code
- [ ] Release our training code

## 🐍 Installation

```bash
# Clone this repository.
git clone https://github.com/eaglstun/MagicMotion
cd MagicMotion

# Install requirements
conda env create -n magicmotion --file environment.yml
conda activate magicmotion
pip install git+https://github.com/huggingface/diffusers

# Install Grounded_SAM2
cd trajectory_construction/Grounded_SAM2
pip install -e .
pip install --no-build-isolation -e grounding_dino

# Optional: For image editing
pip install git+https://github.com/huggingface/image_gen_aux
```

## 📦 Model Weights

### Folder Structure

```text
MagicMotion
└── ckpts
    ├── stage1
    │   ├── mask.pt
    ├── stage2
    │   └── box.pt
    │   └── box_perception_head.pt
    ├── stage3
    │   └── sparse_box.pt
    │   └── sparse_box_perception_head.pt
```

### Download Links

```bash
pip install "huggingface_hub[hf_transfer]"
HF_HUB_ENABLE_HF_TRANSFER=1 huggingface-cli download quanhaol/MagicMotion --local-dir ckpts
```

## 🔄 Inference

Inference requires **only 23GB of GPU memory** (tested on a single 24GB NVIDIA GeForce RTX 4090 GPU).
If you have sufficient GPU memory, keep everything resident instead of offloading to improve runtime performance:

```bash
# Optimized setting (for GPUs with enough memory): everything resident, no offload
MAGICMOTION_NO_OFFLOAD=1 bash magicmotion/scripts/inference/inference_mask.sh
```

> **Note**: Using the optimized setting can reduce runtime by up to 2x.

### Scripts

```bash
# Demo inference script of each stage (Input Image & Trajectory already provided)
bash magicmotion/scripts/inference/inference_mask.sh
bash magicmotion/scripts/inference/inference_box.sh
bash magicmotion/scripts/inference/inference_sparse_box.sh

# You an also construct trajectory for each stage by yourself -- See MagicMotion/trajectory_construction for more details
python trajectory_construction/plan_mask.py
python trajectory_construction/plan_box.py
python trajectory_construction/plan_sparse_box.py

# Optional: Use FLUX to generate input image by text-to-image generation or image editing -- See MagicMotion/first_frame_generation for more details
python first_frame_generation/t2i_flux.py
python first_frame_generation/edit_image_flux.py
```

### Apple Silicon (MPS) / CPU

On Apple Silicon, run these commands from the repository root. The launchers pick up `.venv` automatically. Download the stage 1 and 2 checkpoints as described above. The Gradio editor also needs SAM 2 for interactive selection.

```bash
uv venv --python 3.10 .venv
uv pip install -r requirements-mac.txt
.venv/bin/huggingface-cli download facebook/sam2-hiera-large sam2_hiera_large.pt --local-dir ckpts/sam2
bash run_mask_mps.sh 2
```

The mask launcher runs the single-row mammoth demo on MPS, releases the models, then decodes in a fresh process on MPS. If the decoder runs out of GPU memory, it retries on CPU. The launcher saves the step count in the filenames under `samples/` and `samples/demo/stage1/`. Use `bash run_mask_mps.sh 50` for the full render. Pass a single-row CSV as a second argument to use another mask trajectory.

For interactive box control, run `bash magicmotion/scripts/app/app.sh` and open [the local editor](http://127.0.0.1:7860). SAM loads on the first selection and CogVideoX loads when you click Generate. On MPS, the app saves the latents in `samples/app/`, releases the denoising models and tries a VAE-only decode, with CPU recovery if GPU memory runs out. Use one editor session at a time because the app shares its input and output files.

#### Render presets

Choose **Render preset** in step 3 of the editor. All three modes generate 49 frames at 720 × 480. They leave your image, path, prompt and seed alone.

| Preset | Steps | Attention | Denoising cache | Guidance cutoff | When to use it |
| --- | ---: | --- | --- | --- | --- |
| Preview | 10 | Windowed on supported Macs | Adaptive | On | Check the direction and timing of the motion. |
| Balanced | 20 | Full | Adaptive | On | Refine a shot while keeping the whole clip in view. |
| Quality | 50 | Full | Off | Off | Render the final clip with fresh predictions throughout. |

Preview falls back to full attention when windowed attention is unavailable. Preview and Balanced can change motion or detail. Dynamic guidance disables caching and cutoff, and guidance scales of 1 or less disable cutoff. The presets keep the original weights. To save memory, select a preset and turn on **Use 8-bit weights** under **Render settings** on a Mac.

Change any setting or move the step slider to customize a preset. The selector shows **Custom** when the settings no longer match a preset. Select a named preset again to restore all its settings.

```bash
bash magicmotion/scripts/app/app.sh --preset preview
bash run_mask_mps.sh balanced
bash magicmotion/scripts/inference/inference_box.sh --preset quality
```

The editor and CSV scripts also accept `MAGICMOTION_PRESET=balanced`. A command-line preset takes priority over that variable. Named presets replace the individual step, cache, cutoff, windowed attention and INT8 settings. The Metal opt-out `MAGICMOTION_MPS_ATTENTION=0` still applies. With no preset, the existing environment controls work as before. A numeric first argument to the Mac mask launcher selects manual steps even if a preset is set in the environment.

Preset outputs use `_preview`, `_balanced` or `_quality` so trying another preset keeps the previous clip. Explicit latent paths stay unchanged. For a quick two-step check, try `bash run_mask_mps.sh 2`.

#### Monitor or cancel a render

Selecting a preset in the editor shows its measured time on a 64 GB M4 Max. Click **Generate** to follow the current stage, denoising step and elapsed time. After the first step, the editor estimates the remaining denoising time from the average step duration. The estimate can change as the cache skips work or guidance ends. Decoding and MP4 export follow denoising.

The panel shows sampled MPS driver allocation on Mac or PyTorch tensor allocation on CUDA. Click **Cancel** to stop at the next model block or stage boundary. Loading and decoding may need to finish their current operation first. The editor keeps the last completed MP4 and enables **Generate** again after cleanup.

On MPS the editor waits for Metal every four denoising blocks to keep **Cancel** responsive. This can add time to a render. The command-line benchmarks below run without those waits.

#### Render history

The local editor saves each new completed render under `samples/app/history/`. Each folder holds the MP4, starting image, trajectory video and a `render.json` file with the prompt, seed, preset, individual settings, model references and elapsed time. Your usual latest-output filenames still work. Cancelled and failed runs stay out of history.

In **Render history**, choose a **Saved render** and a second clip under **Compare with**. Use **Play both from start** and **Pause both** to compare their motion.

- **Load into editor** restores the saved image, trajectory, prompt, seed and render controls for editing. The trajectory is a finished video. To draw a different path, select the object again in step 1.
- **Regenerate** loads the saved render and starts a new run in one click. The original stays in history. Use the same model files and guidance settings. Results can vary across hardware and software versions.

History survives restarts and has no automatic expiry. To reclaim space, remove individual render folders and click **Refresh history**. The editor disables history on shared links and non-loopback servers. CLI renders and older clips without saved settings do not appear here.

#### Render timings

**Preset benchmarks.** We ran each preset once on a 64 GB M4 Max using the same stage 2 unicorn image, rightward trajectory, prompt and seed (18). All three used BF16 weights and streaming. Times include model loading, denoising, a separate VAE decode and MP4 export. Memory is the highest sampled MPS driver allocation.

| Preset | Wall time | MPS memory | Predictions reused | Guidance ended after | Mean horizontal error |
| --- | ---: | ---: | ---: | ---: | ---: |
| Preview | 16 min 28 s | 30.0 GB | 2 of 10 | Step 9 | 3.7 px |
| Balanced | 24 min 56 s | 30.0 GB | 6 of 20 | Step 8 | 1.6 px |
| Quality | 2 h 06 min 54 s | 30.0 GB | 0 of 50 | Step 50 | 2.7 px |

On this clip, **Balanced took 80% less time than Quality** and followed the path most closely. Preview saved another 8 min 28 s, with less detail in the pool reflections. Quality matched the original 50-step render pixel for pixel across all 49 decoded frames. Its timing includes two steps that each took over four minutes.

We tracked the unicorn’s eye by template matching and compared its horizontal displacement from frame one with the trajectory box’s displacement. The table shows the mean absolute difference across all 49 frames. The eye is a proxy for the float’s motion and can shift as the head turns.

**Earlier runs.** These stage 2 timings for the same unicorn include decoding and predate the presets. The 2- and 50-step clips used the original offload settings. The 10- and 20-step clips used streaming.

| Steps | Wall time | What to look for |
| ----: | --------: | ---------------- |
| 2 | ~7 min | Direction of travel, with soft detail |
| 10 | 23 min 54 s | A sharper float and background |
| 20 | 45 min 55 s | More detail in the leaves and reflections |
| 50 | 2 h 24 min 03 s | Full run at the default step count |

**How much time did we save?** A second 50-step run took **1 h 04 min 42 s** from model loading through MP4 export, a 55% reduction for this clip. Both runs used the same image, trajectory, prompt and seed. The float followed a similar path, with visible changes in the reflections and foliage.

The faster run used streaming, full Metal attention, Metal feed-forward layers, INT8 weights and Metal VAE decoding. The denoising cache reused predictions on 15 steps and classifier-free guidance ended after step 16. This measurement predates Metal feed-forward support for the single prompt that remains after guidance ends.

**Denoising cache for previews.** With at least 8 steps, the scheduler can sometimes reuse its estimate of the clean video and skip both neural networks. Choose a mode under **Denoising cache** in the editor or set `MAGICMOTION_DENOISING_CACHE` before launching. Leave it off for final renders because reuse can change motion and detail.

| Mode | Environment value | What happens | Filename suffix |
| --- | --- | --- | --- |
| Off (default) | `0` | Run both networks at every step. | None |
| Standard | `1` | Reuse a stable prediction once. | `_cached` |
| Adaptive | `adaptive` | Reuse a stable prediction for one or two steps, then run both networks again. | `_adaptive` |

Try `MAGICMOTION_DENOISING_CACHE=adaptive bash run_mask_mps.sh 20`. The editor, mask launcher and CSV runner use separate filenames for each mode. Paths you set explicitly for saved latents stay unchanged.

In one ten-step stage 2 test on a 64 GB M4 Max, caching skipped both networks on steps 6 and 8. Time from model loading through latent export fell from 22 min 50 s to 17 min 54 s, excluding video decoding. Both clips used the same unicorn image, path, prompt and seed. The float moved to the right in both clips, with visible differences in the water reflections.

Both modes require a relative L2 change below 20% for every video in the batch. Adaptive divides the change between two fresh predictions by the number of steps between them. If that estimate is below 10% per step for every video, it can reuse the latest prediction twice. While the guidance cutoff option is still checking whether to stop guidance, Adaptive follows the Standard schedule.

On the same 50-step unicorn clip, Adaptive finished in **51 min 46 s** including MP4 export. It reused 19 predictions, so each network ran 31 times. Standard reused 15 and ran each network 35 times. Both runs ended guidance after step 16. The float followed a similar path, with small differences in the water. The Adaptive run also used the newer single-prompt Metal feed-forward path, so the 12 min 56 s difference includes other performance changes.

The cache lasts for one render. Both networks always run on the first three steps and the first and last fifth of the run. Every scheduler update still runs. Caching requires CogVideoX DPM with velocity prediction, fixed guidance and no step callbacks.

**Reduce guidance for faster previews.** Try 20 steps and tick **Reduce guidance for faster previews** in the editor. This works with any cache mode. To try it with the Standard cache and the mask launcher, run

```bash
MAGICMOTION_CFG_CUTOFF=1 MAGICMOTION_DENOISING_CACHE=1 bash run_mask_mps.sh 20
```

Classifier-free guidance (CFG) normally processes two versions of each video together. Starting at step 8, MagicMotion checks how much the extra prediction changes the estimated clean video. If the relative L2 difference falls below 12% for every video in the batch, later evaluations use only the positive prompt. The cutoff requires at least 9 steps, fixed guidance above 1, CogVideoX DPM velocity prediction and no step callbacks. The editor and launchers add `_cfg_cutoff` to preview filenames. Leave it off for final renders if prompt details matter, especially when using a negative prompt, which stops applying after the switch.

In a pair of 20-step stage 2 renders on a 64 GB M4 Max, the unicorn clip took 38 min 12 s with caching alone and 29 min 11 s with both options, including decoding. Both runs reused five predictions. Guidance ended after step 8 in the second run. The float followed a similar path, with small differences in the reflections. The speedup depends on when the cutoff triggers.

**How the Mac saves memory.** On Macs where MPS recommends a working set of at least 48 GiB, both denoising models stay on the GPU during the loop. ControlNet passes each layer’s output directly to the matching transformer layer. This frees each output as soon as the transformer has used it. Smaller Macs and PyTorch builds without a working-set estimate keep the original offload order.

In a paired 10-step stage 2 test on a 64 GB M4 Max, the highest sampled MPS driver allocation fell from 44.5 GB to 32.5 GB. Loading the models, generating the clip and saving the latents took 23 min 56 s with the original settings and 23 min 6 s with streaming. The saved tensors matched exactly. These times exclude video decoding and cover one run per setting with the same input, path, prompt and seed.

**8-bit weights for lower memory use.** On Apple Silicon, tick **Use 8-bit weights to save memory** in the editor or run `MAGICMOTION_MPS_INT8=1 bash run_mask_mps.sh 10`. This experimental option adds `_int8` to generated filenames. It can change the result and adds work during loading. Keep the default BF16 weights when you have enough memory.

MagicMotion packs the attention and feed-forward weights in both denoisers in memory, using one scale per 64 weights. Each projection unpacks its own weights for BF16 computation. The checkpoints on disk, text encoder, VAE and the existing offload settings stay unchanged.

In a 20-step stage 2 comparison on a 64 GB M4 Max, the highest sampled MPS driver allocation through latent export fell from 30.5 GB to 20.9 GB. Both runs used the same unicorn clip, seed, denoising cache and guidance cutoff. This measurement excludes the separate VAE decode and does not represent total system memory.

Including decoding, the first INT8 render took 37 min 7 s and the editor repeat took 25 min 33 s. The two INT8 videos matched byte for byte. Both BF16 runs took about 29 minutes. The timings varied too much to claim a speedup. The float followed a similar path in both formats, with small changes in the water.

Run `.venv/bin/python tests/benchmark_mps_int8.py` with the stage 2 checkpoint installed to compare storage, output error and speed on a full-size ControlNet block. With synthetic inputs, block storage fell from 264.4 MB to 158.2 MB. Median time across eight alternating calls per format was 1,458 ms for BF16 and 1,470 ms for INT8 on the M4 Max.

**Full attention is the default.** On Apple Silicon, a Metal kernel applies rotary position embeddings to queries and keys in one pass. On the M4 Max, a second kernel packs keys and values for the GPU and computes full attention over all 17,776 tokens in small tiles. The first time it runs, it checks its output against PyTorch. Other GPUs, unsupported shapes and failed checks use PyTorch’s attention calculation. If the rotary kernel is unavailable, the editor and CLI keep the standard Diffusers processor.

On the M4 Max, 16 attention heads at a time share a pair of reusable buffers. Every head still sees the whole clip. With guidance, the packed keys and values take **72.8 MB** instead of 436.9 MB. After guidance ends, they take **72.8 MB** instead of 218.4 MB. These sizes cover just the two temporary buffers. If the buffer reuse check fails, Metal processes all heads together as before.

**For a faster motion check**, tick **Faster preview with windowed attention** in the Mac editor or run `MAGICMOTION_MPS_ATTENTION=windowed bash run_mask_mps.sh 2`. This lets selected middle layers focus on nearby frames. Text and the first frame still see the whole clip. The editor and mask launcher save these previews separately with `_windowed` in the filenames. Motion and detail can change, so turn it off for final renders.

On a 64 GB M4 Max, the median time for one full-size attention layer was 1,230 ms with Diffusers, 1,143 ms with the rotary optimization alone and 1,043 ms with both kernels. A windowed layer took 659 ms. The preview uses a mix of full and windowed layers.

In a two-step stage 2 render with streaming enabled, full attention took 330 seconds with both kernels and 344 seconds with the rotary optimization alone. The saved tensors matched byte for byte. The windowed preview took 282 seconds. It followed the same direction of motion but changed the reflections and background. These times cover one run per setting, from model loading through latent export, excluding video decoding.

Run `.venv/bin/python tests/benchmark_mps_attention.py` with the stage 2 checkpoint installed to repeat the benchmark. It uses synthetic inputs, checks that full attention matches Diffusers exactly and times eight calls per setting.

Add `--dense` to compare processing all heads together with reusing the buffers. In two runs on the M4 Max, median times for packing and dense attention stayed within 1.4% of each other for both batch sizes. The memory savings were consistent. Both runs matched PyTorch exactly for dense attention and Diffusers for the layer’s video and text outputs.

**Feed-forward layers on the M4 Max.** The editor and CLI use Metal for both feed-forward projections in ControlNet and the transformer. The first projection applies the GELU activation before writing its output, saving a large intermediate tensor. At startup, both projections must match PyTorch exactly on a test input. Other GPUs, unsupported shapes and failed checks keep the standard Diffusers layers.

When guidance ends, the feed-forward layer goes from two prompts to one. Metal now handles the last 16 rows of the single prompt’s 17,776 tokens without padding the input. Here are median times for one stage 2 feed-forward layer on a 64 GB M4 Max, with eight calls per setting.

| Prompts | Weight storage | Diffusers | Metal |
| --- | --- | ---: | ---: |
| One, after guidance ends | BF16 | 206.7 ms | 195.8 ms |
| One, after guidance ends | INT8 | 216.5 ms | 200.9 ms |
| Two, with guidance | BF16 | 415.1 ms | 378.4 ms |
| Two, with guidance | INT8 | 435.5 ms | 395.9 ms |

Run `.venv/bin/python tests/benchmark_mps_feed_forward.py` with the stage 2 checkpoint installed to repeat the test. It uses synthetic inputs, checks that both Metal projections ran and requires an exact match with Diffusers using the same weights. Each INT8 timing includes unpacking the weights.

In two pairs of two-step stage 2 renders, the highest sampled MPS driver allocation fell from 31.4 GB to 30.0 GB both times. All four latent tensors matched byte for byte. Time savings varied with run order. Metal saved 42 seconds in the first pair and less than a second when we reversed the order. These timings include model loading through latent export and exclude video decoding.

**Decoding on the M4 Max.** The editor, CLI and saved-latent decoder automatically use Metal after a startup check against PyTorch. The decoder computes normalization scales and biases on the smaller latent grid, then applies them as it enlarges the frames. It releases unused GPU buffers between spatial tiles. Other GPUs and failed checks keep the standard Diffusers path.

On a 64 GB M4 Max, two pairs of decodes of the same 20-step unicorn latents produced byte-identical raw frames. Median decode time fell from 47.4 s to 40.2 s, with individual runs ranging from 40.9 to 53.9 s for Diffusers and 38.9 to 41.5 s for Metal. A third pair using latents from the INT8 render took 44.2 s and 43.2 s respectively, again with identical frames. These timings exclude denoising, model loading and MP4 export. In all three pairs, the highest sampled MPS driver allocation fell from 18.6 GB to 11.0 GB.

To compare both paths on an existing clip, run `.venv/bin/python tests/benchmark_mps_vae.py <latents.pt>`. It reverses the order for the second pair and checks every frame before compression.

| Variable                          | Effect                                                            |
| --------------------------------- | ----------------------------------------------------------------- |
| `MAGICMOTION_DEVICE`              | Force a device (`cuda` / `mps` / `cpu`).                          |
| `MAGICMOTION_PRESET`              | Select `preview`, `balanced` or `quality`. Leave unset for manual settings. |
| `MAGICMOTION_STEPS`               | CLI step count and editor slider default (normally `50`).          |
| `MAGICMOTION_DENOISING_CACHE`     | Set to `1` for Standard or `adaptive` for up to two consecutive reuses. Requires 8 or more steps. Off by default. |
| `MAGICMOTION_CFG_CUTOFF`          | Set to `1` to allow early guidance cutoff for previews with 9 or more steps. Off by default. |
| `MAGICMOTION_STREAM_CONTROL`      | Use `1` to force MPS streaming or `0` for the original offload order. Explicit offload flags take priority. |
| `MAGICMOTION_MPS_ATTENTION`       | Use `1` for full attention (default), `windowed` for an approximate preview or `0` for standard Diffusers attention. |
| `MAGICMOTION_MPS_FF`              | Set to `0` to disable Metal feed-forward acceleration independently of attention. |
| `MAGICMOTION_MPS_INT8`            | Set to `1` for lower-memory 8-bit weights on MPS. Off by default. |
| `MAGICMOTION_MPS_VAE`             | Set to `0` to disable the M4 Max decoder optimization. |
| `MAGICMOTION_NO_OFFLOAD=1`        | Keep everything resident — fastest, needs enough memory.          |
| `MAGICMOTION_CPU_OFFLOAD=1`       | Force sequential CPU offload — tightest memory (thrashes on MPS). |
| `MAGICMOTION_SAVE_LATENTS=<path>` | Persist latents just before the final VAE decode.                 |
| `MAGICMOTION_LATENTS_ONLY=<path>` | Save one CLI render's latents and skip the VAE decode.           |

If the final decode fails, reuse the saved latents in a VAE-only process. For example, to recover the two-step mammoth demo, run

```bash
MAGICMOTION_DEVICE=cpu .venv/bin/python magicmotion/decode_saved_latents.py \
  samples/latents_mask_demo_mask_mammoth_2steps.pt samples/out.mp4 8
```

> **Note**: A full 50-step render is slow on Mac (hours on 64GB; much faster with other apps closed, or on 128GB where `MAGICMOTION_NO_OFFLOAD=1` fits and runs resident). Lower `MAGICMOTION_STEPS` for quick previews.

## 🖥️ Gradio Demo

Usage:

```bash
bash magicmotion/scripts/app/app.sh
```

<img src="assets/images/gradio/1.png" alt="Gradio Demo 1" style="width: 60%; border: 1px solid #ddd; border-radius: 4px; padding: 5px;"> <img src="assets/images/gradio/2.png" alt="Gradio Demo 2" style="width: 60%; border: 1px solid #ddd; border-radius: 4px; padding: 5px;">

## 🤝 Acknowledgements

We would like to express our gratitude to the following open-source projects that have been instrumental in the development of our project:

- [CogVideo](https://github.com/THUDM/CogVideo): An open source video generation framework by THUKEG.
- [Open-Sora](https://github.com/hpcaitech/Open-Sora): An open source video generation framework by HPC-AI Tech.
- [finetrainers](https://github.com/a-r-r-o-w/finetrainers): A Memory-optimized training library for diffusion models.

Special thanks to the contributors of these libraries for their hard work and dedication!

## 📚 Contact

If you have any suggestions or find our work helpful, feel free to contact us

Email: <liqh24@m.fudan.edu.cn> or <zhenxingfd@gmail.com>

If you find our work useful, <b>please consider giving a star to this github repository and citing it</b>:

```bibtex
@InProceedings{Li_2025_ICCV,
    author    = {Li, Quanhao and Xing, Zhen and Wang, Rui and Zhang, Hui and Dai, Qi and Wu, Zuxuan},
    title     = {MagicMotion: Controllable Video Generation with Dense-to-Sparse Trajectory Guidance},
    booktitle = {Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)},
    month     = {October},
    year      = {2025},
    pages     = {12112-12123}
}
```
