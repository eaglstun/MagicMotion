import json
import os
import shutil
import sys
import tempfile
from html import escape
from pathlib import Path

import cv2
import gradio as gr
import imageio
import numpy as np
import pandas as pd
import torch
from PIL import Image

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, ".."))
# SAM's Hydra config and internal imports use top-level sam2 and sam2_configs.
sys.path.insert(0, os.path.join(project_root, "trajectory_construction", "Grounded_SAM2"))
from args import get_args
from device_utils import get_device, reclaim_memory
from diffusers.utils import export_to_video, load_image, load_video
from inference import load_pipeline
from render_history import RenderHistory
from render_presets import (
    PRESETS,
    RenderSettings,
    preset_name,
    render_settings,
    supports_windows,
)
from render_progress import BENCHMARK_SECONDS, RenderCancelled, RenderProgress, duration
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor

PROVIDED_EXAMPLES = {
    "cartoon_wizard": [
        "assets/box_trajectory/cartoon_wizard.mp4",
        "assets/images/condition/cartoon_wizard.jpg",
        "Two cartoon wizards walking towards each other",
        42,
    ],
    "floatie": [
        "assets/box_trajectory/floatie.mp4",
        "assets/images/condition/floatie.jpg",
        "A unicorn floatie floating in a pool",
        18,
    ],
    "child_horse": [
        "assets/box_trajectory/child_horse.mp4",
        "assets/images/condition/child_horse.jpg",
        "horse moving in the sky with a child on its back",
        8,
    ],
    "priestess": [
        "assets/box_trajectory/priestess.mp4",
        "assets/images/condition/priestess.jpg",
        "A priestess lifting a ball to her head",
        42,
    ],
}
article = r"""
---

📝 **Citation**
<br>
```bibtex
@misc{li2025magicmotioncontrollablevideogeneration,
      title={MagicMotion: Controllable Video Generation with Dense-to-Sparse Trajectory Guidance},
      author={Quanhao Li and Zhen Xing and Rui Wang and Hui Zhang and Qi Dai and Zuxuan Wu},
      year={2025},
      eprint={2503.16421},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2503.16421},
}
```
"""
# Load on first use so the editor and bundled examples can start independently.
pipe = None
predictor = None


def get_predictor():
    global predictor
    if predictor is None:
        checkpoint = "ckpts/sam2/sam2_hiera_large.pt"
        if not os.path.isfile(checkpoint):
            checkpoint = "trajectory_construction/Grounded_SAM2/checkpoints/sam2_hiera_large.pt"
        model = build_sam2("sam2_hiera_l.yaml", checkpoint, device=get_device())
        predictor = SAM2ImagePredictor(model)
    return predictor


SAM_labels = []
color_list = []
masks_selected = []
masks_selected_tmp = None
first_frame_path = "samples/app/first_frame.png"
mask_image_path = "samples/app/mask_image.png"
traj_video_path = "samples/app/traj_video.mp4"
output_path = "samples/app/output.mp4"
for i in range(20):
    color = np.concatenate([np.random.random(4) * 255], axis=0).astype(int)
    if color[-1] < 150:
        color[-1] = 150
    color_list.append(color)
mask_colors = []


def preprocess_first_frame(image, width=720, height=480):
    if not os.path.exists(first_frame_path):
        os.makedirs(os.path.dirname(first_frame_path), exist_ok=True)
    image_pil = Image.open(image).convert("RGB")
    image_pil = image_pil.resize((width, height), Image.BILINEAR)
    image_pil.save(first_frame_path)
    print(f"Saved first frame to {first_frame_path}")
    clear_selection()
    return first_frame_path, []


def clear_selection():
    """A restored trajectory is a finished map, with no live SAM selection."""
    global masks_selected_tmp
    SAM_labels.clear()
    mask_colors.clear()
    masks_selected.clear()
    masks_selected_tmp = None


def image_click(click_points, segment_flag, foreground_flag, evt: gr.SelectData):
    if not click_points:
        raise gr.Error("Select an area with SAM first.")
    click_points[-1].append(evt.index)
    # Segment Main Objects
    if segment_flag == 1:
        print("Segment Main Objects...")
        transparent_background = Image.open(first_frame_path).convert("RGBA")
        w, h = transparent_background.size
        image = cv2.imread(first_frame_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        predictor = get_predictor()
        predictor.set_image(image)

        input_point = []
        for point in click_points[-1]:
            input_point.append([point[0], point[1]])
        input_point = np.array(input_point)
        print(input_point)

        global SAM_labels
        if foreground_flag == "foreground_point":
            foreground_flag = 1
        else:
            foreground_flag = 0
        SAM_labels.append(foreground_flag)
        input_label = np.array(SAM_labels)

        masks, scores, logits = predictor.predict(
            point_coords=input_point,
            point_labels=input_label,
            multimask_output=True,
        )

        global masks_selected_tmp
        masks_selected_tmp = masks
        transparent_layer = 0
        for idx, mask in enumerate(masks_selected):
            color = color_list[idx]
            transparent_layer = (
                mask[1].reshape(h, w, 1) * color.reshape(1, 1, -1) + transparent_layer
            )

        color = color_list[len(masks_selected)]
        transparent_layer = (
            masks_selected_tmp[1].reshape(h, w, 1) * color.reshape(1, 1, -1)
            + transparent_layer
        )

        transparent_layer = Image.fromarray(transparent_layer.astype(np.uint8))
        black_background = Image.new("RGB", transparent_layer.size, (0, 0, 0))

        rgb_layer = transparent_layer.convert("RGB")
        black_background.paste(rgb_layer, mask=transparent_layer.split()[-1])
        black_background.save(mask_image_path)

        mask_image = cv2.imread(mask_image_path)
        df = pd.DataFrame(mask_image.reshape(-1, 3), columns=["R", "G", "B"])
        unique_colors_df = df.drop_duplicates()
        unique_colors = unique_colors_df.to_numpy()
        unique_colors = unique_colors[~np.all(unique_colors == [0, 0, 0], axis=1)]
        for color in unique_colors:
            color_tuple = tuple(color)
            if color_tuple not in mask_colors:
                mask_colors.append(color_tuple)
        print("Unique colors in the mask image:", mask_colors)

        alpha_coef = 0.99
        im2_data = transparent_layer.getdata()
        new_im2_data = [(r, g, b, int(a * alpha_coef)) for r, g, b, a in im2_data]
        transparent_layer.putdata(new_im2_data)
        trajectory_map = Image.alpha_composite(
            transparent_background, transparent_layer
        )

    # Draw Trajectory
    else:
        print("Draw Trajectory...")
        transparent_background = Image.open(first_frame_path).convert("RGBA")
        w, h = transparent_background.size
        transparent_layer = 0
        for idx, mask in enumerate(masks_selected):
            color = color_list[idx]
            transparent_layer = (
                mask[1].reshape(h, w, 1) * color.reshape(1, 1, -1) + transparent_layer
            )

        for idx, track in enumerate(click_points):
            mask = np.zeros((h, w, 3))
            color = color_list[idx + 1]
            transparent_layer = (
                mask[:, :, 0].reshape(h, w, 1) * color.reshape(1, 1, -1)
                + transparent_layer
            )

            if len(track) > 1:
                for i in range(len(track) - 1):
                    start_point = track[i]
                    end_point = track[i + 1]
                    vx = end_point[0] - start_point[0]
                    vy = end_point[1] - start_point[1]
                    arrow_length = np.sqrt(vx**2 + vy**2)
                    if i == len(track) - 2:
                        cv2.arrowedLine(
                            transparent_layer,
                            tuple(start_point),
                            tuple(end_point),
                            (255, 0, 0, 255),
                            2,
                            tipLength=8 / arrow_length,
                        )
                    else:
                        cv2.line(
                            transparent_layer,
                            tuple(start_point),
                            tuple(end_point),
                            (255, 0, 0, 255),
                            2,
                        )
            else:
                cv2.circle(transparent_layer, tuple(track[0]), 5, (255, 0, 0, 255), -1)

        transparent_layer = Image.fromarray(transparent_layer.astype(np.uint8))
        alpha_coef = 0.99
        im2_data = transparent_layer.getdata()
        new_im2_data = [(r, g, b, int(a * alpha_coef)) for r, g, b, a in im2_data]
        transparent_layer.putdata(new_im2_data)

        trajectory_map = Image.alpha_composite(
            transparent_background, transparent_layer
        )
    return click_points, trajectory_map


def start_segment(click_points):
    global SAM_labels
    SAM_labels = []
    click_points.append([])
    return click_points, 1


def start_traj(click_points):
    if not click_points or masks_selected_tmp is None:
        raise gr.Error("Click on the start frame to select an object first.")
    click_points[-1] = []
    masks_selected.append(masks_selected_tmp)
    return click_points, 0


def process_points(points, frames=49):
    defualt_points = [[128, 128]] * frames

    if len(points) < 2:
        return defualt_points

    elif len(points) >= frames:
        skip = len(points) // frames
        return points[::skip][: frames - 1] + points[-1:]
    else:
        insert_num = frames - len(points)
        insert_num_dict = {}
        interval = len(points) - 1
        n = insert_num // interval
        m = insert_num % interval
        for i in range(interval):
            insert_num_dict[i] = n
        for i in range(m):
            insert_num_dict[i] += 1

        res = []
        for i in range(interval):
            insert_points = []
            x0, y0 = points[i]
            x1, y1 = points[i + 1]

            delta_x = x1 - x0
            delta_y = y1 - y0
            for j in range(insert_num_dict[i]):
                x = x0 + (j + 1) / (insert_num_dict[i] + 1) * delta_x
                y = y0 + (j + 1) / (insert_num_dict[i] + 1) * delta_y
                insert_points.append([int(x), int(y)])

            res += points[i : i + 1] + insert_points
        res += points[-1:]
        return res


def fn_vis_traj(traj_list, num_frames=49):
    if not traj_list:
        raise gr.Error("Select an object and draw a new trajectory first.")
    mask_image = cv2.imread(mask_image_path)

    imgs = []
    imgs.append(mask_image)
    boxes = {}
    transformations = {}

    for idx, traj in enumerate(traj_list):
        color = np.array(mask_colors[idx], dtype=np.uint8)
        mask = cv2.inRange(mask_image, color, color)
        x, y, w, h = cv2.boundingRect(mask)
        print(f"Initial box for color {color}: x={x}, y={y}, w={w}, h={h}")
        boxes[tuple(map(int, color))] = (x, y, w, h)
        processed_points = process_points(traj, frames=num_frames)
        print(f"Processed points for color {color}: {processed_points}")

        frame_transforms = []
        for i in range(len(processed_points) - 1):
            start_point = processed_points[i]
            end_point = processed_points[i + 1]
            dx = end_point[0] - start_point[0]
            dy = end_point[1] - start_point[1]
            frame_transforms.append((dx, dy, 0, 0))  # dw 和 dh 默认为 0
        transformations[tuple(map(int, color))] = frame_transforms

    prev_boxes = boxes.copy()
    for frame_idx in range(0, num_frames - 1):
        translated_image = np.zeros_like(mask_image)
        for color, (x, y, w, h) in prev_boxes.items():
            translation = transformations.get(color, [(0, 0, 0, 0)] * num_frames)
            dx, dy, dw, dh = translation[frame_idx]
            new_x, new_y = x + dx, y + dy
            new_w, new_h = w + dw, h + dh
            cv2.rectangle(
                translated_image,
                (new_x, new_y),
                (new_x + new_w, new_y + new_h),
                color,
                thickness=min(mask_image.shape[0], mask_image.shape[1]) // 100,
            )
            prev_boxes[color] = (new_x, new_y, new_w, new_h)

        imgs.append(translated_image)

    fps = 8
    writer = imageio.get_writer(traj_video_path, format="mp4", mode="I", fps=fps)

    for img in imgs:
        if len(img.shape) == 3 and img.shape[2] == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        writer.append_data(img)

    writer.close()

    return traj_video_path


CACHE_MODES = {"Off": False, "Standard": True, "Adaptive": "adaptive"}
ESTIMATES = {
    name.title(): f"**M4 Max reference** · {duration(seconds)} on a 64 GB Mac"
    for name, seconds in BENCHMARK_SECONDS.items()
}
ESTIMATES["Custom"] = "Custom settings · Time estimates appear after the first step."


def cache_label(settings):
    return next(name for name, mode in CACHE_MODES.items() if mode == settings.cache)


def editor_settings(name):
    return render_settings(
        name, get_device(), dynamic_cfg=model_args.use_dynamic_cfg,
        guidance_scale=model_args.guidance_scale,
    )


def matching_preset(settings):
    return next((name for name in PRESETS if editor_settings(name) == settings), None)


def render_controls():
    """Presets populate the existing controls, keeping the model_run API intact."""
    defaults = editor_settings(preset_name(model_args))
    selected = matching_preset(defaults)
    device = get_device()

    preset = gr.Radio(
        label="Render preset",
        choices=[name.title() for name in PRESETS] + ["Custom"],
        value=(selected or "custom").title(),
        info="Preview checks motion in 10 steps. Balanced uses 20. Quality runs all 50 "
             "with full attention and guidance. Faster modes may change motion and detail.",
        interactive=True,
    )
    estimate = gr.Markdown(ESTIMATES[(selected or "custom").title()])
    steps = gr.Slider(
        minimum=1, maximum=max(50, defaults.steps), step=1,
        value=defaults.steps, label="Denoising steps", interactive=True,
    )
    with gr.Accordion("Render settings", open=selected is None) as details:
        windowed = gr.Checkbox(
            label="Faster preview with windowed attention",
            value=defaults.windowed, visible=supports_windows(device), interactive=True,
            info="Limits which frames some layers can see. Leave off for final renders.",
        )
        cache = gr.Radio(
            label="Denoising cache", choices=list(CACHE_MODES),
            value=cache_label(defaults), visible=not model_args.use_dynamic_cfg,
            interactive=True,
            info="For 8+ steps. Standard reuses a stable prediction once, Adaptive up to twice.",
        )
        cutoff = gr.Checkbox(
            label="Reduce guidance for faster previews",
            value=defaults.cfg_cutoff, interactive=True,
            visible=not model_args.use_dynamic_cfg and model_args.guidance_scale > 1,
            info="For 9+ steps. May weaken prompt details after step 8.",
        )
        int8 = gr.Checkbox(
            label="Use 8-bit weights to save memory",
            value=defaults.int8, visible=device.type == "mps", interactive=True,
            info="Experimental. May change motion and detail. Adds time during loading.",
        )
    controls = [steps, windowed, cache, cutoff, int8]

    # Apply all five values locally. Server callbacks could arrive out of order
    # when changing presets or pressing Generate immediately after a selection.
    profiles = {}
    for name in PRESETS:
        s = editor_settings(name)
        profiles[name.title()] = [s.steps, s.windowed, cache_label(s), s.cfg_cutoff, s.int8]
    updates = {
        label: [*values, gr.skip(), ESTIMATES[label]] for label, values in profiles.items()
    }
    updates["Custom"] = [gr.skip() for _ in controls] + [gr.update(open=True), ESTIMATES["Custom"]]
    preset.input(
        fn=None, inputs=preset, outputs=[*controls, details, estimate], api_name=False,
        js=f"(label) => ({json.dumps(updates)})[label]",
    )
    gr.on(
        triggers=[control.input for control in controls],
        fn=None, inputs=controls, outputs=[preset, estimate], api_name=False,
        js=f"""(...values) => {{
            const profiles = {json.dumps(profiles)};
            const label = Object.keys(profiles).find(name =>
                profiles[name].every((v, i) => v === values[i])
            ) || "Custom";
            return [label, ({json.dumps(ESTIMATES)})[label]];
        }}""",
    )
    return controls, preset, estimate, details


def model_run(
    prompt, seed, steps=None, fps=8, num_frames=49, weight=1.0, *,
    windowed=None, denoising_cache=None, cfg_cutoff=None, int8_weights=None, job=None,
    save_history=True,
):
    if not os.path.isfile(traj_video_path):
        raise gr.Error('Visualize a trajectory or load an example first.')
    defaults = editor_settings(preset_name(model_args))
    settings = RenderSettings(
        steps=defaults.steps if steps is None else int(steps),
        windowed=defaults.windowed if windowed is None else windowed,
        cache=defaults.cache if denoising_cache is None else denoising_cache,
        cfg_cutoff=defaults.cfg_cutoff if cfg_cutoff is None else cfg_cutoff,
        int8=defaults.int8 if int8_weights is None else int8_weights,
    )
    device = get_device()
    preset = matching_preset(settings)
    job = job or RenderProgress()
    job.start(device, preset)
    suffix = settings.suffix(preset)
    stem, extension = os.path.splitext(output_path)
    video_path = f"{stem}{suffix}{extension}"
    directory = Path(video_path).parent
    directory.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=directory) as temp:
        # Snapshot before loading weights. A different example selected during
        # the render must never change the recipe or the inputs being rendered.
        bundle = Path(temp) / "render"
        bundle.mkdir()
        shutil.copyfile(first_frame_path, bundle / "first_frame.png")
        shutil.copyfile(traj_video_path, bundle / "trajectory.mp4")
        _render_video(
            bundle, settings, suffix, device, job, prompt, seed, fps, num_frames, weight
        )
        if save_history:
            RenderHistory(output_path).publish(
                job, bundle, video_path, prompt=prompt, seed=seed, settings=settings,
                preset=preset or "custom", device=str(device), fps=fps,
                num_frames=num_frames, weight=weight, **model_recipe(),
            )
        else:
            job.publish(bundle / "output.mp4", video_path)
    return video_path


def model_recipe():
    return {
        "model": model_args.pretrained_model_name_or_path,
        "controlnet": model_args.pretrained_controlnet_path,
        "perception_head": (
            model_args.pretrained_perception_head_path if model_args.use_perception_head else None
        ),
        "guidance_scale": model_args.guidance_scale,
        "use_dynamic_cfg": model_args.use_dynamic_cfg,
    }


def _render_video(bundle, settings, suffix, device, job, prompt, seed, fps, num_frames, weight):
    global pipe, predictor
    if pipe is None:
        predictor = None
        reclaim_memory(get_device())
        pipe = load_pipeline(
            model_args, windowed_attention=settings.windowed, int8_weights=settings.int8
        )

    job.update("Preparing inputs")
    pipeline_args = {
        "image": load_image(str(bundle / "first_frame.png")),
        "prompt": prompt,
        "guidance_scale": model_args.guidance_scale,
        "use_dynamic_cfg": model_args.use_dynamic_cfg,
        "height": 480,
        "width": 720,
        "max_sequence_length": pipe.transformer.config.max_text_seq_length,
        "trajectory_maps": load_video(str(bundle / "trajectory.mp4")),
        "controlnet_weights": float(weight),
    }
    print("Generating:", prompt)
    separate_decode = device.type == "mps"
    try:
        with job.watch_blocks(pipe):
            result = pipe(
                **pipeline_args,
                num_frames=num_frames,
                num_inference_steps=settings.steps,
                denoising_cache=settings.cache,
                cfg_cutoff=settings.cfg_cutoff,
                generator=torch.Generator().manual_seed(seed),
                output_type="latent" if separate_decode else "np",
                offload_after_inference=not (separate_decode and pipe.stream_controlnet),
                report_progress=job.update,
            )
    finally:
        if separate_decode:
            # Free the denoising models before decoding on unified memory.
            pipe = None
            reclaim_memory(device)

    pending = str(bundle / "output.mp4")
    if separate_decode:
        from decode_saved_latents import decode_with_cpu_fallback

        job.update("Saving latents")
        latents_path = os.path.join(
            os.path.dirname(output_path), f"latents_{settings.steps}steps{suffix}.pt"
        )
        torch.save(result.frames.cpu(), latents_path)
        decode_with_cpu_fallback(
            latents_path, pending, fps=fps, device=device, report_progress=job.update
        )
    else:
        job.update("Exporting MP4")
        export_to_video(result.frames[0], pending, fps=fps)


def add_provided_example(example_name):
    provided_traj_path = PROVIDED_EXAMPLES[example_name][0]
    provided_first_frame_path = PROVIDED_EXAMPLES[example_name][1]
    provided_prompt = PROVIDED_EXAMPLES[example_name][2]
    provided_seed = PROVIDED_EXAMPLES[example_name][3]
    os.makedirs(os.path.dirname(traj_video_path), exist_ok=True)
    os.makedirs(os.path.dirname(first_frame_path), exist_ok=True)
    shutil.copy(provided_traj_path, traj_video_path)
    shutil.copy(provided_first_frame_path, first_frame_path)
    return traj_video_path, first_frame_path, provided_prompt, provided_seed


def saved_render(history, key):
    try:
        return history.read(key)
    except (OSError, ValueError) as error:
        raise gr.Error("Select an available render. Refresh history if a file was moved.") from error


def restore_render(history, key):
    folder, record = saved_render(history, key)
    settings = record.settings
    if any(getattr(record, name) != value for name, value in model_recipe().items()):
        raise gr.Error("Restart the editor with the saved model and guidance settings to reload this render.")
    if (record.fps, record.num_frames, record.weight) != (8, 49, 1.0):
        raise gr.Error("This render uses frame or trajectory settings unavailable in the editor.")
    device = get_device()
    if (settings.windowed and not supports_windows(device)) or (settings.int8 and device.type != "mps"):
        raise gr.Error("This render needs the original Mac acceleration settings.")
    shutil.copyfile(folder / "first_frame.png", first_frame_path)
    shutil.copyfile(folder / "trajectory.mp4", traj_video_path)
    clear_selection()
    label = record.preset.title()
    maximum = max(50, settings.steps, editor_settings(preset_name(model_args)).steps)
    return [
        first_frame_path, traj_video_path, [], None, record.prompt, record.seed,
        gr.update(value=settings.steps, maximum=maximum),
        settings.windowed, cache_label(settings), settings.cfg_cutoff, settings.int8,
        label, ESTIMATES[label], gr.update(open=label == "Custom"),
    ]


def history_controls(history):
    """Two independently selectable clips. Only the left selection edits the shot."""
    def preview(key):
        if not key:
            return None, ""
        folder, record = saved_render(history, key)
        settings = record.settings
        summary = " · ".join([
            record.preset.title(), record.step_label, f"Seed {record.seed}",
            f"Rendered in {duration(record.elapsed_seconds)}", record.device.upper(),
        ])
        options = " · ".join([
            "Windowed attention" if settings.windowed else "Full attention",
            "Cache off" if not settings.cache else f"{cache_label(settings)} cache",
            "Guidance cutoff on" if settings.cfg_cutoff else "Guidance cutoff off",
            "INT8" if settings.int8 else "BF16",
        ])
        return str(folder / "output.mp4"), (
            f"<strong>{escape(summary)}</strong><br>{escape(options)}"
            f'<p style="white-space:pre-wrap;overflow-wrap:anywhere">{escape(record.prompt)}</p>'
        )

    with gr.Row():
        gr.Markdown("## Render history")
        refresh = gr.Button("Refresh history", size="sm", scale=0)
    note = gr.Markdown()
    outputs = [note]
    selectors = []
    with gr.Column(visible=False) as gallery:
        outputs.append(gallery)
        with gr.Row():
            for side, label in (("a", "Saved render"), ("b", "Compare with")):
                with gr.Column():
                    select = gr.Dropdown(choices=[], label=label, interactive=True, value=None)
                    video = gr.Video(
                        label=label, interactive=False, show_label=False,
                        elem_id=f"history-{side}", include_audio=False,
                    )
                    details = gr.HTML()
                    select.input(
                        preview, inputs=select, outputs=[video, details], queue=False,
                        api_name=False, show_progress="hidden", trigger_mode="always_last",
                    )
                    selectors.append(select)
                    outputs.extend([select, video, details])
        with gr.Row():
            load = gr.Button("Load into editor")
            rerun = gr.Button("Regenerate", variant="primary")
            play = gr.Button("Play both from start")
            pause = gr.Button("Pause both")
        outputs.extend([play, pause])
        for button, action in [
            (play, "v.currentTime = 0; v.play();"),
            (pause, "v.pause();"),
        ]:
            button.click(
                fn=None, api_name=False,
                js=f"""() => {{
                    for (const v of document.querySelectorAll('#history-a video, #history-b video')) {{
                        {action}
                    }}
                }}""",
            )

    def refresh_history():
        choices = history.choices()
        message = (
            "Load or regenerate the **saved render**. Regenerating saves a new copy."
            if choices else "Completed renders will appear here on this computer."
        )
        if len(choices) == 1:
            message += " Save another render to compare the two."
        values = [message, gr.update(visible=bool(choices))]
        for index in range(2):
            key = choices[index][1] if index < len(choices) else None
            values.extend([gr.update(choices=choices, value=key), *preview(key)])
        return [*values, gr.update(visible=len(choices) > 1), gr.update(visible=len(choices) > 1)]

    refresh_options = {
        "fn": refresh_history, "outputs": outputs, "api_name": False,
        "queue": False, "show_progress": "hidden",
    }
    refresh.click(**refresh_options)
    return selectors[0], load, rerun, refresh_options


def main(args):
    global canvas_width, canvas_height
    canvas_width, canvas_height = 720, 480
    local = args.get("server_name", "127.0.0.1") in ("127.0.0.1", "localhost", "::1")
    history = RenderHistory(output_path) if local and not args.get("share") else None

    demo = gr.Blocks(css="""
        /* Keep the previous reading legible while the timer requests the next one. */
        #render-status.pending, #render-status .pending { opacity: 1; }
        #render-status progress {
            display: block;
            width: 100%;
            height: 8px;
            margin: 8px 0;
            border: none;
            border-radius: 4px;
            overflow: hidden;
            accent-color: var(--color-accent);
        }
        #render-status progress::-webkit-progress-bar { background: var(--border-color-primary); }
        #render-status progress::-webkit-progress-value { background: var(--color-accent); }
    """)
    with demo:
        gr.Markdown(
            """
            <div style="text-align: center; font-size: 32px; font-weight: bold; margin-bottom: 20px;">
                MagicMotion: Controllable Video Generation with Dense-to-Sparse Trajectory Guidance
            </div>
            <div style="text-align: center;font-size: 20px;">
                <a href="https://github.com/quanhaol/MagicMotion">Github</a> |
                <a href="https://quanhaol.github.io/magicmotion-site/">Project Page</a> |
                <a href="https://arxiv.org/abs/2503.16421">arXiv</a>
            </div>
            """
        )
        segment_flag = gr.State()
        click_points = gr.State([])

        with gr.Column():
            with gr.Row():
                with gr.Column():
                    # step1 - Segment out Moving Object
                    gr.Markdown(
                        "---\n## Step 1/3: Segment the Moving Object",
                        show_label=False,
                        visible=True,
                    )
                    gr.Markdown(
                        "(Currently, this demo supports only MagicMotion Stage 2 and is limited to box translation without box shape changes. \
                        To explore the full version of MagicMotion, please use the command line provided on <a href='https://github.com/quanhaol/MagicMotion'>GitHub</a>.) \
                        \n 1. Upload the start image via the `Upload Start Image` button. \
                        \n 2. **Click the `Select Area with SAM` button.** \
                        \n 3. **Click on `Point Labels` to determine whether the current input point is in foreground or background.** \
                        \n 4. Click on `Start Frame` to segment out main objects.",
                        show_label=False,
                        visible=True,
                    )
                    foreground_flag = gr.Radio(
                        choices=["foreground_point", "background_point"],
                        value="foreground_point",
                        label="Point Labels",
                        interactive=True,
                        visible=True,
                    )
                    with gr.Row():
                        image_upload_button = gr.UploadButton(
                            label="Upload Start Image", file_types=["image"]
                        )
                        select_area_button = gr.Button(value="Select Area with SAM")
                    # step2 - object motion control - draw yourself
                    gr.Markdown(
                        "---\n## Step 2/3: Draw A Trajectory",
                        show_label=False,
                        visible=True,
                    )
                    gr.Markdown(
                        "\n 1. **Click the `Add New Trajectory` button.** \
                        \n 2. Click on the `Start Frame` to create a trajectory. Each click adds a new point to the trajectory. \
                        \n 3. Click on `Visualize Trajectory` to generate trajectory video. \
                        \n 4. Return to Step1 if you want to add another moving object and trajectory.",
                        show_label=False,
                        visible=True,
                    )

                    with gr.Row():
                        add_drag_button = gr.Button(value="Add New Trajectory")
                        traj_vis = gr.Button(value="Visualize Trajectory", visible=True)

                with gr.Column():
                    input_image = gr.Image(
                        label="Start Frame",
                        interactive=True,
                        height=canvas_height,
                        width=canvas_width,
                    )

                    vis_traj = gr.Video(
                        value=None,
                        label="Trajectory",
                        visible=True,
                        width=canvas_width,
                        height=canvas_height,
                    )

            # step2 - Add prompt and seed to generate videos
            with gr.Row():
                with gr.Column():
                    gr.Markdown(
                        "---\n## Step 3/3: Add prompt and seed",
                        show_label=False,
                        visible=True,
                    )
                    prompt = gr.Textbox(
                        value="", label="Prompt", interactive=True, visible=True
                    )
                    seed = gr.Number(
                        value=42,
                        precision=0,
                        interactive=True,
                        label="Seed",
                        visible=True,
                    )
                    controls, preset, estimate, details = render_controls()
                    with gr.Row():
                        start = gr.Button("Generate", variant="primary")
                        cancel = gr.Button("Cancel", interactive=False)
                    status = gr.HTML(elem_id="render-status")
                    timer = gr.Timer(2, active=False)
                    render_job = gr.State()
                with gr.Column():
                    gen_video = gr.Video(
                        value=None, label="Generated video", visible=True
                    )

            if history:
                selected, load, rerun, refresh_options = history_controls(history)
                demo.load(**refresh_options)

            # traj examples
            with gr.Column():
                gr.Markdown("---\n## Examples", show_label=False, visible=True)
                with gr.Row():
                    example_1 = gr.Button(value="cartoon_wizard", visible=True)
                    example_2 = gr.Button(value="floatie", visible=True)
                    example_3 = gr.Button(value="child_horse", visible=True)
                    example_4 = gr.Button(value="priestess", visible=True)

        example_1.click(
            fn=add_provided_example,
            inputs=[example_1],
            outputs=[vis_traj, input_image, prompt, seed],
        )
        example_2.click(
            fn=add_provided_example,
            inputs=[example_2],
            outputs=[vis_traj, input_image, prompt, seed],
        )
        example_3.click(
            fn=add_provided_example,
            inputs=[example_3],
            outputs=[vis_traj, input_image, prompt, seed],
        )
        example_4.click(
            fn=add_provided_example,
            inputs=[example_4],
            outputs=[vis_traj, input_image, prompt, seed],
        )

        image_upload_button.upload(
            preprocess_first_frame,
            image_upload_button,
            [input_image, click_points],
        )
        select_area_button.click(
            start_segment, click_points, [click_points, segment_flag]
        )

        add_drag_button.click(start_traj, click_points, [click_points, segment_flag])

        input_image.select(
            fn=image_click,
            inputs=[click_points, segment_flag, foreground_flag],
            outputs=[click_points, input_image],
        )
        traj_vis.click(
            fn=fn_vis_traj,
            inputs=click_points,
            outputs=[vis_traj],
        )

        edit_fields = [
            input_image, vis_traj, click_points, segment_flag, prompt, seed,
            *controls, preset, estimate, details,
        ]
        history_actions = [load, rerun] if history else []
        if history:
            load.click(
                lambda key: restore_render(history, key), inputs=selected, outputs=edit_fields,
                api_name=False, scroll_to_output=True,
            )

        def prepare(evt: gr.EventData, key=None):
            updates = (
                restore_render(history, key) if history and evt.target == rerun
                else [gr.skip() for _ in edit_fields]
            )
            return [
                RenderProgress(), gr.Timer(2, active=True), gr.update(interactive=False),
                gr.update(interactive=True), "Queued",
                *[gr.update(interactive=False) for _ in history_actions], *updates,
            ]

        def generate(
            prompt, seed, steps, windowed, denoising_cache, cfg_cutoff=False,
            int8_weights=False, job=None,
        ):
            global pipe
            # API calls can enter directly without the editor's prepare event.
            job = job or RenderProgress()
            try:
                return model_run(
                    prompt, seed, steps, windowed=windowed,
                    # Older API clients send the original checkbox boolean.
                    denoising_cache=CACHE_MODES.get(denoising_cache, denoising_cache),
                    cfg_cutoff=cfg_cutoff, int8_weights=int8_weights, job=job,
                    save_history=history is not None,
                )
            except RenderCancelled:
                job.finish("Cancelled")
            except Exception:
                job.finish("Render failed")
                pipe = None
                raise
            # Once the traceback is gone, discard any partially offloaded pipeline.
            pipe = None
            reclaim_memory(get_device())
            return gr.skip()

        def stop(job):
            if job is not None:
                job.cancel()
                return gr.update(interactive=False), job.status()
            return gr.skip(), gr.skip()

        def finish(job):
            return (
                None, gr.Timer(active=False), gr.update(interactive=True),
                gr.update(interactive=False), job.status() if job else "Render failed",
                *[gr.update(interactive=True) for _ in history_actions],
            )

        panel = [render_job, timer, start, cancel, status, *history_actions]
        finished = gr.on(
            triggers=[start.click, rerun.click] if history else [start.click],
            fn=prepare, inputs=selected if history else None, outputs=[*panel, *edit_fields],
            queue=False, api_name=False, show_progress="hidden",
        ).success(
            fn=generate,
            api_name="model_run",
            inputs=[prompt, seed, *controls, render_job],
            outputs=gen_video,
            concurrency_limit=1, show_progress="hidden",
        ).then(
            finish, inputs=render_job, outputs=panel, queue=False, api_name=False,
            show_progress="hidden",
        )
        if history:
            finished.then(**refresh_options)
        timer.tick(
            lambda job: job.status() if job else gr.skip(),
            inputs=render_job, outputs=status, queue=False, api_name=False,
            show_progress="hidden",
        )
        cancel.click(
            stop, inputs=render_job, outputs=[cancel, status], queue=False,
            api_name=False, show_progress="hidden",
        )
        gr.Markdown(article)

    demo.queue(max_size=32).launch(**args)


if __name__ == "__main__":
    global model_args
    model_args = get_args()

    launch_kwargs = {
        "server_name": "0.0.0.0" if "SPACE_ID" in os.environ else "127.0.0.1",
        "server_port": 7860,
        "inbrowser": False,
        "share": False,
    }

    main(launch_kwargs)
