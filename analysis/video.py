"""Film the Keras-RL2 agents: the best run and two mid-training checkpoints.

    uv run acrobot-video

keras_rl2/record.py renders the raw frames in its own environment; here we draw the
overlay and encode them as MP4 (and as a GIF for the README).
"""
import subprocess
import tempfile
from pathlib import Path

import matplotlib.font_manager as fm
import numpy as np
from moviepy import ImageSequenceClip
from PIL import Image, ImageDraw, ImageFont

from .experiment import LABELS, ROOT, VIDEOS, backend_python, run_dir
from .results import best_run, test_means

FPS = 30
FREEZE = 45  # extra copies of the last frame, to make the goal clearly visible
EPISODE_SEED = 130
CHECKPOINT_VARIANT = "P3_Dueling_Double_DQN"
CHECKPOINT_STEPS = (50_000, 150_000)

WHITE, GREY, BLUE, CYAN = "#ffffff", "#d2d2dc", "#aacdff", "#78dcff"
GREEN, AMBER, PANEL = "#96ffa0", "#ffd296", (15, 15, 25, 170)


def _font(size):
    return ImageFont.truetype(fm.findfont("DejaVu Sans"), size)


def _torque_symbol(draw, torque, cx, cy, radius=22):
    """Circle for no torque, arrow to the right for +1 and to the left for -1."""
    if torque == 0:
        draw.ellipse([cx - radius, cy - radius, cx + radius, cy + radius], outline=CYAN, width=5)
        return
    tip, head = cx + torque * radius, radius * 0.95
    draw.line([cx - torque * radius, cy, tip - torque * head / 2, cy], fill=CYAN, width=6)
    draw.polygon([(tip, cy), (tip - torque * head, cy - head * 0.7),
                  (tip - torque * head, cy + head * 0.7)], fill=CYAN)


def annotate(frames, actions, reached, title, model):
    """Overlay the action applied at each frame (top left) and a fixed header (top right).

    The last frame is the terminal state: it shows the episode summary instead.
    """
    total, out = len(actions), []
    for i, frame in enumerate(frames):
        image = Image.fromarray(frame).convert("RGBA")
        overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)

        header = [(title, _font(19), WHITE), (model, _font(15), BLUE)]
        width = max(draw.textlength(text, font=font) for text, font, _ in header)
        left = image.width - 32 - width
        draw.rounded_rectangle([left, 8, image.width - 8, 68], radius=10, fill=PANEL)
        for row, (text, font, color) in enumerate(header):
            draw.text((left + 12, 14 + 26 * row), text, font=font, fill=color)

        draw.rounded_rectangle([8, 8, 218, 112], radius=10, fill=PANEL)
        if i < total:
            torque = int(actions[i]) - 1  # actions 0, 1, 2 -> torque -1, 0, +1
            draw.text((22, 18), f"Action  {i + 1}/{total}", font=_font(24), fill=WHITE)
            draw.text((82, 70), f"torque  {torque:+d}" if torque else "torque   0",
                      font=_font(17), fill=GREY)
            _torque_symbol(draw, torque, 48, 80)
        else:
            draw.text((22, 22), f"Total: {total}", font=_font(24), fill=WHITE)
            draw.text((22, 68), "GOAL reached" if reached else "Time limit",
                      font=_font(17), fill=GREEN if reached else AMBER)
        out.append(Image.alpha_composite(image, overlay).convert("RGB"))
    return out


def film(variant, weights, title):
    """Play one greedy episode with the given weights and return its annotated frames."""
    with tempfile.TemporaryDirectory() as tmp:
        output = Path(tmp) / "episode.npz"
        subprocess.run([backend_python("keras_rl2"), ROOT / "keras_rl2" / "record.py",
                        "--variant", variant, "--weights", weights,
                        "--episode-seed", str(EPISODE_SEED), "--output", output],
                       check=True, stderr=subprocess.DEVNULL)
        with np.load(output) as data:
            frames, actions, reached = data["frames"], data["actions"], bool(data["reached"])
    print(f"{title} ({LABELS[variant]}): {len(actions)} steps, goal reached: {reached}")
    return annotate(frames, actions, reached, title, LABELS[variant])


def save_mp4(frames, path):
    frames = [np.asarray(frame) for frame in frames + [frames[-1]] * FREEZE]
    ImageSequenceClip(frames, fps=FPS).write_videofile(str(path), codec="libx264", audio=False,
                                                       logger=None)


def save_gif(frames, path, size=400, fps=20):
    """Save a looping GIF; one palette shared by all frames avoids flicker."""
    frames = [frame.resize((size, size), Image.LANCZOS) for frame in frames]
    palette = frames[-1].quantize(64)
    frames = [frame.quantize(palette=palette, dither=Image.Dither.NONE) for frame in frames]
    durations = [1000 // fps] * (len(frames) - 1) + [2000]
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=durations, loop=0,
                   optimize=True)


def main():
    VIDEOS.mkdir(exist_ok=True)

    variant, seed, _ = best_run("keras_rl2")
    frames = film(variant, run_dir("keras_rl2", variant, seed) / "weights.h5f", "Best agent")
    save_mp4(frames, VIDEOS / "best_agent.mp4")
    save_gif(frames, VIDEOS / "best_agent.gif")

    best_seed = test_means("keras_rl2", CHECKPOINT_VARIANT).idxmax()
    for step in CHECKPOINT_STEPS:
        weights = run_dir("keras_rl2", CHECKPOINT_VARIANT, best_seed) / f"weights_step{step}.h5f"
        save_mp4(film(CHECKPOINT_VARIANT, weights, f"Step {step:,}"),
                 VIDEOS / f"dueling_step_{step}.mp4")


if __name__ == "__main__":
    main()
