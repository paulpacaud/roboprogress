"""Turn (instruction, frames) into RoboProgress inputs: frame selection, prompt, special tokens."""

from __future__ import annotations

from typing import Sequence

import numpy as np
from PIL import Image
from qwen_vl_utils import process_vision_info

from roboprogress.config import (
    NUM_FRAMES,
    OBJ_TOKEN,
    PROG_TOKEN,
    PROMPT,
    REGION_TOKEN,
    REGION_TOKENS_PER_FRAME,
    SPECIAL_TOKENS,
    SUBTASK_TOKEN,
)


def add_special_tokens(tokenizer) -> None:
    for token in SPECIAL_TOKENS:
        if token not in tokenizer.get_vocab():
            tokenizer.add_special_tokens({"additional_special_tokens": [token]})
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token


def sample_frame_indices(num_frames: int, num_samples: int = NUM_FRAMES) -> list[int]:
    """`num_samples` indices evenly spaced over [0, num_frames - 1], first and last frame included (all frames when the
    clip is shorter)."""
    if num_frames <= num_samples:
        return list(range(num_frames))
    indices = np.rint(np.linspace(0, num_frames - 1, num_samples)).astype(int).tolist()
    indices[0], indices[-1] = 0, num_frames - 1
    for k in range(1, len(indices)):
        indices[k] = min(max(indices[k], indices[k - 1]), num_frames - 1)
    return indices


def pad_frames(frames: list, num_frames: int = NUM_FRAMES) -> list:
    """Repeat the last frame up to `num_frames` (the model always sees NUM_FRAMES frames)."""
    return list(frames) + [frames[-1]] * (num_frames - len(frames))


def to_pil(frame) -> Image.Image:
    """RGB PIL image, at its own resolution (the model reads frames as given, like the training data: about 240 px
    high)."""
    image = frame if isinstance(frame, Image.Image) else Image.fromarray(np.asarray(frame, dtype=np.uint8))
    return image.convert("RGB")


def build_conversation(task: str, frames: Sequence[Image.Image]) -> list[dict]:
    """One user turn: the prompt, then per frame the image and its tokens image -> <|obj|> -> 18 x <|region|> ->
    <|subtask|> -> <|prog_token|> (the progress token reads every grounding token of its frame)."""
    content = [{"type": "text", "text": PROMPT.format(task=task)}]
    for frame in frames:
        content += [
            {"type": "image", "image": frame},
            {"type": "text", "text": OBJ_TOKEN},
            {"type": "text", "text": REGION_TOKEN * REGION_TOKENS_PER_FRAME},
            {"type": "text", "text": SUBTASK_TOKEN},
            {"type": "text", "text": PROG_TOKEN},
        ]
    return [{"role": "user", "content": content}]


def build_inputs(processor, tasks: Sequence[str], clips: Sequence[Sequence[Image.Image]]):
    """Batch of model inputs (input_ids, attention_mask, pixel_values, image_grid_thw) for clips of the same number of
    frames (at most NUM_FRAMES).

    Images keep their size, rounded to a multiple of 32 pixels by qwen_vl_utils (no other resize)."""
    if len({len(clip) for clip in clips}) != 1 or not 0 < len(clips[0]) <= NUM_FRAMES:
        raise ValueError(f"the clips of a batch need the same number of frames, at most {NUM_FRAMES}")
    conversations = [build_conversation(task, clip) for task, clip in zip(tasks, clips)]
    texts = [
        processor.apply_chat_template(
            conv, tokenize=False, add_generation_prompt=False, add_vision_id=True, enable_thinking=False, fps=1
        )
        for conv in conversations
    ]
    images, _, _ = process_vision_info(
        conversations,
        return_video_kwargs=True,
        return_video_metadata=True,
        image_patch_size=processor.image_processor.patch_size,
    )
    return processor(
        text=texts, images=images, padding=True, truncation=False, do_resize=False, return_tensors="pt"
    )
