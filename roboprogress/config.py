"""What must match the trained checkpoint: input layout, special tokens, prompt, head sizes and region-token geometry.

The weights were trained with these exact values; changing one breaks loading or silently changes the predictions.
"""

DEFAULT_MODEL_ID = "paulpacaud/RoboProgress-Qwen3VL-4B"
BASE_MODEL_ID = "Qwen/Qwen3-VL-4B-Instruct"  # processor / tokenizer of the checkpoint

# input layout
NUM_FRAMES = 8  # frames per clip seen by the model
REGION_GRID = 3  # region tokens: REGION_GRID x REGION_GRID tokens per region
NUM_REGIONS = 2  # object box, then the context box around it
REGION_TOKENS_PER_FRAME = NUM_REGIONS * REGION_GRID**2

# special tokens
PROG_TOKEN = "<|prog_token|>"
OBJ_TOKEN = "<|obj|>"
SUBTASK_TOKEN = "<|subtask|>"
REGION_TOKEN = "<|region|>"
# Added to the Qwen3-VL tokenizer one by one in this order: their ids must match the checkpoint's embedding rows.
SPECIAL_TOKENS = (
    "<|split_token|>",
    "<|reward_token|>",
    "<|pref_token|>",
    "<|sim_token|>",
    PROG_TOKEN,
    OBJ_TOKEN,
    SUBTASK_TOKEN,
    REGION_TOKEN,
)

PROMPT = (
    "The task for the robot is '{task}'. Given the trajectory video, predict the task progress at each frame, how far "
    "along the robot is towards completing the task, a float between 0 and 1, where 0 is the starting state and 1 is "
    "when the task is completed. If the robot is not performing the same task, predict 0 progress."
)

# heads
PROGRESS_BINS = 10  # progress head: logits over bins at linspace(0, 1, PROGRESS_BINS)
SUBTASK_DIM = 384  # subtask head: embedding compared with the primitive embeddings

# region tokens
REGION_CONTEXT_SCALE = 2.5  # context box = object box scaled by this
REGION_ZOOM_TOKENS = 6  # a region is re-encoded at REGION_ZOOM_TOKENS x REGION_ZOOM_TOKENS image tokens
COORD_MLP_DIM = 256  # hidden size of the box-coordinate projection
