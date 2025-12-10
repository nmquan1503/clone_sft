import os

# --- Environment Setup ---
os.environ["CUDA_VISIBLE_DEVICES"] = "0,1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

# --- Model Configurations ---
BASE_MODEL_NAME = "unsloth/Qwen3-Coder-30B-A3B-Instruct"
MAX_SEQ_LENGTH = 2048
DTYPE = None  # None = auto detection (usually bfloat16 for Ampere+)
LOAD_IN_4BIT = False
LOAD_IN_8BIT = False
FULL_FINETUNING = False

# --- File Paths ---
# Update these paths to match your actual directory structure
DATASET_DIR = "/workspace/dataset"
TRAIN_FILE = os.path.join(DATASET_DIR, "train_without_reasoning.json")
EVAL_FILE = os.path.join(DATASET_DIR, "train_synsql_think_processed.json")
FEWSHOT_FILE = os.path.join(DATASET_DIR, "bird-dataset/fewshot_data_processed.json")
GRPO_TRAIN_FILE = os.path.join(DATASET_DIR, "train_think_processed.json")

# Output Directories
SFT_OUTPUT_DIR = "/workspace/model/sql_sft_model"
GRPO_OUTPUT_DIR = "/workspace/model/grpo_model"
LOGS_DIR = "./logs"