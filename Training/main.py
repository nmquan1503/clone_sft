import config
import os
from train_sft import train_sft
from train_grpo import train_grpo
from infer import run_infer
import pynvml
import gc
import torch
# from opensloth.patching.ddp_patch import ddp_patch
import argparse

os.environ["UNSLOTH_COMPILE_DISABLE"] = "1" 
os.environ["UNSLOTH_DISABLE_CACHE"] = "1"
# os.environ["UNSLOTH_DISABLE_RL_PATCH"] = "1"

# Nếu muốn chạy song song trên nhiều GPU, chạy lệnh:
# accelerate launch --config_file /workspace/default_config.yaml /workspace/Training/main.py --sft --grpo

# Muốn hiệu chỉnh thông số để chạy multi GPU:
# accelerate config

if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--sft", action="store_true", help="Enable SFT training phase")
    parser.add_argument("--grpo", action="store_true", help="Enable GRPO training phase")

    opt = parser.parse_args()

    WORLD_SIZE = int(os.environ.get('WORLD_SIZE', 1))
    LOCAL_RANK = int(os.environ.get('LOCAL_RANK', -1))
    IS_MAIN_PROCESS = LOCAL_RANK in [-1, 0]

    if IS_MAIN_PROCESS:
        print(f"GPUs available: {WORLD_SIZE}")

    
    '''if IS_MAIN_PROCESS:
        import subprocess 
        logdir = "./logs"
        port = 6006
        #Launch TensorBoard in the background
        tb_proc = subprocess.Popen(
                ["tensorboard", f"--logdir={logdir}", f"--port={port}", "--bind_all"],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                env=os.environ,
            )
        print(f" TensorBoard running http://127.0.0.1: (port) (PID={tb_proc.pid}), open it up via https://<pod-id>-6006.proxy.runpod.net/. Note that this requires port 6006 to be exposed on the pod.")'''

    #run_infer("/workspace/model/sql_sft_model/checkpoint-67", config.EVAL_FILE)

    if opt.sft:
        gc.collect()
        torch.cuda.empty_cache()

        # ddp_patch()
        sft_model_path = train_sft(
            train_file_path=config.TRAIN_FILE,
            model_name=config.BASE_MODEL_NAME,
            output_dir=config.SFT_OUTPUT_DIR,
            IS_MAIN_PROCESS=IS_MAIN_PROCESS,
            WORLD_SIZE=WORLD_SIZE,
        )

        print(f"Pipeline finished. Model saved at: {sft_model_path}")
    
    if opt.grpo:
        gc.collect()
        torch.cuda.empty_cache()

        sft_model_path="/workspace/model/sql_sft_model/checkpoint-30"

        grpo_model_path = train_grpo(
            train_file_path=config.GRPO_TRAIN_FILE,
            model_name=sft_model_path,
            output_dir=config.GRPO_OUTPUT_DIR,
            IS_MAIN_PROCESS=IS_MAIN_PROCESS,
            WORLD_SIZE=WORLD_SIZE,
        )

        print(f"Pipeline finished. Final model saved at: {grpo_model_path}")    