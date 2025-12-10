rm -r /workspace/unsloth_compiled_cache
nvidia-smi
accelerate launch --config_file /workspace/default_config.yaml /workspace/Training/main.py