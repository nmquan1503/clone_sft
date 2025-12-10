import os
import json
import torch
import torch.nn as nn
from vllm import SamplingParams
import re
from datasets import Dataset
from unsloth import FastModel,  is_bfloat16_supported
from trl import GRPOTrainer, GRPOConfig
import config
from utils_sql import execute_sql, normalize_results
from data_utils import format_generation_prompt
from torch.distributed import destroy_process_group

def patch_ddp_to_be_transparent():
    original_getattr = getattr(nn.parallel.DistributedDataParallel, "__getattr__", None)

    def patched_getattr(self, name):
        try:
            if original_getattr:
                return original_getattr(self, name)
            return super(nn.parallel.DistributedDataParallel, self).__getattr__(name)
        except AttributeError:
            return getattr(self.module, name)

    nn.parallel.DistributedDataParallel.__getattr__ = patched_getattr

patch_ddp_to_be_transparent()

SQL_KEYWORDS = {
    'select', 'from', 'where', 'group', 'by', 'order', 'limit', 'and', 'or', 
    'not', 'in', 'between', 'like', 'is', 'null', 'having', 'distinct', 
    'as', 'join', 'on', 'left', 'right', 'inner', 'outer', 'count', 'sum', 
    'avg', 'max', 'min', 'case', 'when', 'then', 'else', 'end', 'asc', 'desc'
}

def extract_schema_keywords(sql):
    sql_clean = re.sub(r'[^a-zA-Z0-9_]', ' ', sql.lower())
    words = set(sql_clean.split())
    schema_words = {w for w in words if w not in SQL_KEYWORDS and not w.isdigit()}
    return schema_words

def train_grpo(train_file_path, mode_name, output_dir, IS_MAIN_PROCESS=False, WORLD_SIZE=1):

    print("="*60 + "\nSTARTING GRPO TRAINING\n" + "="*60)

    model, tokenizer = FastModel.from_pretrained(
        model_name=mode_name,
        max_seq_length=1234,#config.MAX_SEQ_LENGTH,
        load_in_4bit=config.LOAD_IN_4BIT,
        load_in_8bit=config.LOAD_IN_8BIT,
        full_finetuning=config.FULL_FINETUNING,
        dtype=config.DTYPE,
        device_map="balanced",#{"": torch.cuda.current_device()},
        use_gradient_checkpointing="unsloth",
        attn_implementation="flash_attention_2",
        offload_embedding = True,
    )

    if IS_MAIN_PROCESS:
        print(tokenizer.padding_size)
        print(model)
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "right"

    # Prepare Data
    with open(train_file_path, 'r', encoding='utf-8') as f:
        train_data = json.load(f)

    def format_for_training(x):
        return {
            "prompt": [
                {"role": "system", "content": x['input_seq'].split(".\n\nDatabase Engine")[0] + " \nInstructions:" + x["input_seq"].split("\n\nInstructions:")[1]},
                {"role": "user",   "content": x["input_seq"].split("question.\n\n")[1].split("\n\nInstructions:")[0]},
            ],
            "ground_truth": x["sql"], 
            "db_path": x['db_path'],
        }

    train_dataset = Dataset.from_list(train_data[:1000])
    eval_dataset = Dataset.from_list(train_data[1501:2000])

    column_names = train_dataset.column_names

    train_dataset = train_dataset.map(format_for_training,  remove_columns=column_names)
    eval_dataset = eval_dataset.map(format_for_training,  remove_columns=column_names)

    def reward_function(completions, ground_truth, db_path, **kwargs):
        rewards = []
        for i, completion in enumerate(completions):
            #print(completion)
            # Extract SQL from markdown
            try:
                gen_sql = completion[0]['content'].split("```sql")[1].split("```")[0].strip().replace("\n", " ")
            except:
                gen_sql = completion[0]['content'].strip()

            gt_sql = ground_truth[i]
            db = db_path[i]

            if not db:
                rewards.append(0.0)
                continue

            # Execution Reward Logic
            try:
                gt_success, gt_results = execute_sql(gt_sql, db)
                gen_success, gen_results = execute_sql(gen_sql, db)

                #print(gt_results)
                #print("----------------------------------")
                #print(gen_results)

                if not gen_success:
                    rewards.append(0.0) # Syntax error
                elif normalize_results(gt_results) == normalize_results(gen_results):
                    rewards.append(1.0) # Correct result
                else:
                    rewards.append(0.1) # Executable but wrong result
            except:
                rewards.append(0.0)
        return rewards

    vllm_sampling_params = SamplingParams(
        min_p = 0.1,
        top_p = 1.0,
        top_k = -1,
        seed = 3407,
        stop = [tokenizer.eos_token],
        include_stop_str_in_output = True,
    )

    per_device_train_batch_size = 16       
    per_device_eval_batch_size = 16          
    gradient_accumulation_steps = int(64 /per_device_train_batch_size / WORLD_SIZE)

    grpo_args = GRPOConfig(
        output_dir=output_dir,

        # === Training Hyperparameters ===
        learning_rate=1.41e-5,
        num_train_epochs=1,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=4,
        gradient_accumulation_steps=8,
        gradient_checkpointing=True,
        lr_scheduler_type = "cosine",
        warmup_ratio=0.05,
        optim = "adamw_8bit",

        # === Logging ===
        logging_dir="./logs",
        logging_steps=5,

        # === Evaluation ===
        eval_strategy="steps",
        eval_steps=50,
        do_eval=True,
        save_strategy="steps",
        save_steps=100,
        max_steps=100,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,

        # === Data Preprocessing ===
        max_prompt_length=1234,
        num_generations=2,
        max_completion_length=1024,
        shuffle_dataset=True,
        remove_unused_columns=False,
        ddp_find_unused_parameters=False,

        # === Generation Parameters ===
        temperature=0.8,
        top_p=0.1,
        top_k=0,
        repetition_penalty=1.0,
        #vllm_sampling_params = vllm_sampling_params,
        vllm_gpu_memory_utilization = 0.3,

        # === GRPO Training Parameters ===
        beta=0.001,  # KL coefficient β
        epsilon=0.2,  # Clip ratio ε for lower bound
        num_iterations=1,  # Number of iterations per batch (μ)

        # === Loss Configuration ===
        loss_type="dr_grpo",
        importance_sampling_level="token",
        scale_rewards="group",
        mask_truncated_completions=False,

        # === Reference Model Settings ===
        sync_ref_model=False,
        disable_dropout=False,
        torch_compile=False,
        dataloader_num_workers=0,  

        # === Logging Options ===
        log_completions=True,
        num_completions_to_print=2,

        report_to="none",
    )

    trainer = GRPOTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        reward_funcs=reward_function,
        args=grpo_args
    )

    trainer.train()
    
    final_path = os.path.join(output_dir, "final")
    trainer.save_model(final_path)
    tokenizer.save_pretrained(final_path)

    destroy_process_group()
        
    return final_path