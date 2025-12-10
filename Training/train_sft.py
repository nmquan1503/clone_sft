import os
import json
import torch
from datasets import Dataset, DatasetDict
from unsloth import FastModel, FastLanguageModel, is_bfloat16_supported
from trl import SFTTrainer, SFTConfig
import config
from data_utils import format_sft_example
from torch.distributed import destroy_process_group

def train_sft(train_file_path, model_name, output_dir, IS_MAIN_PROCESS=False, WORLD_SIZE=1):
    print("="*60 + "\nSTARTING SFT TRAINING\n" + "="*60)

    model, tokenizer = FastModel.from_pretrained(
        model_name=model_name,
        max_seq_length=config.MAX_SEQ_LENGTH,
        load_in_4bit=config.LOAD_IN_4BIT,
        load_in_8bit=config.LOAD_IN_8BIT,
        full_finetuning=config.FULL_FINETUNING,
        dtype=config.DTYPE,
        device_map=None,#{"": torch.cuda.current_device()},
        use_gradient_checkpointing=False,#"unsloth",
        attn_implementation="flash_attention_2",
        offload_embedding = True,
    )

    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    
    # Configure LoRA
    model = FastLanguageModel.get_peft_model(
        model,
        r=16, lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05, bias="none",
        use_rslora=True,
    )

    def format_to_messages(item):
        system_prompt = item["input_seq"].split(".\n\nDatabase Engine")[0] + " \nInstructions:" + item["input_seq"].split("\n\nInstructions:")[1]
        user_prompt = item["input_seq"].split("question.\n\n")[1].split("\n\nInstructions:")[0]
        # output_prompt = item["output_seq"].split("\n<answer>")[0] + "\n<answer>\n```sql" + item["output_seq"].split("\n<answer>")[1].split("\n</answer>")[0] + "\n```\n</answer>"
        output_prompt = item["sql"]

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},     # Schema + Evidence + Question
            {"role": "assistant", "content": output_prompt} # Target SQL
        ]
        return {"messages": messages}

    # Load Data
    with open(train_file_path, 'r', encoding='utf-8') as f:
        train_data = json.load(f)

    # with open(eval_file_path, 'r', encoding='utf-8') as f:
    #     eval_data = json.load(f)

    # Difficulty splitting logic
    train_ds_1 = [s for s in train_data[:100] if s["difficulty"] == 'simple']
    train_ds_2 = train_ds_1 + [s for s in train_data[:100] if s["difficulty"] == 'moderate']
    train_ds_3 = train_ds_2 + [s for s in train_data[:100] if s["difficulty"] == 'challenging']
    dev_ds = [s for s in train_data[101:150]]#eval_data

    raw_datasets = DatasetDict({
        "train_1": Dataset.from_list(train_ds_1),
        "train_2": Dataset.from_list(train_ds_2),
        "train_3": Dataset.from_list(train_ds_3),
        "test": Dataset.from_list(dev_ds)
    })

    print("Formatting to Chat Template...")
    for split in raw_datasets:
        raw_datasets[split] = raw_datasets[split].map(format_to_messages)

    print("Sample Label Check (First 10 tokens):", raw_datasets['train_1'][:5]["messages"])

    def tokenize_function(item):
        full_tokenized = tokenizer.apply_chat_template(
            item["messages"],
            tokenize=True,
            add_generation_prompt=False,
            truncation=True,
            max_length=config.MAX_SEQ_LENGTH,
            padding="max_length",
            return_tensors="pt"
        )
        
        input_ids = full_tokenized[0]
        labels = input_ids.clone()

        # B. Tính toán Masking (Che đi phần System và User)
        # Lấy message ngoại trừ phần assistant cuối cùng để đo độ dài prompt
        prompt_messages = item["messages"][:-1] 
        
        # Tokenize riêng phần prompt để biết nó dài bao nhiêu
        prompt_tokenized = tokenizer.apply_chat_template(
            prompt_messages,
            tokenize=True,
            add_generation_prompt=True, # Quan trọng: Thêm header của Assistant để model biết bắt đầu trả lời
            return_tensors="pt"
        )
        
        prompt_len = prompt_tokenized.shape[1]

        # C. Áp dụng Mask (-100) cho phần Prompt
        # Đảm bảo không mask vượt quá độ dài chuỗi (trường hợp bị truncate)
        mask_len = min(prompt_len, len(labels))
        labels[:mask_len] = -100

        return {
            "input_ids": input_ids,
            "labels": labels,
            "attention_mask": (input_ids != tokenizer.pad_token_id).int() # Tạo attention mask chuẩn
        }

    print("Tokenizing datasets with Chat Template...")
    # Lưu ý: Cần remove các cột cũ (input_seq, output_seq, messages, difficulty) để tránh lỗi collator
    column_names = raw_datasets["train_1"].column_names

    tokenized_train_1 = raw_datasets["train_1"].map(tokenize_function, remove_columns=column_names)
    tokenized_train_2 = raw_datasets["train_2"].map(tokenize_function, remove_columns=column_names)
    tokenized_train_3 = raw_datasets["train_3"].map(tokenize_function, remove_columns=column_names)
    tokenized_eval = raw_datasets["test"].map(tokenize_function, remove_columns=column_names)

    print("Sample Label Check (First 10 tokens):", tokenized_train_1[0]["labels"][:10])

    per_device_train_batch_size = 1    
    per_device_eval_batch_size = 1          
    gradient_accumulation_steps = 1#int(16 /per_device_train_batch_size / WORLD_SIZE)

    training_args = SFTConfig(
        output_dir=output_dir,
        overwrite_output_dir=True,

        # 📊 Dataset configuration - QUAN TRỌNG cho SFT
        dataset_text_field="text",              # ✅ Tên column chứa text trong dataset
        max_seq_length=2048,                    # ✅ Độ dài tối đa của sequence
        packing=True,                           # ✅ Pack nhiều samples vào 1 sequence → tăng hiệu quả
        
        # ⚙️ Batch & Gradient - TĂNG để học ổn định hơn
        per_device_train_batch_size=per_device_train_batch_size,         
        per_device_eval_batch_size=per_device_eval_batch_size,          
        gradient_accumulation_steps=gradient_accumulation_steps,         

        # 🚀 Learning rate & scheduler
        learning_rate=5e-6,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,

        # 🕒 Epoch & Logging
        num_train_epochs=1,                    
        logging_strategy="steps",
        logging_steps=0.05,
        logging_first_step=True,
        logging_dir = f"/workspace/logs/{model_name.split('/')[-1]}",

        # 🧪 Evaluation & Save
        eval_strategy="steps",
        eval_steps=0.3,                        
        save_strategy="steps",
        save_steps=0.6,                        
        save_total_limit=2,                    
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,

        # ⚡ Precision & Optimizer - TẬN DỤNG H100
        fp16=not is_bfloat16_supported(),
        bf16=is_bfloat16_supported(),                             
        tf32=True,                             
        optim="adamw_torch_fused",             
        adam_beta1=0.9,
        adam_beta2=0.95,
        adam_epsilon=1e-8,
        weight_decay=0.1,
        max_grad_norm=1.0,

        # 🚄 Data loading - TỐI ƯU I/O
        dataloader_num_workers=8,              
        dataloader_pin_memory=True,
        dataloader_prefetch_factor=2,          
        
        # 🎯 Advanced optimizations
        ddp_find_unused_parameters=True,      
        gradient_checkpointing=False,
        #gradient_checkpointing_kwargs={"use_reentrant": True}, 
        group_by_length=True,                  
        # length_column_name="input_length",   # ⚠️ Chỉ dùng nếu có column này
        
        # 🧾 Báo cáo & reproducibility
        report_to="none",               
        push_to_hub=False,
        seed=42,
        data_seed=42,
        
        # 🎓 SFT-specific settings
        neftune_noise_alpha=5,              # ✅ NEFTune: thêm noise để tăng khả năng tổng quát (set 5-15 để bật)
    )

    # Setting up logs
    '''gpu_tag = f" {WORLD_SIZE}gpu" if WORLD_SIZE > 0 else "cpu"
    run_name = f"{run_name}-ft-{gpu_tag}"
    print (f"Setting up for run: {run_name}")
    training_args.run_name= run_name
    training_args.logging_dir = f"./logs/{run_name}"'''

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train_1,
        eval_dataset=tokenized_eval,
        tokenizer=tokenizer,
    )
    
    print("Training Phase 1...")
    trainer.train()

    print("Training Phase 2 (Simple + Moderate)...")
    trainer.train_dataset = tokenized_train_2
    trainer.train()
    
    print("Training Phase 3 (Full difficulty)...")
    trainer.train_dataset = tokenized_train_3
    trainer.train()

    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    
    destroy_process_group()

    return output_dir