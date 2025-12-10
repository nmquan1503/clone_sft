import os
import torch
import re
import json
from unsloth import FastModel
from transformers import TextStreamer

# Import your local modules
import config
from utils_sql import execute_sql

# --- Configuration ---
# Path to your trained model (e.g., the final GRPO checkpoint)
#MODEL_PATH = "./grpo_model/final" 
MODEL_PATH = "/workspace/model/sql_sft_model/checkpoint-30"

def load_model(model_path):
    print(f"⏳ Loading model from {model_path}...")
    model, tokenizer = FastModel.from_pretrained(
        model_name=model_path,
        max_seq_length=config.MAX_SEQ_LENGTH,
        load_in_4bit=config.LOAD_IN_4BIT,
        full_finetuning=False,
        dtype=torch.bfloat16,
        device_map="balanced",
        attn_implementation="flash_attention_2",
    )
    tokenizer.pad_token = tokenizer.eos_token
    FastModel.for_inference(model)
    print("✅ Model loaded successfully!")
    return model, tokenizer

def extract_sql(response):
    """Extracts the SQL code block from the step-by-step response."""
    # Look for the specific <step5_sql> block first
    pattern = r"<step5_sql>\s*```sql\s*(.*?)\s*```\s*</step5_sql>"
    match = re.search(pattern, response, re.DOTALL | re.IGNORECASE)
    
    if match:
        return match.group(1).strip()
    
    # Fallback: Look for any markdown SQL block
    pattern_fallback = r"```sql\s*(.*?)\s*```"
    match_fallback = re.search(pattern_fallback, response, re.DOTALL | re.IGNORECASE)
    
    if match_fallback:
        return match_fallback.group(1).strip()
        
    return "SELECT 'Error: Could not extract SQL from response';"

def run_inference(model, tokenizer, eval_data):
    """
    Runs the full inference pipeline.
    """
    current_prompt = eval_data[2001]['input_seq']

    print("-" * 60)
    print(f"📝 Question: {current_prompt}")

    system_prompt = current_prompt.split(".\n\nDatabase Engine")[0] + " \nInstructions:" + current_prompt.split("\n\nInstructions:")[1]
    user_prompt = current_prompt.split("question.\n\n")[1].split("\n\nInstructions:")[0]

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt}
    ]

    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True, 
        return_tensors="pt",
    )

    attention_mask = torch.ones_like(inputs)
    #text_streamer = TextStreamer(tokenizer, skip_prompt=True)
    
    with torch.no_grad():
        outputs = model.generate(
            input_ids=inputs,
            attention_mask=attention_mask,
            #streamer=text_streamer,
            max_new_tokens=1024,
            use_cache=True,
            temperature=0.1, # Low temp for deterministic logic during inference
            top_p=0.9,
        )
    
    generated_ids = outputs[0][len(inputs[0]):] 
    decoded_response = tokenizer.decode(generated_ids, skip_special_tokens=True)
    
    generated_sql = decoded_response
    print(f"\n🔑 Extracted SQL:\n{generated_sql}")
    
    '''# 6. Execute (if DB available)
    if db_path and os.path.exists(db_path):
        print("\n🗄️ Executing SQL on Database...")
        success, result = execute_sql(generated_sql, db_path)
        if success:
            print(f"✅ Execution Success. Rows returned: {len(result)}")
            print(f"📊 Top 5 Results: {result[:5]}")
        else:
            print(f"❌ Execution Failed: {result}")'''
            
    return generated_sql

def run_infer(model_path, eval_file_path):
    model, tokenizer = load_model(model_path)

    with open(eval_file_path, 'r', encoding='utf-8') as f:
        eval_data = json.load(f)

    # --- Run ---
    run_inference(
        model=model, 
        tokenizer=tokenizer, 
        eval_data = eval_data,
    )