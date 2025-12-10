from utils_sql import forward_convert

def format_generation_prompt(item):
    """Formats prompt for GRPO/Generation phase."""
    schema = item.get('schema', '')
    question = item.get('question', '')
    return f"""
    Database Engine:
    SQLite

    Database Schema:
    {schema}

    Question:
    {question}

    Instructions:
    Solve this step-by-step following the agentic process. Use the following format:
    <step1_tables>...</step1_tables>
    <step2_columns>...</step2_columns>
    <step3_joins>...</step3_joins>
    <step4_where>...</step4_where>
    <step5_sql>
    ```sql
    SELECT ...
    ```
    </step5_sql>
    Now solve the problem:
    """

def format_sft_example(item):
    """Formats prompt and target for SFT phase."""
    return {
        "prompt": f"""
        You first thinks about the reasoning process in the mind and then provides the user with the answer.
        Task Overview:
        You are a data science expert... [truncated for brevity, ensure full prompt matches config]
        
        Database Schema:
        {item['schema']}
        
        Question:
        {item['question']}
        
        Let me solve this step by step. 
        <think>
        """,
        "target": forward_convert(item["sql"])
    }