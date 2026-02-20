import aiohttp
import asyncio
import pandas as pd
import time
import os
from dotenv import load_dotenv

load_dotenv()
API_KEY = os.getenv("OPENROUTER_API_KEY")
URL = "https://openrouter.ai/api/v1/chat/completions"

HEADERS = {
    "Authorization": f"Bearer {API_KEY}",
    "Content-Type": "application/json"
}

# Define models and their safe concurrency levels (adjustable)
MODEL_CONFIG = {
    "openai/gpt-5.2": 3,
    # "openai/gpt-oss-120b": 3,
    # "google/gemini-2.5-pro": 3,
    # "meta-llama/llama-3.3-70b-instruct": 3,
    # "qwen/qwen3-max-thinking": 3,
    # "anthropic/claude-haiku-4.5": 3,
    ## "deepseek/deepseek-v3.2-speciale": 3,
    # "x-ai/grok-4.1-fast": 3
}

async def classify_comment(session, comment, model, dataset_type, row_id, true_label):
    payload = { 
        "model": model,

        "messages": [
            {"role": "system", "content": "You are a sentiment classifier. Output only 0, 1, or 2."},
            {"role": "user", "content": f"Classify the sentiment of this Nepali comment:\n\n{comment}\n\nLabels:\n0 - Neutral\n1 - Positive\n2 - Negative\n\nAnswer with only the number."}
        ]
    }
    try:
        async with session.post(URL, headers=HEADERS, json=payload) as resp:
            if resp.status == 200:
                data = await resp.json()
                output = data["choices"][0]["message"]["content"].strip()
                return {
                    "row_id": row_id,
                    "dataset_type": dataset_type,
                    "model_name": model,
                    "comment": comment,
                    "true_label": true_label,
                    "predicted_label": output,
                    # "timestamp": time.time()
                }
            else:
                return {
                    "row_id": row_id,
                    "dataset_type": dataset_type,
                    "model_name": model,
                    "comment": comment,
                    "true_label": true_label,
                    "predicted_label": None,
                    "timestamp": time.time(),
                    "error": f"{resp.status}: {await resp.text()}"
                }
    except Exception as e:
        return {
            "row_id": row_id,
            "dataset_type": dataset_type,
            "model_name": model,
            "comment": comment,
            "true_label": true_label,
            "predicted_label": None,
            "timestamp": time.time(),
            "error": str(e)
        }


async def process_dataset_per_model(file_path, dataset_type):
    df = pd.read_csv(file_path, encoding="utf-8")
    async with aiohttp.ClientSession() as session:
        for model, batch_size in MODEL_CONFIG.items():
            results = []
            tasks = []
            for idx, row in df.iterrows():
                if dataset_type == "romanized":
                    comment = row["English"]
                    true_label = row["label"]
                elif dataset_type == "devanagari":
                    comment = row["Devnagari"]
                    true_label = row["label"]
                tasks.append(classify_comment(session, comment, model, dataset_type, idx, true_label))
                if len(tasks) >= batch_size:
                    batch_results = await asyncio.gather(*tasks)
                    results.extend(batch_results)
                    tasks = []
            if tasks:
                batch_results = await asyncio.gather(*tasks)
                results.extend(batch_results)
            # Save results for this model (only essential columns)
            out_df = pd.DataFrame(results)
            
            # comment for testing phase as error and timestamp can be needed but for production phase remove the comment #
            # essential_cols = [
            #     "row_id",
            #     "dataset_type",
            #     "model_name",
            #     "comment",
            #     "true_label",
            #     "predicted_label"
            # ]
            # # Only keep columns that exist in the DataFrame
            # out_df = out_df[[col for col in essential_cols if col in out_df.columns]]

            out_df.to_csv(f"output_data/{dataset_type}_{model.replace('/', '_')}_results.csv", index=False, encoding="utf-8")


async def main():
    await process_dataset_per_model("input_data/romanized test - Sheet1.csv", "romanized")
    # await process_dataset_per_model("input_data/Devnagari test - Sheet1.csv", "devanagari")

if __name__ == "__main__":
    asyncio.run(main())