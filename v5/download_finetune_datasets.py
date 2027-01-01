"""
WilburtGPT -- Fine-Tuning Dataset Downloader
Downloads all clean fine-tuning datasets:
    - Alpaca       (~52K examples)
    - Dolly        (~15K examples)
    - OpenAssistant (~84K examples)
    - ShareGPT     (~90K examples)
    - GSM8K        (~8.5K examples)

Intentionally excluded (contaminated):
    - StepFun      (HTML tags, multilingual noise)
    - LMSYS-Chat   (HTML tags, multilingual noise)

Usage:
    python download_finetune_datasets.py

Output: one JSON file per dataset in the same directory
"""

import os
import json
import requests

_dir = os.path.dirname(os.path.abspath(__file__))

try:
    from datasets import load_dataset
except ImportError:
    print("Installing datasets library...")
    os.system("pip install datasets -q")
    from datasets import load_dataset

# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------
def save_json(data, path, name):
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    size_mb = os.path.getsize(path) / 1e6
    print(f"  Saved {len(data):,} examples to {path} ({size_mb:.1f}MB)")

# ---------------------------------------------------------------------------
# 1. Alpaca -- Stanford instruction following dataset
# ---------------------------------------------------------------------------
print("=" * 60)
print("Downloading Alpaca...")
print("=" * 60)

alpaca_path = os.path.join(_dir, 'alpaca_data.json')

if os.path.exists(alpaca_path):
    print(f"  Already exists, skipping.")
else:
    try:
        # Use the cleaned version -- fixes bad examples from original
        ds = load_dataset("yahma/alpaca-cleaned", split="train")
        data = []
        for ex in ds:
            if ex.get('output', '').strip():
                data.append({
                    'instruction': ex.get('instruction', '').strip(),
                    'input':       ex.get('input', '').strip(),
                    'output':      ex.get('output', '').strip(),
                })
        save_json(data, alpaca_path, "Alpaca")
    except Exception as e:
        print(f"  Alpaca (cleaned) failed: {e}, trying original...")
        try:
            url  = "https://raw.githubusercontent.com/tatsu-lab/stanford_alpaca/main/alpaca_data.json"
            resp = requests.get(url, timeout=30)
            data = resp.json()
            save_json(data, alpaca_path, "Alpaca")
        except Exception as e2:
            print(f"  Alpaca failed entirely: {e2}")

# ---------------------------------------------------------------------------
# 2. Dolly -- Databricks high quality instruction dataset
# ---------------------------------------------------------------------------
print("\n" + "=" * 60)
print("Downloading Dolly...")
print("=" * 60)

dolly_path = os.path.join(_dir, 'dolly_data.json')

if os.path.exists(dolly_path):
    print(f"  Already exists, skipping.")
else:
    try:
        ds   = load_dataset("databricks/databricks-dolly-15k", split="train")
        data = []
        for ex in ds:
            instruction = ex.get('instruction', '').strip()
            context     = ex.get('context', '').strip()
            response    = ex.get('response', '').strip()
            if instruction and response:
                data.append({
                    'instruction': instruction,
                    'input':       context,
                    'output':      response,
                })
        save_json(data, dolly_path, "Dolly")
    except Exception as e:
        print(f"  Dolly failed: {e}")

# ---------------------------------------------------------------------------
# 3. OpenAssistant -- multi-turn human feedback conversations
# ---------------------------------------------------------------------------
print("\n" + "=" * 60)
print("Downloading OpenAssistant...")
print("=" * 60)

oasst_path = os.path.join(_dir, 'oasst_data.json')

if os.path.exists(oasst_path):
    print(f"  Already exists, skipping.")
else:
    try:
        ds   = load_dataset("OpenAssistant/oasst1", split="train")
        data = []

        # Build a lookup by message_id
        messages = {ex['message_id']: ex for ex in ds}

        for ex in ds:
            # Only process assistant replies to human messages
            if ex['role'] != 'assistant':
                continue
            if ex['lang'] != 'en':
                continue

            parent_id = ex.get('parent_id')
            if not parent_id or parent_id not in messages:
                continue

            parent = messages[parent_id]
            if parent['role'] != 'prompter':
                continue
            if parent.get('lang') != 'en':
                continue

            instruction = parent['text'].strip()
            response    = ex['text'].strip()

            if instruction and response and len(response) > 20:
                data.append({
                    'instruction': instruction,
                    'input':       '',
                    'output':      response,
                })

        save_json(data, oasst_path, "OpenAssistant")
    except Exception as e:
        print(f"  OpenAssistant failed: {e}")

# ---------------------------------------------------------------------------
# 4. ShareGPT -- real ChatGPT conversations, good diversity
# ---------------------------------------------------------------------------
print("\n" + "=" * 60)
print("Downloading ShareGPT...")
print("=" * 60)

sharegpt_path = os.path.join(_dir, 'sharegpt_data.json')

if os.path.exists(sharegpt_path):
    print(f"  Already exists, skipping.")
else:
    try:
        ds   = load_dataset("anon8231489123/ShareGPT_Vicuna_unfiltered",
                            data_files="ShareGPT_V3_unfiltered_cleaned_split.json",
                            split="train")
        data = []
        for ex in ds:
            convs = ex.get('conversations', [])
            # Extract human/assistant pairs
            for j in range(len(convs) - 1):
                if convs[j].get('from') == 'human' and convs[j+1].get('from') == 'gpt':
                    instruction = convs[j].get('value', '').strip()
                    response    = convs[j+1].get('value', '').strip()

                    if not instruction or not response:
                        continue
                    if len(response) < 20:
                        continue

                    # Skip non-English (basic check)
                    non_ascii = sum(1 for c in instruction if ord(c) > 127)
                    if non_ascii / max(len(instruction), 1) > 0.2:
                        continue

                    data.append({
                        'instruction': instruction,
                        'input':       '',
                        'output':      response,
                    })

        save_json(data, sharegpt_path, "ShareGPT")
    except Exception as e:
        print(f"  ShareGPT failed: {e}")
        # Try alternative source
        try:
            print("  Trying alternative ShareGPT source...")
            ds   = load_dataset("Aeala/ShareGPT_Vicuna_unfiltered", split="train")
            data = []
            for ex in ds:
                convs = ex.get('conversations', [])
                for j in range(len(convs) - 1):
                    if convs[j].get('from') == 'human' and convs[j+1].get('from') == 'gpt':
                        instruction = convs[j].get('value', '').strip()
                        response    = convs[j+1].get('value', '').strip()
                        if instruction and response and len(response) > 20:
                            non_ascii = sum(1 for c in instruction if ord(c) > 127)
                            if non_ascii / max(len(instruction), 1) <= 0.2:
                                data.append({
                                    'instruction': instruction,
                                    'input':       '',
                                    'output':      response,
                                })
            save_json(data, sharegpt_path, "ShareGPT")
        except Exception as e2:
            print(f"  ShareGPT alternative also failed: {e2}")

# ---------------------------------------------------------------------------
# 5. GSM8K -- grade school math, improves reasoning
# ---------------------------------------------------------------------------
print("\n" + "=" * 60)
print("Downloading GSM8K...")
print("=" * 60)

gsm8k_path = os.path.join(_dir, 'gsm8k_data.json')

if os.path.exists(gsm8k_path):
    print(f"  Already exists, skipping.")
else:
    try:
        ds_train = load_dataset("gsm8k", "main", split="train")
        ds_test  = load_dataset("gsm8k", "main", split="test")
        data     = []

        for ex in list(ds_train) + list(ds_test):
            question = ex.get('question', '').strip()
            answer   = ex.get('answer', '').strip()
            if question and answer:
                data.append({
                    'instruction': question,
                    'input':       '',
                    'output':      answer,
                })

        save_json(data, gsm8k_path, "GSM8K")
    except Exception as e:
        print(f"  GSM8K failed: {e}")

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
print("\n" + "=" * 60)
print("Download complete! Summary:")
print("=" * 60)

datasets = [
    ('alpaca_data.json',   'Alpaca'),
    ('dolly_data.json',    'Dolly'),
    ('oasst_data.json',    'OpenAssistant'),
    ('sharegpt_data.json', 'ShareGPT'),
    ('gsm8k_data.json',    'GSM8K'),
]

total_examples = 0
for filename, name in datasets:
    path = os.path.join(_dir, filename)
    if os.path.exists(path):
        with open(path) as f:
            count = len(json.load(f))
        size_mb = os.path.getsize(path) / 1e6
        print(f"  ✓ {name:<20} {count:>8,} examples  ({size_mb:.1f}MB)")
        total_examples += count
    else:
        print(f"  ✗ {name:<20} MISSING -- check errors above")

print(f"\n  Total fine-tuning examples: {total_examples:,}")
print(f"\nAll done! Ready for fine-tuning.")
