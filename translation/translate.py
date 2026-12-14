#!/usr/bin/env python3
"""
Translation script that uses given model via OpenRouter API to translate song lyrics loaded from CSV data.

This script:
- Loads data from a CSV file
- Extracts a specified column for translation
- Calls given model with a customizable prompt
- Writes output CSV with original row data plus translations, timing, cost, and metadata

- load max_items items from the src file
- extract the correct column (as specified by the field_name)
- for each item, prepare the prompt by replacing the placeholders
- send the prompt to the API
- measure the time of the API call
- for the call, use Zero Data Retention and deny data collection
- from the response, extract the translation and the cost of the call (in response_json.get('usage', {}).get('cost',
  ''))
- to the output file (in the same format as the input file), write the full input row (including all fields, not only the text for translation), exact
  timedate, the translation, cost, exact prompt used, model used, src lang, tgt lang, time (it took to translate it), and success flag
- handle all exceptions, especially if the API call fails in some way (if it fails, put FAILED to the success flag
  column, otherwise put there SUCCESS)


HOW TO RUN:
You need to set an environment variable with your OpenRouter API key:
nano ~/.bashrc
add line:
export OPENROUTER_API_KEY="your_api_key_here"
source ~/.bashrc

Simple example usage:
./venv/bin/python3 translate.py --max_items -1 --src_lang Spanish --input_file data/ifolk_spanish_merged.csv --output_file translated/ifolk_spanish_translated.csv

Example usage:
    ./venv/bin/python translate.py \
        --input_file data/homolka_praha.csv \
        --output_file translated/homolka_praha.csv \
        --max_items 100 \
        --field_name "text" \
        --csv_separator "," \
        --prompt_file prompt.txt \
        --src_lang "Czech" \
        --tgt_lang "English" \
        --api_key_env_variable OPENROUTER_API_KEY \
        --model "openai/gpt-4.1-mini"

    cat prompt.txt:
    Translate the following text from <SRC_LANG> to <TGT_LANG>:
    <TEXT>
"""

import argparse
import csv
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import requests


def load_prompt(prompt_file):
    """Load the prompt template from a file."""
    try:
        with open(prompt_file, 'r', encoding='utf-8') as f:
            return f.read().strip()
    except FileNotFoundError:
        print(f"Error: Prompt file '{prompt_file}' not found", file=sys.stderr)
        sys.exit(1)


def prepare_prompt(template, text, src_lang, tgt_lang):
    """Replace placeholders in the prompt template."""
    prompt = template.replace('<TEXT>', text)
    prompt = prompt.replace('<SRC_LANG>', src_lang)
    prompt = prompt.replace('<TGT_LANG>', tgt_lang)
    return prompt


def translate_item(text, args, prompt_template):
    """
    Call the API to translate a single item.

    Returns:
        tuple: (translation, cost, success_flag, error_message, api_call_time)
    """
    api_key = os.getenv(args.api_key_env_variable)
    if not api_key:
        return None, None, False, f"API key environment variable '{args.api_key_env_variable}' not set", None

    prompt = prepare_prompt(prompt_template, text, args.src_lang, args.tgt_lang)

    try:
        start_time = time.time()

        response = requests.post(
            url=args.url,
            headers={
                "Authorization": f"Bearer {api_key}",
            },
            json={
                "model": args.model,
                "messages": [
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                "provider": {
                    "require_parameters": True,
                    "zdr": True, # Zero Data Retention: a provider will not store your data for any period of time.
                    "data_collection": "deny", # Control whether to use providers that may store data.
                    "only": ["azure"],
                    "allow_fallbacks": False
                    }
            },
            timeout=60
        )

        elapsed_time = time.time() - start_time

        # Check for HTTP errors
        if response.status_code != 200:
            error_msg = f"HTTP {response.status_code}: {response.text[:200]}"
            return None, None, False, error_msg, elapsed_time

        response_json = response.json()

        # Extract translation from response
        try:
            translation = response_json['choices'][0]['message']['content'].strip()
        except (KeyError, IndexError) as e:
            return None, None, False, f"Could not extract translation from response: {str(e)}", elapsed_time

        # Extract cost
        cost = response_json.get('usage', {}).get('cost', '')

        return translation, cost, True, None, elapsed_time

    except requests.exceptions.RequestException as e:
        return None, None, False, f"Request error: {str(e)}", None
    except json.JSONDecodeError as e:
        return None, None, False, f"JSON decode error: {str(e)}", None
    except Exception as e:
        return None, None, False, f"Unexpected error: {str(e)}", None


def main():
    parser = argparse.ArgumentParser(
        description='Translate CSV data using GPT-4o-mini via OpenRouter API'
    )

    parser.add_argument(
        '--input_file',
        default='data/homolka_praha.csv',
        help='Path to the input CSV file'
    )
    parser.add_argument(
        '--output_file',
        default='translated/homolka_praha.csv',
        help='Path to write the translated output CSV file'
    )
    parser.add_argument(
        '--max_items',
        type=int,
        default=-1,
        help='Maximum number of items to translate (-1 for all)'
    )
    parser.add_argument(
        '--field_name',
        default='lyrics',
        help='Name of the CSV column to translate'
    )
    parser.add_argument(
        '--csv_separator',
        default=',',
        help='CSV separator character (e.g., "," or "\\t")'
    )
    parser.add_argument(
        '--prompt_file',
        default='prompt.txt',
        help='Path to file containing the prompt template'
    )
    parser.add_argument(
        '--src_lang',
        default='Czech',
        help='Source language name'
    )
    parser.add_argument(
        '--tgt_lang',
        default='English',
        help='Target language name'
    )
    parser.add_argument(
        '--api_key_env_variable',
        default='OPENROUTER_API_KEY',
        help='Name of environment variable containing API key'
    )
    parser.add_argument(
        '--url',
        default='https://openrouter.ai/api/v1/chat/completions',
        help='API endpoint URL'
    )
    parser.add_argument(
        '--model',
        help='Model name to use for translation, see https://openrouter.ai/models for exact names'
    )

    args = parser.parse_args()

    # Validate input file
    if not os.path.isfile(args.input_file):
        print(f"Error: Input file '{args.input_file}' not found", file=sys.stderr)
        sys.exit(1)

    # Create output directory if needed
    output_dir = os.path.dirname(args.output_file)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)

    # Load prompt template
    prompt_template = load_prompt(args.prompt_file)

    # Read input CSV
    print(f"Loading data from '{args.input_file}'...", file=sys.stderr)

    input_rows = []
    with open(args.input_file, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f, delimiter=args.csv_separator)
        if reader.fieldnames is None or args.field_name not in reader.fieldnames:
            print(
                f"Error: Field '{args.field_name}' not found in CSV columns: {reader.fieldnames}",
                file=sys.stderr
            )
            sys.exit(1)

        for row in reader:
            input_rows.append(row)
            if args.max_items > 0 and len(input_rows) >= args.max_items:
                break

    print(f"Loaded {len(input_rows)} items for translation", file=sys.stderr)

    # Prepare output fieldnames
    original_fieldnames = list(input_rows[0].keys()) if input_rows else []
    output_fieldnames = (
        original_fieldnames + [
            'translation',
            'timestamp',
            'api_call_time_seconds',
            'cost',
            'prompt_used',
            'model_used',
            'src_lang',
            'tgt_lang',
            'success'
        ]
    )

    # Translate and write output
    print(f"Starting translation of {len(input_rows)} items...", file=sys.stderr)

    with open(args.output_file, 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=output_fieldnames, delimiter=args.csv_separator)
        writer.writeheader()

        for idx, row in enumerate(input_rows, 1):
            text_to_translate = row[args.field_name]

            print(f"Text to translate: {text_to_translate[:50]}...", file=sys.stderr)
            print(f"Translating item {idx}/{len(input_rows)}...", file=sys.stderr)

            translation, cost, success, error_msg, api_call_time = translate_item(text_to_translate, args, prompt_template)

            print(f"Translation result: {translation[:50] if translation else 'N/A'}", file=sys.stderr)

            # Prepare prompt for logging (without replacing actual text for brevity)
            prompt_used = prepare_prompt(prompt_template, text_to_translate, args.src_lang, args.tgt_lang)

            # Create output row
            output_row = row.copy()
            output_row['timestamp'] = datetime.now().isoformat()
            output_row['api_call_time_seconds'] = f"{api_call_time:.2f}" if api_call_time is not None else ''
            output_row['translation'] = translation or ''
            output_row['cost'] = cost or ''
            output_row['prompt_used'] = prompt_used
            output_row['model_used'] = args.model
            output_row['src_lang'] = args.src_lang
            output_row['tgt_lang'] = args.tgt_lang
            output_row['success'] = 'SUCCESS' if success else 'FAILED'

            writer.writerow(output_row)

            if success:
                print(" [SUCCESS]", file=sys.stderr)
            else:
                print(f" [FAILED: {error_msg}]", file=sys.stderr)

    print(f"Translation complete. Results written to '{args.output_file}'", file=sys.stderr)


if __name__ == '__main__':
    main()