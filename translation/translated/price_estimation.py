import pandas as pd

LANG = ['cs', 'et', 'uk', 'ko', 'nl']
SUFFIX = '_translated.csv'
DIR = 'gemini_4/'
overall_sum = 0
for file in LANG:
    print(f"Processing {file}...")
    try:
        df = pd.read_csv(f"{DIR}{file}{SUFFIX}")
        overall_sum += df['cost'].sum()
    except FileNotFoundError:
        print(f"File {file}{SUFFIX} not found in directory {DIR}. Skipping.")
    
    if file == 'ko':
        # Count how many rows failed
        print('Number of failed KO:', df[df['success'] == 'FAILED'].shape)

print(f"Overall sum of prices: {overall_sum} ")
