#!/usr/bin/env python
"""
Read the topic model output and transform it to a format suitable for
tensorboard vector (embedding) projection.

The input can be either
  * a parquet file with topic model output (topic_model_output.parquet), or
  * a probabilities.npz file written by bertopic_train.py
    (arrays: ids, topics, probs, topic_labels).

For an npz input the script first builds the same table the older model
folders store as topic_model_output.parquet:
    id, assigned_topic, label, topic_0 ... topic_K, lang
and writes it next to the npz file (or to --parquet_out). Genre labels are
joined by id from the translation CSVs given by --labels.

Examples (run from experiments/scripts):
    # parquet -> tsv (as before)
    python transform_to_tb.py --i ../models/.../topic_model_output.parquet --o_dir ../models/.../
    # npz -> parquet + tsv
    python transform_to_tb.py --i ../models/.../probabilities.npz --o_dir ../models/.../
    # npz -> parquet only
    python transform_to_tb.py --i ../models/.../probabilities.npz
"""
import pandas
import numpy as np
import os
import glob
import argparse

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.normpath(os.path.join(SCRIPT_DIR, "..", ".."))
DEFAULT_LABELS = os.path.join(REPO_ROOT, "translation", "translated", "gemini_4", "*.csv")
PARQUET_NAME = "topic_model_output.parquet"


def lang_mapping():
    """Map item_id -> two-letter language code from data_selection/<lang>_*.csv."""
    lang_dict = {}
    pattern = os.path.join(REPO_ROOT, "data_selection", "*.csv")
    files = sorted(glob.glob(pattern))
    for file in files:
        lang = os.path.basename(file)[:2]
        id_df = pandas.read_csv(file)
        for _, row in id_df.iterrows():
            lang_dict[row['item_id']] = lang
    return lang_dict


def add_lang(df):
    df['lang'] = df['id'].map(lang_mapping(), na_action='ignore')
    df.fillna({'lang': 'et'}, inplace=True)
    return df


def label_mapping(labels_pattern):
    """Map item_id -> label from all CSVs matching the pattern (columns item_id, label)."""
    files = sorted(glob.glob(labels_pattern))
    if not files:
        raise FileNotFoundError(f"No label CSVs match {labels_pattern}")
    frames = [pandas.read_csv(f, usecols=['item_id', 'label'], dtype={'item_id': str}) for f in files]
    labels = pandas.concat(frames).drop_duplicates('item_id')
    return dict(zip(labels['item_id'], labels['label']))


def npz_to_dataframe(npz_path, labels_pattern):
    """Build the topic_model_output table from a probabilities.npz file."""
    data = np.load(npz_path)
    ids = data['ids'].astype(str)
    topics = data['topics']
    probs = data['probs'].astype(np.float32)
    topic_labels = data['topic_labels'].astype(str)

    df = pandas.DataFrame({
        'id': ids,
        # Topic name of the most probable topic, e.g. "16_saint_martin_knife_rich"
        'assigned_topic': topic_labels[topics],
    })
    df['label'] = df['id'].map(label_mapping(labels_pattern))
    missing = int(df['label'].isna().sum())
    if missing:
        print(f"Warning: {missing} ids have no label in {labels_pattern}")

    topic_df = pandas.DataFrame(probs, columns=[f'topic_{i}' for i in range(probs.shape[1])])
    df = pandas.concat([df, topic_df], axis=1)
    return add_lang(df)


def main(args):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--i', required=True,
                        help='Path to the input parquet file with topic model output, or to probabilities.npz.')
    parser.add_argument('--o_dir', help='Directory where the output tsv files will be stored. '
                                        'Optional for npz input (then only the parquet is written).')
    parser.add_argument('--labels', default=DEFAULT_LABELS,
                        help='Glob of CSVs with item_id and label columns, used for npz input '
                             f'(default: {DEFAULT_LABELS}).')
    parser.add_argument('--parquet_out',
                        help=f'Where to write the parquet built from npz input (default: {PARQUET_NAME} next to the npz).')

    args = parser.parse_args(args)

    if args.i.endswith('.npz'):
        df = npz_to_dataframe(args.i, args.labels)
        parquet_out = args.parquet_out or os.path.join(os.path.dirname(args.i), PARQUET_NAME)
        df.to_parquet(parquet_out, index=False)
        print(f"Saved {parquet_out} ({len(df)} rows)")
        if not args.o_dir:
            return
    else:
        if not args.o_dir:
            parser.error('--o_dir is required for parquet input')
        df = pandas.read_parquet(args.i)
        print(f"Read {args.i} ({len(df)} rows)")

        # Add lang label
        df = add_lang(df)
        # Add a original label column if it doesn't exist (for older parquet files)
        if 'label' not in df.columns:
            print(f"Adding label column from {args.labels}")
            df['label'] = df['id'].map(label_mapping(args.labels))
            missing = int(df['label'].isna().sum())
            if missing:
                print(f"Warning: {missing} ids have no label in {args.labels}")
        df.to_parquet(args.i, index=False)  # overwrite parquet with added lang and label

    # We want to store the input file as two tsv files
    os.makedirs(args.o_dir, exist_ok=True)

    # Drop metadata columns and save the topic distributions
    topic_cols = [col for col in df.columns if col.startswith('topic_') and col != 'topic_label']

    # Save
    df.drop(columns=topic_cols).to_csv(os.path.join(args.o_dir, 'metadata.tsv'), sep='\t', index=False)
    print(f"Saved {os.path.join(args.o_dir, 'metadata.tsv')} ({len(df)} rows)")
    # Save the metadata columns separately
    df[topic_cols].to_csv(os.path.join(args.o_dir, 'topics.tsv'), sep='\t', index=False, header=False)
    print(f"Saved {os.path.join(args.o_dir, 'topics.tsv')} ({len(df)} rows)")

if __name__ == '__main__':
    import sys
    main(sys.argv[1:])
