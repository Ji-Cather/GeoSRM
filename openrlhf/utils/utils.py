import os

from datasets import interleave_datasets, load_dataset, load_from_disk
from transformers import AutoTokenizer


DEFAULT_PAD_TOKEN = "[PAD]"
DEFAULT_EOS_TOKEN = "</s>"
DEFAULT_BOS_TOKEN = "<s>"
DEFAULT_UNK_TOKEN = "<unk>"


def get_tokenizer(pretrain, model, padding_side="left", strategy=None, use_fast=True):
    tokenizer = AutoTokenizer.from_pretrained(pretrain, trust_remote_code=True, use_fast=use_fast)
    tokenizer.padding_side = padding_side
    # NOTE: When enable vLLM, do not resize_token_embeddings, or the vocab size will mismatch with vLLM.
    # https://github.com/facebookresearch/llama-recipes/pull/196
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
        model.config.pad_token_id = tokenizer.pad_token_id

    return tokenizer


def get_strategy(args):
    from openrlhf.utils.deepspeed import DeepspeedStrategy

    strategy = DeepspeedStrategy(
        seed=getattr(args, "seed", 42),
        max_norm=getattr(args, "max_norm", 1.0),
        micro_train_batch_size=getattr(args, "micro_train_batch_size", 1),
        train_batch_size=getattr(args, "train_batch_size", 128),
        zero_stage=args.zero_stage,
        bf16=getattr(args, "bf16", True),
        args=args,
    )
    return strategy


def blending_datasets(
    datasets,
    probabilities,
    strategy=None,
    seed=42,
    max_count=5000000,
    return_eval=True,
    stopping_strategy="first_exhausted",
    train_split="train",
    eval_split="test",
    sort_by_score_gap=False,
    score_gap_upper=None,
):
    datasets = datasets.split(",")
    probabilities = list(map(float, probabilities.split(",")))
    assert len(probabilities) == len(datasets)

    train_data_list = []
    eval_data_list = []
    for i, dataset in enumerate(datasets):
        dataset = dataset.strip()
        strategy.print(f"dataset: {dataset}")

        data_dir = dataset.split("@")[1].strip() if "@" in dataset else None
        dataset = dataset.split("@")[0].strip()
        dataset_basename = os.path.basename(dataset)

        ext = os.path.splitext(dataset)[-1]
        # local python script
        if ext == ".py" or (
            os.path.isdir(dataset) and os.path.exists(os.path.join(dataset, f"{dataset_basename}.py"))
        ):
            data = load_dataset(dataset, trust_remote_code=True)
            strategy.print(f"loaded {dataset} with python script")
        # local text file
        elif ext in [".json", ".jsonl", ".csv"]:
            ext = ext.lower().strip(".")
            if ext == "jsonl":
                ext = "json"
            data = load_dataset(ext, data_files=dataset)
            strategy.print(f"loaded {dataset} with data_files={dataset}")
        # local dataset directory
        elif os.path.isdir(dataset):
            # Check if it's a save_to_disk format (has dataset_info.json)
            if os.path.exists(os.path.join(dataset, "dataset_info.json")):
                data = load_from_disk(dataset)
                strategy.print(f"loaded {dataset} from disk (save_to_disk format)")
            else:
                # Try loading as a dataset with metadata (README.md + parquet files)
                try:
                    data = load_dataset(dataset)
                    strategy.print(f"loaded {dataset} from files (dataset card format)")
                except Exception as e:
                    # Fallback to load_from_disk
                    strategy.print(f"Failed to load as dataset card, trying load_from_disk: {e}")
                    data = load_from_disk(dataset)
                    strategy.print(f"loaded {dataset} from disk")
        # remote/local folder or common file
        else:
            data = load_dataset(dataset, data_dir=data_dir)
            strategy.print(f"loaded {dataset} from files")

        if train_split and train_split in data:
            train_data = data[train_split]
        else:
            train_data = data

        # Filter by score_gap_upper for train_prefs split
        if score_gap_upper is not None and train_split == "train_prefs" and "score_chosen" in train_data.column_names and "score_rejected" in train_data.column_names:
            strategy.print(f"Before filtering, train_data has {len(train_data)} samples")
            strategy.print(f"Filtering train_data with score_gap <= {score_gap_upper}...")
            train_data = train_data.filter(lambda x: (x["score_chosen"] - x["score_rejected"]) <= score_gap_upper)
            strategy.print(f"After filtering, train_data has {len(train_data)} samples")

        train_data = train_data.select(range(min(max_count, len(train_data))))

        # Sort by score_gap for RL training dataset (train_split == "train_prefs")
        if sort_by_score_gap and train_split == "train_prefs" and "score_chosen" in train_data.column_names and "score_rejected" in train_data.column_names:
            strategy.print(f"Sorting train_data by score_gap (score_chosen - score_rejected)...")
            # Add score_gap column
            train_data = train_data.map(lambda x: {"score_gap": x["score_chosen"] - x["score_rejected"]})
            # Sort by score_gap in descending order (reverse=True)
            
            # Remove the temporary score_gap column
            train_data = train_data.sort("score_gap", reverse=False)
            train_data = train_data.remove_columns("score_gap")
            strategy.print(f"Sorted train_data by score_gap (ascending), keeping columns: {train_data.column_names}")

        train_data_list.append(train_data)

        # print with red:
        strategy.print(f"loaded {dataset} with {len(train_data)} samples")

        if return_eval:
            if eval_split and eval_split in data:
                eval_data = data[eval_split]
                # Filter by score_gap_upper for test_prefs split
                if score_gap_upper is not None and eval_split == "test_prefs" and "score_chosen" in eval_data.column_names and "score_rejected" in eval_data.column_names:
                    strategy.print(f"Before filtering, eval_data has {len(eval_data)} samples")
                    strategy.print(f"Filtering eval_data with score_gap <= {score_gap_upper}...")
                    eval_data = eval_data.filter(lambda x: (x["score_chosen"] - x["score_rejected"]) <= score_gap_upper)
                    strategy.print(f"After filtering, eval_data has {len(eval_data)} samples")
                eval_data = eval_data.select(range(min(max_count, len(eval_data))))
            # train will contains eval? TODO
            else:
                eval_data = train_data.select(range(min(max_count, int(len(train_data) * 0.3))))
            eval_data_list.append(eval_data)

    # merge datasets
    if strategy.is_rank_0():
        print(train_data_list)

    train_dataset = interleave_datasets(
        train_data_list,
        probabilities=probabilities,
        seed=seed,
        stopping_strategy=stopping_strategy,
    )
    if return_eval:
        eval_dataset = interleave_datasets(
            eval_data_list,
            probabilities=probabilities,
            seed=seed,
            stopping_strategy=stopping_strategy,
        )
        return train_dataset, eval_dataset
    else:
        return train_dataset


def blending_online_datasets(
    datasets,
    probabilities,
    strategy=None,
    seed=42,
    max_count=5000000,
    return_eval=True,
    stopping_strategy="first_exhausted",
    train_split="train",
    eval_split="test",
    total_T=10,
    current_t=0,
    t_length=1,
    score_gap_upper=None,
    sort_by_score_gap=False,
):
    datasets = datasets.split(",")
    probabilities = list(map(float, probabilities.split(",")))
    assert len(probabilities) == len(datasets)
    
    train_data_list = []
    eval_data_list = []
    for i, dataset in enumerate(datasets):
        dataset = dataset.strip()
        strategy.print(f"dataset: {dataset}")
        
        data_dir = dataset.split("@")[1].strip() if "@" in dataset else None
        dataset = dataset.split("@")[0].strip()
        dataset_basename = os.path.basename(dataset)
        
        ext = os.path.splitext(dataset)[-1]
        # local python script
        if ext == ".py" or (
            os.path.isdir(dataset) and os.path.exists(os.path.join(dataset, f"{dataset_basename}.py"))
        ):
            data = load_dataset(dataset, trust_remote_code=True)
            strategy.print(f"loaded {dataset} with python script")
        # local text file
        elif ext in [".json", ".jsonl", ".csv"]:
            ext = ext.lower().strip(".")
            if ext == "jsonl":
                ext = "json"
            data = load_dataset(ext, data_files=dataset)
            strategy.print(f"loaded {dataset} with data_files={dataset}")
        # local dataset saved with `datasets.Dataset.save_to_disk`
        elif os.path.isdir(dataset):
            data = load_from_disk(dataset)
            strategy.print(f"loaded {dataset} from disk")
        # remote/local folder or common file
        else:
            data = load_dataset(dataset, data_dir=data_dir)
            strategy.print(f"loaded {dataset} from files")
        
        if train_split and train_split in data:
            train_data = data[train_split]
        else:
            train_data = data

        # Filter by score_gap_upper for train_prefs split
        if score_gap_upper is not None and train_split == "train_prefs" and "score_chosen" in train_data.column_names and "score_rejected" in train_data.column_names:
            strategy.print(f"Filtering train_data with score_gap <= {score_gap_upper}...")
            train_data = train_data.filter(lambda x: (x["score_chosen"] - x["score_rejected"]) <= score_gap_upper)
            strategy.print(f"After filtering, train_data has {len(train_data)} samples")

        # Sort by score_gap for RL training dataset (train_split == "train_prefs")
        if sort_by_score_gap and train_split == "train_prefs" and "score_chosen" in train_data.column_names and "score_rejected" in train_data.column_names:
            strategy.print(f"Sorting train_data by score_gap (score_chosen - score_rejected)...")
            # Add score_gap column
            train_data = train_data.map(lambda x: {"score_gap": x["score_chosen"] - x["score_rejected"]})
            # Sort by score_gap in ascending order
            train_data = train_data.sort("score_gap", reverse=False)
            train_data = train_data.remove_columns("score_gap")
            strategy.print(f"Sorted train_data by score_gap (ascending), keeping columns: {train_data.column_names}")

        train_data = train_data.select(range(min(max_count, len(train_data))))
        # print with red:
        strategy.print(f"loaded {dataset} with {len(train_data)} samples")
        
        if total_T > 1:
            # online stage: only use part of the data
            len_per_t = max(1, len(train_data) // total_T)  # ensure at least 1 sample per time step
            # If dataset is smaller than total_T, use all data for current_t=0
            if len(train_data) < total_T:
                if current_t == 0:
                    train_data = train_data.select(range(len(train_data)))
                else:
                    train_data = train_data.select(range(0, 0))  # empty for other time steps
            else:
                train_data = train_data.select(range(current_t * len_per_t, (current_t + t_length) * len_per_t))
        
        # print length:
        strategy.print(f"AFTER SELECTING: loaded {dataset} with {len(train_data)} samples")
        
        train_data_list.append(train_data)

        if return_eval:
            if eval_split and eval_split in data:
                eval_data = data[eval_split]
                # Filter by score_gap_upper for test_prefs split
                if score_gap_upper is not None and eval_split == "test_prefs" and "score_chosen" in eval_data.column_names and "score_rejected" in eval_data.column_names:
                    strategy.print(f"Filtering eval_data with score_gap <= {score_gap_upper}...")
                    eval_data = eval_data.filter(lambda x: (x["score_chosen"] - x["score_rejected"]) <= score_gap_upper)
                    strategy.print(f"After filtering, eval_data has {len(eval_data)} samples")
                eval_data = eval_data.select(range(min(max_count, len(eval_data))))
            # train will contains eval? TODO
            else:
                eval_data = train_data.select(range(min(max_count, int(len(train_data) * 0.3))))
            eval_data_list.append(eval_data)

    # merge datasets
    if strategy.is_rank_0():
        print(train_data_list)

    train_dataset = interleave_datasets(
        train_data_list,
        probabilities=probabilities,
        seed=seed,
        stopping_strategy=stopping_strategy,
    )
    if return_eval:
        eval_dataset = interleave_datasets(
            eval_data_list,
            probabilities=probabilities,
            seed=seed,
            stopping_strategy=stopping_strategy,
        )
        return train_dataset, eval_dataset
    else:
        return train_dataset


def convert_token_to_id(token, tokenizer):
    if isinstance(token, str):
        token = tokenizer.encode(token, add_special_tokens=False)
        assert len(token) == 1
        return token[0]
    else:
        raise ValueError("token should be int or str")
