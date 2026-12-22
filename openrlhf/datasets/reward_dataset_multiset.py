"""
Multi-Set Reward Dataset for Algorithm 3 (Sketch4RLHF-FD, multiple-option active collection)

Supports datasets like Nectar (berkeley-nest/Nectar) where each prompt has K ranked responses.
The Nectar dataset has the following schema:
  - prompt: str
  - answers: list of {text: str, model: str, placement: int}  (placement 1 = best)
  - turns: int
  - num_responses: int
  - source: list[str]
  - good_natured: bool
"""

from typing import Callable, List, Optional

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from .utils import zero_pad_sequences


class RewardDatasetMultiSet(Dataset):
    """
    Dataset for reward model with multiple ranked responses per prompt.

    Each sample returns:
      - prompt_token: tokenized prompt (for reference)
      - K response tokens: tokenized responses sorted by ranking (best to worst)
      - ranking: the permutation indices [best_idx, ..., worst_idx]

    Args:
        dataset: HuggingFace dataset with multi-set preference data
        tokenizer: tokenizer for encoding text
        max_length: maximum token sequence length
        strategy: distributed training strategy
        K: number of responses to keep per prompt (default 7 for Nectar)
        input_template: optional template for formatting prompts
        num_processors: number of processes for parallel data loading
        multiple_of: pad packed sequences to a multiple of this
        prompt_key: key for prompt field in dataset
        answers_key: key for answers list field in dataset
        text_key: key for text field within each answer
        ranking_key: key for ranking/placement field within each answer
    """

    def __init__(
        self,
        dataset,
        tokenizer: Callable,
        max_length: int,
        strategy,
        K: int = 7,
        input_template=None,
        num_processors=1,
        multiple_of=1,
        prompt_key: str = "prompt",
        answers_key: str = "answers",
        text_key: str = "answer",  # Nectar uses "answer" not "text"
        ranking_key: str = "rank",  # Nectar uses "rank" not "placement"
    ) -> None:
        super().__init__()
        self.tokenizer = tokenizer
        self.strategy = strategy
        self.max_length = max_length
        self.K = K
        self.multiple_of = multiple_of
        self.input_template = input_template

        self.prompt_key = prompt_key
        self.answers_key = answers_key
        self.text_key = text_key
        self.ranking_key = ranking_key

        self.apply_chat_template = getattr(strategy.args, "apply_chat_template", False)
        if self.apply_chat_template:
            self.apply_chat_template = tokenizer.apply_chat_template
            tokenizer_chat_template = getattr(strategy.args, "tokenizer_chat_template", None)
            if tokenizer_chat_template:
                tokenizer.chat_template = tokenizer_chat_template

        # Process the dataset
        processed_dataset = dataset.map(
            self.process_data,
            remove_columns=dataset.column_names,
            num_proc=num_processors,
        )
        # Filter out invalid samples
        processed_dataset = processed_dataset.filter(lambda x: x["prompt"] is not None)

        # Store as lists of JSON-serializable data
        self.data = processed_dataset

    def process_data(self, data):
        """Process a single data point: extract prompt and ranked responses."""
        prompt_raw = data[self.prompt_key]
        answers = data[self.answers_key]

        if not answers or len(answers) < 2:
            return {"prompt": None, "responses": None, "ranking": None}

        # Sort answers by placement (1 = best, higher = worse)
        sorted_answers = sorted(answers, key=lambda a: a[self.ranking_key])

        # Take top K responses
        top_k = sorted_answers[:self.K]
        responses = [a[self.text_key] for a in top_k]
        ranking = [a[self.ranking_key] for a in top_k]

        # Format prompt
        if self.apply_chat_template:
            # If the prompt is a list of messages, apply chat template
            if isinstance(prompt_raw, list):
                prompt = self.apply_chat_template(prompt_raw, tokenize=False, add_generation_prompt=True)
            else:
                prompt = prompt_raw
        else:
            prompt = prompt_raw
            if self.input_template:
                prompt = self.input_template.format(prompt)

        return {
            "prompt": prompt,
            "responses": responses,
            "ranking": ranking,
        }

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        sample = self.data[idx]
        prompt = sample["prompt"]
        responses = sample["responses"]
        actual_K = len(responses)

        # Tokenize each response (prompt + response)
        response_tokens = []
        response_masks = []
        for resp in responses:
            full_text = (prompt + resp).rstrip("\n")
            if not full_text.endswith(self.tokenizer.eos_token):
                full_text += " " + self.tokenizer.eos_token
            token = self.tokenizer(
                full_text,
                max_length=self.max_length,
                padding=False,
                truncation=True,
                return_tensors="pt",
                add_special_tokens=False,
            )
            # Ensure EOS token is not truncated
            token["input_ids"][0][-1] = self.tokenizer.eos_token_id
            token["attention_mask"][0][-1] = True
            response_tokens.append(token["input_ids"])   # (1, L_i)
            response_masks.append(token["attention_mask"])  # (1, L_i)

        return response_tokens, response_masks, actual_K

    def collate_fn(self, item_list):
        """
        Collate function for multi-set data.

        Each item is (response_tokens, response_masks, actual_K).
        We pad all responses to the same length and stack them.

        Returns:
            response_ids: (B * K_max, L) tensor of token ids
            response_masks: (B * K_max, L) tensor of attention masks
            seq_lengths: list of actual K per sample in the batch
            batch_K: max K in this batch
        """
        all_ids = []
        all_masks = []
        seq_lengths = []

        for response_tokens, response_masks, actual_K in item_list:
            seq_lengths.append(actual_K)
            for tok, mask in zip(response_tokens, response_masks):
                all_ids.append(tok.squeeze(0))    # (L_i,)
                all_masks.append(mask.squeeze(0))  # (L_i,)

        batch_K = max(seq_lengths)

        # Pad all sequences to the same length
        response_ids = zero_pad_sequences(all_ids, side="left", value=self.tokenizer.pad_token_id)
        response_masks = zero_pad_sequences(all_masks, side="left", value=0)

        return response_ids, response_masks, seq_lengths, batch_K


def nectar_collate_multiset(item_list, tokenizer, max_K=None):
    """
    Specialized collate for Nectar-style multi-set data.

    Returns padded response_ids, masks, and per-sample K values.
    If max_K is set, truncate each sample to at most max_K responses.
    """
    all_ids = []
    all_masks = []
    seq_lengths = []

    for response_tokens, response_masks, actual_K in item_list:
        if max_K is not None:
            actual_K = min(actual_K, max_K)
            response_tokens = response_tokens[:actual_K]
            response_masks = response_masks[:actual_K]
        seq_lengths.append(actual_K)
        for tok, mask in zip(response_tokens, response_masks):
            all_ids.append(tok.squeeze(0))
            all_masks.append(mask.squeeze(0))

    response_ids = zero_pad_sequences(all_ids, side="left", value=tokenizer.pad_token_id)
    response_masks = zero_pad_sequences(all_masks, side="left", value=0)
    return response_ids, response_masks, seq_lengths
