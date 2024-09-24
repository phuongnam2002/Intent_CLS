import os
import torch

from torch.utils.data import Dataset
from transformers import PreTrainedTokenizer

from utils.utils import logger, LABEL_TO_ID
from utils.io import load_jsonl
from components.dataset.convert_text_to_feeatures import convert_text_to_features


class IntentDataset(Dataset):
    def __init__(
            self, args, tokenizer: PreTrainedTokenizer, mode: str = "train"
    ) -> None:
        super().__init__()

        self.args = args
        # Reading corpus
        file_path = os.path.join(
            self.args.data_dir, mode, "data_v2.jsonl"
        )
        logger.info("LOOKING AT {}".format(file_path))

        self.tokenizer = tokenizer
        self.data = load_jsonl(file_path)

        self.use_vitokenize = True if "vietnamese" in self.args.model_type else False

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, index: int):
        # preprocessing data
        data_point = self.data[index]

        # 1. query
        query = data_point["text"]

        # 2. label
        label = int(LABEL_TO_ID[data_point["label"]])

        input_ids_query, attention_mask_query = convert_text_to_features(
            text=query,
            tokenizer=self.tokenizer,
            max_seq_len=self.args.max_seq_len,
            use_vitokenize=self.use_vitokenize
        )

        return (
            torch.tensor(input_ids_query, dtype=torch.long),
            torch.tensor(attention_mask_query, dtype=torch.long),
            torch.tensor(label, dtype=torch.long)
        )
