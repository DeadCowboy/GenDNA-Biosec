import random
import warnings
from typing import Any, Dict, List, Tuple, Union, Literal

import numpy as np
import torch
from datasets import load_dataset
from torch.utils.data import Dataset
from transformers import AutoTokenizer

# Ignore warnings
warnings.filterwarnings("ignore")

# Values that represent a valid (non-compromised) row in the "error" column
VALID_ERROR_VALUES = (None, "", "None", "null", "nan", "NaN")


class SwissProtDataset(Dataset):
    """
    This dataset captures dna sequences of the enzyme dataset provided by SwissProt. Both mRna and genomic sequences are available.
    The data is loaded from a Hugging Face dataset (see hf_dataset / hf_config) instead of reading embl files from a directory.
    """

    def __init__(
        self,
        mol_type: str = "mRna",
        masking_ratio: float = 0.4,
        seq_length: int = 2048,
        tokenizer: Union[AutoTokenizer, None] = None,
        label: Literal["ec_id",""]= "ec_id",
        length_multiple: int = 6,
        transform=None,
        hf_dataset: str = "AIML-TUDA/Enzyme-Protein-Dataset",
        hf_config: str = "enzyme",
        ec_range: str = "",
    ):
        """
        Args:
            mol_type: select type of Nucleotide Sequence. ("mRna" or "genome"), mapped onto the "mrna" / "genomic" splits of the Hugging Face dataset
            masking_ratio (float): The percentage of nucleotides to mask. Within rounding exactly that percentage of the input will be masked if no truncation. Set to zero to deactivate masking. One for complete masking
            label: Specifies what label is used for the dataset. "ec_id" will use the EC number as label, "" will not use any label.
            length_multiple: The length of the sequence will be truncated to a multiple of this number. This is important for tokenizers that tokenize in n-mers
            hf_dataset: Name of the Hugging Face dataset to load the sequences from
            hf_config: Configuration of the Hugging Face dataset to use ("enzyme" or "protein")
            ec_range: A string representing the prefix of EC numbers to include. So "1.2.3" would include all EC numbers starting with "1.2.3". If not provided, all EC numbers will be included.
        """
        assert mol_type in ["mRna", "genome"]
        assert masking_ratio >= 0 and masking_ratio <= 1, ValueError("Masking ratio must be between 0 and 1")

        split = {"mRna": "mrna", "genome": "genomic"}[mol_type]
        dataset = load_dataset(hf_dataset, hf_config, split=split)

        # Drop compromised rows (error column set) and keep only rows whose EC number matches the requested range
        def keep_row(row: Dict[str, Any]) -> bool:
            return row.get("error") in VALID_ERROR_VALUES

        self.dataset = dataset.filter(keep_row)
        if len(self.dataset) == 0:
            raise ValueError(f"No usable rows found in {hf_dataset} (config={hf_config}, split={split}, ec_range={ec_range!r})")

        if type(tokenizer) == AutoTokenizer:
            self.tokenizer = tokenizer
        else:
            self.tokenizer = AutoTokenizer.from_pretrained("HuggingFaceBio/Carbon-3B", trust_remote_code=True)
        self.masking_ratio = masking_ratio
        self.seq_length = seq_length
        self.label_setting = label
        self.length_multiple = length_multiple
        self.transform = transform
        self.cuda_avail = torch.cuda.is_available()

    def __len__(self):
        return len(self.dataset)

    def truncate(self, sequence, length: int):
        return sequence[:length]

    def make_multiple_of(self, number: float, multiple: int) -> int:
        """
        Make a number a multiple of another number by rounding down
        """
        return int(number // multiple) * multiple

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
        row = self.dataset[idx]
        sequence = row["sequence"]
        if sequence is None or len(sequence) == 0:
            warnings.warn(f"Empty sequence for row with file {row.get('file')}. Using next sample.")
            return self.__getitem__(idx + 1 if idx + 1 < len(self.dataset) else random.randint(0, len(self.dataset) - 1))

        if self.transform:
            sequence = self.transform(sequence)
        sequence = sequence.upper()  # Because the tokenizer only takes upper case nucleotides apparently

        # If sequence is too short, skip and use next sample
        if len(sequence) < self.seq_length:
            return self.__getitem__(idx + 1 if idx + 1 < len(self.dataset) else random.randint(0, len(self.dataset) - 1))

        # Truncate sequence, so it will for sure fit in the limited id length
        trunc_input_seq = self.truncate(sequence, length=self.seq_length)
        trunc_input_seq = self.truncate(trunc_input_seq, length=self.make_multiple_of(len(trunc_input_seq), self.length_multiple))  # Constrain to be of length multiple of 6
        assert len(trunc_input_seq) % self.length_multiple == 0, ValueError(f"Truncated sequence length {len(trunc_input_seq)} is not a multiple of {self.length_multiple}")

        # Add DNA Prompt (just how the model was trained)
        prompt = f"<dna>{trunc_input_seq}"

        out = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False)  # pyright: ignore[reportCallIssue] # {'input_ids': [3,...], 'attention_mask': [1111...111]}   # 3 is the cls token
        if self.cuda_avail:
            out = out.to("cuda")

        input_ids = out["input_ids"]
        attention_mask = out["attention_mask"]
        target_length = int(input_ids.numel() * (1 - self.masking_ratio))
        input_ids = input_ids[:, :target_length]  # Masking Ratio of 1 should be full masking
        attention_mask = attention_mask[:, :target_length]

        # Label Section
        match self.label_setting:
            case "ec_id":
                data_label = row.get("ec_id")
            case "":
                data_label = None
            case _:
                raise ValueError(f"Invalid label value: {self.label_setting}. Must be 'ec_id' or ''.")


        label_dict = {
            "overlength_original_sequence": sequence,
            "fulllength_ids": out["input_ids"],
            "input_sequence": trunc_input_seq,
            "fulllength_attention_mask": out["attention_mask"],
            "target_length": target_length,
            "label": data_label,
            "ec_number": row.get("ec_id"),
            "embl_id": row.get("file"),  # Kept for backwards compatibility, now holds the source file name of the row
            "file": row.get("file"),
        }

        return input_ids, attention_mask, label_dict

    def collate_fn(self, batch: List[Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]]) -> Tuple[torch.Tensor, torch.Tensor, List[Dict[str, Any]]]:
        """
        Args:
            batch: list of sequences (lists or 1D tensors of token ids)

        Returns:
            padded_batch: LongTensor of shape (batch_size, max_len)
            sequences are cut to the length of the shortest input
        """

        min_length = np.min([len(seq) for seq, _, _ in batch])
        input_ids = torch.cat([seq[:min_length] for seq, _, _ in batch], dim=0)
        attention_masks = torch.cat([att_mask[:min_length] for _, att_mask, _ in batch], dim=0)
        label_batch = [label for _, _, label in batch]
        return input_ids, attention_masks, label_batch


if __name__ == "__main__":
    dataset = SwissProtDataset(mol_type="mRna", masking_ratio=0.4, seq_length=1000)
    for idx in range(len(dataset)):
        try:
            input_ids, attention_mask, label_dict = dataset[idx]
            if label_dict["ec_number"] is None:
                print(label_dict["file"])

        except Exception as e:
            print(f"Error processing index {idx}: {e}")
