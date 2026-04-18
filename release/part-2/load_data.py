import os, random, re, string
from collections import Counter
from tqdm import tqdm
import pickle

from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence

import nltk
nltk.download('punkt')
from transformers import T5TokenizerFast
import torch

PAD_IDX = 0
TOKENIZER = T5TokenizerFast.from_pretrained("google-t5/t5-small")

NL_PROMPT_PREFIX = "translate to SQL: "

# Hard cap on tokenized SQL length for training examples. Examples whose gold SQL
# tokenizes to more than this are dropped from the training set only (dev/test
# are kept intact so evaluation still reflects the real distribution).
MAX_TRAIN_SQL_TOKENS = 512

# Common SQL keywords (SQLite-oriented); matched case-insensitively outside string literals.
_SQL_KEYWORDS = frozenset(
    {
        "SELECT",
        "FROM",
        "WHERE",
        "AND",
        "OR",
        "NOT",
        "IN",
        "LIKE",
        "BETWEEN",
        "IS",
        "NULL",
        "DISTINCT",
        "JOIN",
        "INNER",
        "LEFT",
        "RIGHT",
        "OUTER",
        "ON",
        "AS",
        "GROUP",
        "BY",
        "ORDER",
        "HAVING",
        "LIMIT",
        "OFFSET",
        "UNION",
        "ALL",
        "EXCEPT",
        "INTERSECT",
        "WITH",
        "CASE",
        "WHEN",
        "THEN",
        "ELSE",
        "END",
        "CAST",
        "EXISTS",
        "ASC",
        "DESC",
        "COUNT",
        "SUM",
        "AVG",
        "MIN",
        "MAX",
    }
)


def add_nl_prompt(nl: str) -> str:
    nl = nl.strip()
    if not nl.lower().startswith(NL_PROMPT_PREFIX.strip().lower()):
        return f"{NL_PROMPT_PREFIX}{nl}"
    return nl


def _uppercase_keywords_in_plain_segment(segment: str) -> str:
    def repl(match: re.Match) -> str:
        word = match.group(0)
        upper = word.upper()
        if upper in _SQL_KEYWORDS:
            return upper
        return word

    return re.sub(r"\b\w+\b", repl, segment)


def uppercase_sql_keywords(sql: str) -> str:
    """
    Uppercase SQL keywords only; leave text inside single-quoted literals unchanged.
    """
    # Split out single-quoted literals; treat '' as an escaped quote inside a literal.
    parts = re.split(r"('(?:[^']|'')*')", sql)
    out = []
    for i, part in enumerate(parts):
        if i % 2 == 1:
            out.append(part)
        else:
            out.append(_uppercase_keywords_in_plain_segment(part))
    return "".join(out)


class T5Dataset(Dataset):

    def __init__(self, data_folder, split):
        '''
        Skeleton for the class for performing data processing for the T5 model.

        Some tips for implementation:
            * You should be using the 'google-t5/t5-small' tokenizer checkpoint to tokenize both
              the encoder and decoder output. 
            * You want to provide the decoder some beginning of sentence token. Any extra-id on the
              T5Tokenizer should serve that purpose.
            * Class behavior should be different on the test set.
        '''
        self.tokenizer = TOKENIZER
        self.split = split
        self.bos_id = self.tokenizer.convert_tokens_to_ids("<extra_id_0>")
        self.examples = self.process_data(data_folder, split, self.tokenizer)

    def process_data(self, data_folder, split, tokenizer):
        nl_path = os.path.join(data_folder, f"{split}.nl")
        nl_lines = load_lines(nl_path)

        examples = []
        if split == "test":
            for nl in nl_lines:
                nl_in = add_nl_prompt(nl)
                encoder_ids = tokenizer(nl_in, add_special_tokens=True).input_ids
                initial_decoder_input = [self.bos_id]
                examples.append((encoder_ids, initial_decoder_input))
            return examples

        sql_path = os.path.join(data_folder, f"{split}.sql")
        sql_lines = load_lines(sql_path)

        skipped = 0
        for nl, sql in zip(nl_lines, sql_lines):
            nl_in = add_nl_prompt(nl)
            sql_norm = uppercase_sql_keywords(sql)
            encoder_ids = tokenizer(nl_in, add_special_tokens=True).input_ids
            target_ids = tokenizer(sql_norm, add_special_tokens=True).input_ids

            if split == "train" and len(target_ids) > MAX_TRAIN_SQL_TOKENS:
                skipped += 1
                continue

            decoder_inputs = [self.bos_id] + target_ids[:-1]
            decoder_targets = target_ids
            initial_decoder_input = [self.bos_id]

            examples.append((encoder_ids, decoder_inputs, decoder_targets, initial_decoder_input))

        if split == "train" and skipped > 0:
            print(
                f"[T5Dataset] Dropped {skipped} train examples with SQL > "
                f"{MAX_TRAIN_SQL_TOKENS} tokens."
            )

        return examples
    
    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        return self.examples[idx]
        

def normal_collate_fn(batch):
    '''
    Collation function to perform dynamic padding for training and evaluation with the
    development or validation set.

    Inputs:
        * batch (List[Any]): batch is a list of length batch_size, where each index contains what
                             the dataset __getitem__ function returns.

    Returns: To be compatible with the provided training loop, you should be returning
        * encoder_ids: The input ids of shape BxT to be fed into the T5 encoder.
        * encoder_mask: Mask of shape BxT associated with padding tokens in the encoder input
        * decoder_inputs: Decoder input ids of shape BxT' to be fed into T5 decoder.
        * decoder_targets: The target tokens with which to train the decoder (the tokens following each decoder input)
        * initial_decoder_inputs: The very first input token to be decoder (only to be used in evaluation)
    '''
    encoder_ids = [torch.tensor(item[0], dtype=torch.long) for item in batch]
    decoder_inputs = [torch.tensor(item[1], dtype=torch.long) for item in batch]
    decoder_targets = [torch.tensor(item[2], dtype=torch.long) for item in batch]
    initial_decoder_inputs = [torch.tensor(item[3], dtype=torch.long) for item in batch]

    encoder_ids = pad_sequence(encoder_ids, batch_first=True, padding_value=PAD_IDX)
    decoder_inputs = pad_sequence(decoder_inputs, batch_first=True, padding_value=PAD_IDX)
    decoder_targets = pad_sequence(decoder_targets, batch_first=True, padding_value=PAD_IDX)
    initial_decoder_inputs = pad_sequence(initial_decoder_inputs, batch_first=True, padding_value=PAD_IDX)
    encoder_mask = (encoder_ids != PAD_IDX).long()

    return encoder_ids, encoder_mask, decoder_inputs, decoder_targets, initial_decoder_inputs

def test_collate_fn(batch):
    '''
    Collation function to perform dynamic padding for inference on the test set.

    Inputs:
        * batch (List[Any]): batch is a list of length batch_size, where each index contains what
                             the dataset __getitem__ function returns.

    Recommended returns: 
        * encoder_ids: The input ids of shape BxT to be fed into the T5 encoder.
        * encoder_mask: Mask of shape BxT associated with padding tokens in the encoder input
        * initial_decoder_inputs: The very first input token to be decoder (only to be used in evaluation)
    '''
    encoder_ids = [torch.tensor(item[0], dtype=torch.long) for item in batch]
    initial_decoder_inputs = [torch.tensor(item[1], dtype=torch.long) for item in batch]

    encoder_ids = pad_sequence(encoder_ids, batch_first=True, padding_value=PAD_IDX)
    initial_decoder_inputs = pad_sequence(initial_decoder_inputs, batch_first=True, padding_value=PAD_IDX)
    encoder_mask = (encoder_ids != PAD_IDX).long()

    return encoder_ids, encoder_mask, initial_decoder_inputs

def get_dataloader(batch_size, split):
    data_folder = 'data'
    dset = T5Dataset(data_folder, split)
    shuffle = split == "train"
    collate_fn = normal_collate_fn if split != "test" else test_collate_fn

    dataloader = DataLoader(dset, batch_size=batch_size, shuffle=shuffle, collate_fn=collate_fn)
    return dataloader

def load_t5_data(batch_size, test_batch_size):
    train_loader = get_dataloader(batch_size, "train")
    dev_loader = get_dataloader(test_batch_size, "dev")
    test_loader = get_dataloader(test_batch_size, "test")
    
    return train_loader, dev_loader, test_loader


def load_lines(path):
    with open(path, 'r') as f:
        lines = f.readlines()
        lines = [line.strip() for line in lines]
    return lines

def load_prompting_data(data_folder):
    train_x = load_lines(os.path.join(data_folder, "train.nl"))
    train_y = load_lines(os.path.join(data_folder, "train.sql"))
    dev_x = load_lines(os.path.join(data_folder, "dev.nl"))
    dev_y = load_lines(os.path.join(data_folder, "dev.sql"))
    test_x = load_lines(os.path.join(data_folder, "test.nl"))
    return train_x, train_y, dev_x, dev_y, test_x