import datasets
from datasets import load_dataset
from transformers import AutoTokenizer
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification
from torch.optim import AdamW
from transformers import get_scheduler
import torch
from tqdm.auto import tqdm
import evaluate
import random
import argparse
from nltk.corpus import wordnet
from nltk import word_tokenize
from nltk.tokenize.treebank import TreebankWordDetokenizer
import nlpaug.augmenter.char as nac
import random

random.seed(0)


def example_transform(example):
    example["text"] = example["text"].lower()
    return example


### Rough guidelines --- typos
# For typos, you can try to simulate nearest keys on the QWERTY keyboard for some of the letter (e.g. vowels)
# You can randomly select each word with some fixed probability, and replace random letters in that word with one of the
# nearest keys on the keyboard. You can vary the random probablity or which letters to use to achieve the desired accuracy.


### Rough guidelines --- synonym replacement
# For synonyms, use can rely on wordnet (already imported here). Wordnet (https://www.nltk.org/howto/wordnet.html) includes
# something called synsets (which stands for synonymous words) and for each of them, lemmas() should give you a possible synonym word.
# You can randomly select each word with some fixed probability to replace by a synonym.

keyboard_aug = nac.KeyboardAug(aug_char_p=0.1)  # percent chars changed in selected text

def add_typo(text):
    augmented = keyboard_aug.augment(text)
    if isinstance(augmented, list):
        return augmented[0] if augmented else text
    return augmented


def custom_transform(example):
    ################################
    ##### YOUR CODE BEGINGS HERE ###

    # Design and implement the transformation as mentioned in pdf
    # You are free to implement any transformation but the comments at the top roughly describe
    # how you could implement two of them --- synonym replacement and typos.

    # You should update example["text"] using your transformation

    prob_synonym = 0.2
    prob_typo = 0.2
    for word in example["text"].split():
        new_word = word
        if random.random() < prob_synonym:
            synsets = wordnet.synsets(word)
            if synsets:
                synset = random.choice(synsets)
                lemmas = synset.lemmas()
                if lemmas:
                    new_word = random.choice(lemmas).name().replace("_", " ")
        if random.random() < prob_typo:
            new_word = add_typo(new_word)
        example["text"] = example["text"].replace(word, new_word, 1)

    ##### YOUR CODE ENDS HERE ######

    return example
