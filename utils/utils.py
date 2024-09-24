import os
import torch
import random
import logging
import numpy as np
from transformers import (
    set_seed,
    RobertaConfig,
    AutoTokenizer,
    XLMRobertaConfig,
    BertConfig
)

from components.models.model import IntentClassifier

LABEL_TO_ID = {
    'ASK_WORK_TIME': 0,
    'ACCOUNT_BANNED_LOGIN_FAILED': 1,
    'ERR_TRANSACTION': 2,
    'LOGIN_GAME_ERROR': 3,
    'REQUEST_RESET_PASSWORD': 4,
    'UPDATE_ACCOUNT_INFO': 5,
    'OTHER': 6
}

ID_TO_LABEL = {
    0: 'ASK_WORK_TIME',
    1: 'ACCOUNT_BANNED_LOGIN_FAILED',
    2: 'ERR_TRANSACTION',
    3: 'LOGIN_GAME_ERROR',
    4: 'REQUEST_RESET_PASSWORD',
    5: 'UPDATE_ACCOUNT_INFO',
    6: 'OTHER'
}

MODEL_CLASSES = {
    "unsim-cse-vietnamese": (RobertaConfig, IntentClassifier, AutoTokenizer),
    "supsim-cse-vietnamese": (RobertaConfig, IntentClassifier, AutoTokenizer),
    "vietnamese-embedding": (RobertaConfig, IntentClassifier, AutoTokenizer),
    "vietnamese-phobert": (RobertaConfig, IntentClassifier, AutoTokenizer),
    "vietnamese-keepitreal": (RobertaConfig, IntentClassifier, AutoTokenizer),
    "bge-m3": (XLMRobertaConfig, IntentClassifier, AutoTokenizer),
    "jina": (XLMRobertaConfig, IntentClassifier, AutoTokenizer),
    "ember": (BertConfig, IntentClassifier, AutoTokenizer),
}

MODEL_PATH_MAP = {
    "unsim-cse-vietnamese": "VoVanPhuc/unsup-SimCSE-VietNamese-phobert-base",
    "supsim-cse-vietnamese": "VoVanPhuc/sup-SimCSE-VietNamese-phobert-base",
    "vietnamese-embedding": "dangvantuan/vietnamese-embedding",
    "vietnamese-phobert": "vinai/phobert-large",
    "vietnamese-keepitreal": "keepitreal/vietnamese-sbert",
    "bge-m3": "BAAI/bge-m3",
    "ember": "llmrails/ember-v1",
    "jina": "jinaai/jina-embeddings-v3"
}


def _setup_logger():
    log_format = logging.Formatter("[%(asctime)s %(levelname)s] %(message)s")
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(log_format)

    data_dir = './logs/'
    os.makedirs(data_dir, exist_ok=True)
    file_handler = logging.FileHandler('{}/log.txt'.format(data_dir))
    file_handler.setFormatter(log_format)

    logger.handlers = [console_handler, file_handler]

    return logger


logger = _setup_logger()


def set_random_seed(seed):
    if seed is not None:
        set_seed(seed)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def load_tokenizer(args):
    return MODEL_CLASSES[args.model_type][2].from_pretrained(
        "FacebookAI/xlm-roberta-base",
        use_fast=args.use_fast_tokenizer
    )
