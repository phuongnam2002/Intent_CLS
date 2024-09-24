import torch
import argparse
import numpy as np
import pandas as pd

from tqdm import tqdm
from transformers import set_seed

from utils.io import load_jsonl
from utils.metrics import accuracy
from components.dataset.convert_text_to_feeatures import convert_text_to_features
from utils.utils import MODEL_CLASSES, MODEL_PATH_MAP, LABEL_TO_ID, ID_TO_LABEL, load_tokenizer, logger


def main(args):
    logger.info("Args={}".format(str(args)))

    set_seed(args.seed)

    # Pre Setup
    args.device = "cuda" if torch.cuda.is_available() else "cpu"

    # Load tokenizer and model
    tokenizer = load_tokenizer(args)
    config_class, model_class, _ = MODEL_CLASSES[args.model_type]

    model_config = config_class.from_pretrained(
        args.model_name_or_path
    )

    args.hidden_size = model_config.hidden_size
    args.max_seq_len = 256 if model_config.max_position_embeddings >= 514 else 512
    args.num_intent_labels = len(LABEL_TO_ID)

    if args.pretrained:
        model = model_class.from_pretrained(
            args.pretrained_path,
            torch_dtype=args.compute_dtype,
            device_map=args.device,
            args=args,
        )
    else:
        model = model_class.from_pretrained(
            args.model_name_or_path,
            torch_dtype=args.compute_dtype,
            config=model_config,
            device_map=args.device,
            args=args,
        )

    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()

    logger.info(model)
    logger.info(model.dtype)
    logger.info("Vocab size: {}".format(len(tokenizer)))

    for path in tqdm(args.benchmark_dirs):
        benchmark_path = path
        name_benchmark = benchmark_path.split("/")[-1].split(".")[0]
        benchmark = load_jsonl(benchmark_path)

        texts = []
        predicts = []
        ground_truths = []
        scores = []

        for metadata in benchmark:
            text = metadata['text']
            label = metadata['label']

            texts.append(text)
            ground_truths.append(label)

            input_ids, attention_mask = convert_text_to_features(
                text,
                tokenizer=tokenizer,
                max_seq_len=args.max_seq_len
            )

            with torch.no_grad():
                inputs = {
                    "input_ids": torch.tensor([input_ids], dtype=torch.long, device=args.device),
                    "attention_mask": torch.tensor([attention_mask], dtype=torch.long, device=args.device),
                }

                logits = model(**inputs)

                logits = logits.detach().cpu().numpy()

                scores.append(str(np.max(logits, axis=1)))

                logits = np.argmax(logits, axis=1)[0]

                predicts.append(ID_TO_LABEL[logits])

        print(accuracy(predicts, ground_truths))

        data = {
            'text': texts,
            'label': ground_truths,
            'predict': predicts,
            'score': scores
        }

        data = pd.DataFrame(data)

        data.to_csv(f'inference_{name_benchmark}.csv', index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model_dir",
        default=None,
        required=True,
        type=str,
        help="Path to save, load model",
    )
    parser.add_argument(
        "--data_dir",
        default=None,
        type=str,
        help="The input data dir",
    )
    parser.add_argument(
        "--model_type",
        default="vietnamese-embedding",
        type=str,
        help="Model type selected in the list: " + ", ".join(MODEL_CLASSES.keys()),
    )
    parser.add_argument(
        "--logging_steps",
        type=int,
        default=50,
        help="Number of steps between each logging update.",
    )
    parser.add_argument(
        "--eval_steps",
        type=int,
        default=50,
        help="Number of steps between each model evaluation.",
    )
    parser.add_argument(
        "--save_steps",
        type=int,
        default=50,
        help="Number of steps between each checkpoint saving.",
    )
    parser.add_argument(
        "--wandb_project",
        type=str,
        default="semantic-similarity",
        help="Name of the Weight and Bias project.",
    )
    parser.add_argument(
        "--wandb_run_name",
        type=str,
        default="test-source",
        help="Name of the run for Weight and Bias.",
    )
    parser.add_argument(
        "--wandb_watch",
        type=str,
        default="false",
        help="Whether to enable tracking of gradients and model topology in Weight and Bias.",
    )
    parser.add_argument(
        "--wandb_log_model",
        type=str,
        default="false",
        help="Whether to enable model versioning in Weight and Bias.",
    )
    parser.add_argument(
        "--do_train",
        action="store_true",
        help="Flag indicating whether to run the training process.",
    )
    parser.add_argument(
        "--pretrained",
        action="store_true",
        help="Whether to initialize the model from a pretrained base model.",
    )
    parser.add_argument(
        "--pretrained_path",
        default=None,
        type=str,
        help="Path to the pretrained dense model.",
    )

    # Hyperparameters for training
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed used for initialization.",
    )
    parser.add_argument(
        "--num_train_epochs",
        default=10,
        type=float,
        help="Total number of training epochs to perform.",
    )
    parser.add_argument(
        "--train_batch_size",
        default=36,
        type=int,
        help="Batch size used for training.",
    )
    parser.add_argument(
        "--eval_batch_size",
        default=32,
        type=int,
        help="Batch size used for evaluation.",
    )
    parser.add_argument(
        "--dataloader_drop_last",
        type=bool,
        default=True,
        help="Toggle whether to drop the last incomplete batch in the dataloader.",
    )
    parser.add_argument(
        "--dataloader_num_workers",
        type=int,
        default=0,
        help="Number of workers for the dataloader.",
    )
    parser.add_argument(
        "--dataloader_pin_memory",
        type=bool,
        default=True,
        help="Toggle whether to use pinned memory in the dataloader.",
    )

    # Tokenizer Configuration
    parser.add_argument(
        "--max_seq_len",
        default=64,
        type=int,
        help="The maximum total input sequence length for query after tokenization.",
    )
    parser.add_argument(
        "--use_fast_tokenizer",
        default=False,
        type=bool,
        help="Whether to use the fast tokenizer. If set to True, a faster tokenizer will be used for tokenizing the input data. This can improve the performance of tokenization but may sacrifice some tokenization quality. If set to False, a slower but more accurate tokenizer will be used. Default value is True.",
    )

    # Optimizer Configuration
    parser.add_argument(
        "--gradient_checkpointing",
        action="store_true",
        help="Enable gradient checkpointing to reduce memory usage during training. "
             "When this flag is set, intermediate activations are recomputed during "
             "backward pass, which can be memory-efficient but might increase "
             "training time.",
    )
    parser.add_argument(
        "--learning_rate",
        default=1e-6,
        type=float,
        help="The initial learning rate for Adam.",
    )
    parser.add_argument(
        "--lr_scheduler_type",
        default="cosine",
        type=str,
        help="Type of learning rate scheduler to use. Available options are: 'cosine', 'step', 'plateau'. "
             "The default is 'cosine', which uses a cosine annealing schedule. ",
    )
    parser.add_argument(
        "--weight_decay", default=0.1, type=float, help="Weight decay if we apply some."
    )
    parser.add_argument(
        "--gradient_accumulation_steps",
        type=int,
        default=1,
        help="Number of updates steps to accumulate before performing a backward/update pass.",
    )
    parser.add_argument(
        "--max_grad_norm", default=1.0, type=float, help="Max gradient norm."
    )
    parser.add_argument(
        "--warmup_steps", default=100, type=int, help="Linear warmup over warmup_steps."
    )
    parser.add_argument(
        "--max_steps",
        default=-1,
        type=int,
        help="If > 0: set total number of training steps to perform. Override num_train_epochs.",
    )
    parser.add_argument(
        "--early_stopping",
        type=int,
        default=50,
        help="Number of unincreased validation step to wait for early stopping",
    )
    parser.add_argument(
        "--tuning_metric",
        default="accuracy_bm_m8",
        type=str,
        help="Metrics to tune when training",
    )

    # Model Configuration
    parser.add_argument(
        "--compute_dtype",
        type=torch.dtype,
        default=torch.float,
        help="Used in quantization configs. Do not specify this argument manually.",
    )
    parser.add_argument(
        "--pooling_type",
        default="cls",
        type=str,
        help="What kind of pooling to use (cls, avg).",
    )
    parser.add_argument(
        "--label_smoothing",
        default=0.00,
        type=float,
        help="Amount of label smoothing to apply (default: 0.0).",
    )

    parser.add_argument(
        "--dropout_rate",
        default=0.1,
        type=float,
    )
    parser.add_argument(
        "--num_heads",
        default=8,
        type=float,
    )
    parser.add_argument(
        "--q_chunk_size",
        default=16,
        type=float,
    )
    parser.add_argument(
        "--kv_chunk_size",
        default=16,
        type=float,
    )

    args = parser.parse_args()
    args.model_name_or_path = MODEL_PATH_MAP[args.model_type]

    args.benchmark_dirs = [
        "/home/namdp/intent_cls/data/benchmark/bm_m8_full.jsonl"
    ]

    main(args)
