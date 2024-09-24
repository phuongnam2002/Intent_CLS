import wandb
import torch
import statistics
import numpy as np
from tqdm import tqdm
from typing import Optional
from lion_pytorch import Lion
from tqdm.auto import tqdm, trange
from torch.utils.data import DataLoader
from transformers import PreTrainedTokenizer
from transformers.optimization import get_scheduler
from transformers.trainer_pt_utils import get_parameter_names

from utils.metrics import accuracy
from components.dataset.dataloader import IntentDataset
from components.dataset.convert_text_to_feeatures import convert_text_to_features

from utils.io import load_jsonl
from utils.utils import logger, ID_TO_LABEL
from utils.early_stopping import EarlyStopping


class IntentTrainer:
    def __init__(
            self,
            args,
            model: torch.nn.Module,
            train_dataset: Optional[IntentDataset] = None,
            tokenizer: Optional[PreTrainedTokenizer] = None
    ):
        self.args = args

        self.model = model
        self.tokenizer = tokenizer

        self.train_dataset = train_dataset

    def train(self):
        train_dataloader = DataLoader(
            self.train_dataset,
            batch_size=self.args.train_batch_size,
            drop_last=self.args.dataloader_drop_last,
            num_workers=self.args.dataloader_num_workers,
            pin_memory=self.args.dataloader_pin_memory,
        )

        if self.args.max_steps > 0:
            t_total = self.args.max_steps
            self.args.num_train_epochs = (
                    self.args.max_steps
                    // (len(train_dataloader) // self.args.gradient_accumulation_steps)
                    + 1
            )
        else:
            t_total = (
                    len(train_dataloader)
                    // self.args.gradient_accumulation_steps
                    * self.args.num_train_epochs
            )

        # Prepare optimizer and schedule (linear warmup and decay)
        optimizer = self.get_optimizer()

        scheduler = get_scheduler(
            self.args.lr_scheduler_type,
            optimizer=optimizer,
            num_warmup_steps=self.args.warmup_steps,
            num_training_steps=t_total,
        )

        # Train!
        logger.info("***** Running training *****")
        logger.info("  Num examples = %d", len(self.train_dataset))
        logger.info("  Num Epochs = %d", self.args.num_train_epochs)
        logger.info("  Total train batch size = %d", self.args.train_batch_size)
        logger.info(
            "  Gradient Accumulation steps = %d", self.args.gradient_accumulation_steps
        )
        logger.info("  Total optimization steps = %d", t_total)
        logger.info("  Logging steps = %d", self.args.logging_steps)
        logger.info("  Save steps = %d", self.args.save_steps)
        logger.info("  Learning Rate = %d", self.args.learning_rate)

        global_step = 0
        tr_loss = 0.0

        self.model.zero_grad()

        train_iterator = trange(int(self.args.num_train_epochs), desc="Epoch")
        early_stopping = EarlyStopping(patience=self.args.early_stopping, verbose=True)

        # Automatic Mixed Precision
        scaler = torch.cuda.amp.GradScaler()

        for _ in train_iterator:
            epoch_iterator = tqdm(
                train_dataloader, desc="Iteration", position=0, leave=True
            )
            logger.info(f"Epoch {_}")

            for step, batch in enumerate(epoch_iterator):
                self.model.train()
                batch = tuple(t.to(self.args.device) for t in batch)  # GPU or CPU

                inputs = {
                    "input_ids": batch[0],
                    "attention_mask": batch[1],
                    "intent_label_ids": batch[2],
                    "is_train": True
                }

                with torch.cuda.amp.autocast():
                    loss = self.model(**inputs)

                wandb.log({"Train Loss": loss.item()})

                if self.args.gradient_accumulation_steps > 1:
                    loss = loss / self.args.gradient_accumulation_steps

                scaler.scale(loss).backward()

                tr_loss += loss.item()
                if (step + 1) % self.args.gradient_accumulation_steps == 0:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.args.max_grad_norm
                    )

                    scaler.step(optimizer)
                    scheduler.step()
                    scaler.update()

                    self.model.zero_grad()
                    global_step += 1

                lr = scheduler.get_lr()
                wandb.log({"lr": lr})

                if self.args.logging_steps > 0 and global_step % self.args.logging_steps == 0:
                    logger.info(f"Tuning metrics: {self.args.tuning_metric}")
                    results = self.evaluate_on_benchmark()
                    for k, v in results.items():
                        results[k] = statistics.mean(v)

                    wandb.log({"Eval": results})
                    early_stopping(results[self.args.tuning_metric], self.model, self.args)
                    if early_stopping.early_stop:
                        logger.info('Early stopping')
                        break

                if 0 < self.args.max_steps < global_step:
                    epoch_iterator.close()
                    break

            if 0 < self.args.max_steps < global_step or early_stopping.early_stop:
                train_iterator.close()
                break
        return

    def evaluate_on_benchmark(self):
        results = {}

        self.model.eval()

        for path in self.args.benchmark_dir:
            benchmark_path = path
            name_benchmark = benchmark_path.split("/")[-1].split(".")[0]
            benchmark = load_jsonl(benchmark_path)

            predicts = []
            ground_truths = []

            for i in range(0, len(benchmark), self.args.eval_batch_size):
                batch_input_ids = []
                batch_attention_mask = []

                for metadata in benchmark[i: i + self.args.eval_batch_size]:
                    ground_truths.append(metadata['label'])

                    text = metadata['text']

                    input_ids, attention_mask = convert_text_to_features(
                        text,
                        tokenizer=self.tokenizer,
                        max_seq_len=self.args.max_seq_len
                    )

                    batch_input_ids.append(input_ids)
                    batch_attention_mask.append(attention_mask)

                batch_input_ids = torch.tensor(batch_input_ids, dtype=torch.long).to(
                    self.args.device
                )
                batch_attention_mask = torch.tensor(batch_attention_mask, dtype=torch.long).to(
                    self.args.device
                )

                with torch.no_grad():
                    inputs = {
                        "input_ids": batch_input_ids,
                        "attention_mask": batch_attention_mask,
                    }

                    logits = self.model(**inputs)

                    logits = logits.detach().cpu().numpy()

                    logits = np.argmax(logits, axis=1)

                    predicts.extend([ID_TO_LABEL[predict] for predict in logits])

            if f"accuracy_{name_benchmark}" not in results:
                results[f"accuracy_{name_benchmark}"] = []

            results[f"accuracy_{name_benchmark}"].append(accuracy(predicts, ground_truths))

        return results

    def get_optimizer(self):
        decay_parameters = get_parameter_names(self.model, [torch.nn.LayerNorm])
        decay_parameters = [name for name in decay_parameters if "bias" not in name]
        optimizer_grouped_parameters = [
            {
                "params": [
                    p for n, p in self.model.named_parameters() if n in decay_parameters
                ],
                "weight_decay": self.args.weight_decay,
            },
            {
                "params": [
                    p
                    for n, p in self.model.named_parameters()
                    if n not in decay_parameters
                ],
                "weight_decay": 0.0,
            },
        ]
        optimizer = Lion(
            optimizer_grouped_parameters,
            lr=self.args.learning_rate
        )
        return optimizer
