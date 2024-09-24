import torch
import torch.nn as nn
from transformers import (
    PretrainedConfig,
    XLMRobertaPreTrainedModel,
    XLMRobertaModel
)
from typing import Optional

from components.models.module import MLPLayer, PoolingLayer


class IntentClassifier(XLMRobertaPreTrainedModel):
    _keys_to_ignore_on_save = [r"lm_head.decoder.weight", r"lm_head.decoder.bias"]
    _keys_to_ignore_on_load_missing = [
        r"position_ids",
        r"lm_head.decoder.weight",
        r"lm_head.decoder.bias",
    ]

    def __init__(
            self,
            config: PretrainedConfig,
            args,
    ):
        super().__init__(config)

        self.args = args
        self.config = config

        self.roberta = XLMRobertaModel(config, add_pooling_layer=False)

        self.mlp = MLPLayer(args)
        self.softmax = nn.Softmax(dim=1)
        self.pooling = PoolingLayer(pooling_type=args.pooling_type)

        # Initialize weights and apply final processing
        self.post_init()

    def get_output(
            self,
            input_ids: Optional[torch.LongTensor] = None,
            attention_mask: Optional[torch.LongTensor] = None,
    ):
        outputs = self.roberta(
            input_ids,
            attention_mask=attention_mask).last_hidden_state

        pooled_output = self.pooling(attention_mask, outputs)

        intent_logits = self.mlp(pooled_output)

        intent_logits = self.softmax(intent_logits)

        return pooled_output, intent_logits

    def forward(
            self,
            input_ids: Optional[torch.LongTensor] = None,
            attention_mask: Optional[torch.LongTensor] = None,
            intent_label_ids: Optional[torch.LongTensor] = None,
            **kwargs
    ):
        pooled_output, intent_logits = self.get_output(input_ids, attention_mask)

        if not kwargs.get("is_train", ""):
            return intent_logits

        loss = 0.0

        if intent_label_ids is not None:
            if self.args.num_intent_labels == 1:
                intent_loss_fct = nn.MSELoss()
                loss = intent_loss_fct(intent_logits.view(-1), intent_label_ids.view(-1))
            else:
                intent_loss_fct = nn.CrossEntropyLoss(label_smoothing=self.args.label_smoothing)
                loss = intent_loss_fct(
                    intent_logits.view(-1, self.args.num_intent_labels), intent_label_ids.view(-1)
                )

        return loss
