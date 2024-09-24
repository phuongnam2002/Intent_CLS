import torch.nn as nn


class MLPLayer(nn.Module):
    def __init__(self, args):
        super().__init__()

        self.args = args

        self.dropout = nn.Dropout(p=args.dropout_rate)
        self.linear = nn.Linear(args.hidden_size, args.num_intent_labels)

    def forward(self, x):
        x = self.dropout(x)
        x = self.linear(x)

        return x


class PoolingLayer(nn.Module):
    """
    Parameter-free pooling to get the sentence embedding
    'cls': [CLS] representation with BERT/RoBERTa's MLP pooling.
    'avg': average of the last layers' hidden states at each token.
    """

    def __init__(self, pooling_type):
        super().__init__()
        self.pooling_type = pooling_type
        assert self.pooling_type in [
            "cls",
            "avg",
        ], (
                "unrecognized pooling type %s" % self.pooling_type
        )

    def forward(self, attention_mask, last_hidden):
        if self.pooling_type == "cls":
            return last_hidden[:, 0]
        elif self.pooling_type == "avg":
            return (last_hidden * attention_mask.unsqueeze(-1)).sum(
                1
            ) / attention_mask.sum(-1).unsqueeze(-1)
        else:
            raise NotImplementedError
