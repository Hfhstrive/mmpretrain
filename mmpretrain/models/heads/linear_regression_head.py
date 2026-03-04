from typing import Optional, Tuple

import torch
import torch.nn as nn

from mmpretrain.registry import MODELS
from .regression_head import RegHead


@MODELS.register_module()
class LinearRegHead(RegHead):
    """Linear regression head.

    Args:
        num_outputs (int): Number of regression outputs.
        in_channels (int): Number of channels in the input feature map.
        init_cfg (dict, optional): the config to control the initialization.
            Defaults to ``dict(type='Normal', layer='Linear', std=0.01)``.
    """

    def __init__(self,
                 num_outputs: int,
                 in_channels: int,
                 init_cfg: Optional[dict] = dict(
                     type='Normal', layer='Linear', std=0.01),
                 **kwargs):
        super(LinearRegHead, self).__init__(init_cfg=init_cfg, **kwargs)

        self.in_channels = in_channels
        self.num_outputs = num_outputs

        if self.num_outputs <= 0:
            raise ValueError(
                f'num_outputs={num_outputs} must be a positive integer')

        self.fc = nn.Linear(self.in_channels, self.num_outputs)

    def pre_logits(self, feats: Tuple[torch.Tensor]) -> torch.Tensor:
        """The process before the final regression head."""
        return feats[-1]

    def forward(self, feats: Tuple[torch.Tensor]) -> torch.Tensor:
        """The forward process."""
        pre_logits = self.pre_logits(feats)
        from ipdb import set_trace
        set_trace()
        # The final regression head.
        reg_score = self.fc(pre_logits)
        return reg_score