from typing import List, Optional, Tuple
import torch
import torch.nn as nn
from mmengine.model import BaseModule
from mmpretrain.registry import MODELS
from mmpretrain.structures import DataSample


@MODELS.register_module()
class RegHead(BaseModule):
    """Regression head.

    Args:
        loss (dict): Config of regression loss. Defaults to
            ``dict(type='MSELoss', loss_weight=1.0)``.
        init_cfg (dict, optional): the config to control the initialization.
            Defaults to None.
    """

    def __init__(self,
                 loss: dict = dict(type='MSELoss', loss_weight=1.0),
                 init_cfg: Optional[dict] = None):
        super(RegHead, self).__init__(init_cfg=init_cfg)

        if not isinstance(loss, nn.Module):
            loss = MODELS.build(loss)
        self.loss_module = loss

    def pre_logits(self, feats: Tuple[torch.Tensor]) -> torch.Tensor:
        """The process before the final regression head."""
        return feats[-1]

    def forward(self, feats: Tuple[torch.Tensor]) -> torch.Tensor:
        """The forward process."""
        pre_logits = self.pre_logits(feats)
        return pre_logits

    def loss(self, feats: Tuple[torch.Tensor], data_samples: List[DataSample],
             **kwargs) -> dict:
        """Calculate losses from the regression score."""
        reg_score = self(feats)
        losses = self._get_loss(reg_score, data_samples, **kwargs)
        return losses

    def _get_loss(self, reg_score: torch.Tensor,
                  data_samples: List[DataSample], **kwargs):
        """Unpack data samples and compute loss."""
        target = torch.stack([i.gt_label for i in data_samples])
        losses = dict()
        loss = self.loss_module(
            reg_score, target, avg_factor=reg_score.size(0), **kwargs)
        losses['loss'] = loss
        return losses

    def predict(self,
                feats: Tuple[torch.Tensor],
                data_samples: Optional[List[Optional[DataSample]]] = None
                ) -> List[DataSample]:
        """Inference without augmentation."""
        reg_score = self(feats)
        predictions = self._get_predictions(reg_score, data_samples)
        return predictions

    def _get_predictions(self, reg_score, data_samples):
        """Post-process the output of head."""
        out_data_samples = []
        if data_samples is None:
            data_samples = [None for _ in range(reg_score.size(0))]

        for data_sample, score in zip(data_samples, reg_score):
            if data_sample is None:
                data_sample = DataSample()

            data_sample.set_pred_score(score.detach())
            out_data_samples.append(data_sample)
        return out_data_samples