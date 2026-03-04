from itertools import product
from typing import List, Optional, Sequence, Union

import mmengine
import numpy as np
import torch
from mmengine.evaluator import BaseMetric

from mmpretrain.registry import METRICS


def to_tensor(value):
    """Convert value to torch.Tensor."""
    if isinstance(value, np.ndarray):
        value = torch.from_numpy(value)
    elif isinstance(value, Sequence) and not mmengine.is_str(value):
        value = torch.tensor(value)
    elif not isinstance(value, torch.Tensor):
        raise TypeError(f'{type(value)} is not an available argument.')
    return value


@METRICS.register_module()
class MAE(BaseMetric):
    r"""Mean Absolute Error evaluation metric.

    Args:
        collect_device (str): Device name used for collecting results from
            different ranks during distributed training. Must be 'cpu' or
            'gpu'. Defaults to 'cpu'.
        prefix (str, optional): The prefix that will be added in the metric
            names to disambiguate homonymous metrics of different evaluators.
            If prefix is not provided in the argument, self.default_prefix
            will be used instead. Defaults to None.

    Examples:
        >>> import torch
        >>> from mmpretrain.evaluation import MAE
        >>> y_true = torch.tensor([3, -0.5, 2, 7])
        >>> y_pred = torch.tensor([2.5, 0.0, 2, 8])
        >>> MAE.calculate(y_pred, y_true)
        tensor([0.5])
    """
    default_prefix: Optional[str] = 'mae'

    def __init__(self,
                 collect_device: str = 'cpu',
                 prefix: Optional[str] = None) -> None:
        super().__init__(collect_device=collect_device, prefix=prefix)

    def process(self, data_batch, data_samples: Sequence[dict]):
        """Process one batch of data samples.

        Args:
            data_batch: A batch of data from the dataloader.
            data_samples (Sequence[dict]): A batch of outputs from the model.
        """

        for data_sample in data_samples:
            result = dict()
            result['pred_score'] = data_sample['pred_score'].cpu()
            result['gt_label'] = data_sample['gt_label'].cpu()
            # Save the result to `self.results`.
            self.results.append(result)

    def compute_metrics(self, results: List):
        """Compute the metrics from processed results.

        Args:
            results (dict): The processed results of each batch.

        Returns:
            Dict: The computed metrics. The keys are the names of the metrics,
            and the values are corresponding results.
        """
        metrics = {}

        # concat
        gt = torch.cat([res['gt_label'] for res in results])
        pred = torch.cat([res['pred_score'] for res in results])

        mae = self.calculate(pred, gt)
        metrics['mae'] = mae.item()

        return metrics

    @staticmethod
    def calculate(
        pred: Union[torch.Tensor, np.ndarray, Sequence],
        target: Union[torch.Tensor, np.ndarray, Sequence]
    ) -> torch.Tensor:
        """Calculate the Mean Absolute Error.

        Args:
            pred (torch.Tensor | np.ndarray | Sequence): The prediction
                results.
            target (torch.Tensor | np.ndarray | Sequence): The target of
                each prediction.

        Returns:
            torch.Tensor: Mean Absolute Error.
        """
        pred = to_tensor(pred)
        target = to_tensor(target)
        mae = torch.mean(torch.abs(pred - target))
        return mae