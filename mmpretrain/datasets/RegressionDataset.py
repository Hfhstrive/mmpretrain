# Copyright (c) OpenMMLab. All rights reserved.
from mmengine.fileio import (get_file_backend, list_from_file)

from mmpretrain.registry import DATASETS
from .custom import CustomDataset


@DATASETS.register_module()
class RegressionDataset(CustomDataset):
    """A dataset for regression tasks.

    This dataset extends the `CustomDataset` and modifies the `load_data_list`
    method to allow for float labels instead of integer labels.
    """

    def load_data_list(self):
        """Load image paths and gt_labels."""
        if not self.ann_file:
            samples = self._find_samples()
        elif self.with_label:
            lines = list_from_file(self.ann_file)
            samples = [[' '.join(x.strip().split(' ')[:-3]), x.strip().split(' ')[-3]] for x in lines]
        else:
            samples = list_from_file(self.ann_file)

        # Pre-build file backend to prevent verbose file backend inference.
        backend = get_file_backend(self.img_prefix, enable_singleton=True)
        data_list = []
        for sample in samples:
            if self.with_label:
                filename, gt_label = sample
                img_path = backend.join_path(self.img_prefix, filename)
                info = {'img_path': img_path, 'gt_label': float(gt_label)}
            else:
                img_path = backend.join_path(self.img_prefix, sample)
                info = {'img_path': img_path}
            data_list.append(info)
        return data_list

    # def generate_annotation_file(image_dir: str, annotation_file: str):
    #     """
    #     遍历指定的图片文件夹，获取图片的路径和标签，并将这些信息保存到一个文件中。
    #     Args:
    #         image_dir (str): 图片所在的文件夹路径。
    #         annotation_file (str): 用于保存标注信息的文件路径。
    #     Returns:
    #         None
    #     """
    #     annotations = []
    #     for root, _, files in os.walk(image_dir):
    #         for file in files:
    #             if file.endswith(('.jpg', '.jpeg', '.png', '.bmp', '.JPG', '.JPEG', '.PNG', '.BMP')):
    #                 full_path = os.path.join(root, file)
    #                 rel_path = os.path.relpath(full_path, image_dir)
    #                 label = get_label(file)
    #                 annotations.append(f"{rel_path} {label}")
    #     with open(annotation_file, "w") as f:
    #         for annotation in annotations:
    #             f.write(f"{annotation}\n")
    #     print(f"Annotation file has been saved to {annotation_file}")