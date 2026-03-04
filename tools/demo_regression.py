from mmengine.fileio import dump
from rich import print_json

from mmpretrain.apis import ImageRegressionInferencer
from ipdb import set_trace


def main():
    model = r'/media/inno/work_dirs/mmcls-inno/regression_test/swinv2-large-w12_regressor.py'
    weight = r'/media/inno/work_dirs/mmcls-inno/regression_test/epoch_4.pth'
    img = r'/media/inno/data/IBD/珠江医院/V2/WLI/val/1_39-1-Image543.jpg'
    inferencer = ImageRegressionInferencer(model, pretrained=weight)
    result = inferencer(img)[0]
    # show the results
    print(result)
    # print_json(dump(result.pop('pred_score'), file_format='json', indent=4))


if __name__ == '__main__':
    main()