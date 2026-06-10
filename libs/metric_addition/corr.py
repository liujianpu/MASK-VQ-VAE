import numpy as np
import cv2
import os
from torch import nn


class corr(nn.Module):
    def __init__(self):
        super().__init__()
        pass

    def forward(self, path, imgs1, imgs2):
        """
        @Args:
            path: 长度为2的列表，列表元素为真实图和生成图所在相对路径
            imgs1: 真实图图片名称列表，列表长度为图片数量
            imgs2: 生成图图片名称列表，列表长度为图片数量
        @Returns: 两个数据集的相关性指标,类型为numpy.float64
        """
        mu = []
        for j in range(len(imgs1)):
            x = cv2.imread(os.path.join(path[0], imgs1[j]))
            y = cv2.imread(os.path.join(path[1], imgs2[j]))
            mu_x = np.mean(x)
            mu_y = np.mean(y)
            mu.append(
                np.sum((x - mu_x) * (y - mu_y))
                / np.sqrt(np.sum((x - mu_x) ** 2) * np.sum((y - mu_y) ** 2))
            )
        return np.mean(mu)

    def __call__(self, path, imgs1, imgs2):
        corr = self.forward(path, imgs1, imgs2)
        return corr
