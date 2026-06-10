import numpy as np
import cv2
import os
from torch import nn


class spatial_frequency(nn.Module):
    def __init__(self):
        super().__init__()
        pass

    def forward(self, path, img):
        """
        @Args:
            path:长度为1的列表，列表元素为图片所在相对路径
            img:图片名称列表，列表长度为图片数量
        @Returns: 图片空间频率
        """
        sf_single = []
        for j in range(len(img)):
            img_fake_single = cv2.imread(os.path.join(path, img[j]))
            RF = np.diff(img_fake_single, 1, 0)
            RF = RF ** 2
            RF = np.sqrt(np.mean(RF))
            CF = np.diff(img_fake_single, 1, 1)
            CF = CF ** 2
            CF = np.sqrt(np.mean(CF))
            sf_single.append(np.sqrt(RF ** 2 + CF ** 2))
        return np.mean(sf_single)

    def __call__(self, path, img):
        spatial_frequency = self.forward(path, img)
        return spatial_frequency
