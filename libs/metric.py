import torch
import torch.nn as nn
from torchmetrics.image import PeakSignalNoiseRatio as PSNR
from torchmetrics.image import StructuralSimilarityIndexMeasure as SSIM
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity as LPIPS
from libs.metric_addition.ACC import ACC
from libs.metric_addition.ACC_run import ACC_run
from libs.metric_addition.ACC_walk_run import ACC_walk_run
import pdb
import piq

class metric(nn.Module):
    def __init__(self, parser):
        super().__init__()
        self.metric_list = parser.Affiliated_metrics

        self.pred_imgs_B_libs = []
        self.pred_imgs_C_libs = []
        self.gt_B_libs = []
        self.gt_C_libs = []
        self.class_B_libs = []
        self.class_C_libs = []
    def forward(self, pred_imgs_B, pred_imgs_C,gt_B,gt_C,class_B,class_C):
        self.pred_imgs_B_libs.append(pred_imgs_B.detach().cpu())
        self.pred_imgs_C_libs.append(pred_imgs_C.detach().cpu())
        self.gt_B_libs.append(gt_B.detach().cpu())
        self.gt_C_libs.append(gt_C.detach().cpu())
        self.class_B_libs.append(class_B.detach().cpu())
        self.class_C_libs.append(class_C.detach().cpu())

    def print_results(self):
        results = {}
        assert len(self.pred_imgs_B_libs) == len(self.pred_imgs_C_libs) == len(self.gt_B_libs) == len(self.gt_C_libs)!= 0, "Please call the metric function before print_results."
        predB = torch.cat(self.pred_imgs_B_libs, dim=0)
        predC = torch.cat(self.pred_imgs_C_libs, dim=0)
        gtB = torch.cat(self.gt_B_libs, dim=0)
        gtC = torch.cat(self.gt_C_libs, dim=0)
        classB = torch.cat(self.class_B_libs, dim=0)
        classC = torch.cat(self.class_C_libs, dim=0)

        metrics_cfgs = {
            "SSIM_B":lambda:SSIM(data_range=1.0)(predB, gtB),
            "SSIM_C":lambda:SSIM(data_range=1.0)(predC, gtC),
            "SSIM":lambda:(SSIM(data_range=1.0)(predB, gtB) + SSIM(data_range=1.0)(predC, gtC)) / 2,
            "SSIMPIQ":lambda:(piq.ssim(predB, gtB, data_range=1.0) + piq.ssim(predC, gtC, data_range=1.0))/2,
            "PSNR_B":lambda:PSNR(data_range=1.0)(predB, gtB),
            "PSNR_C":lambda:PSNR(data_range=1.0)(predC, gtC),
            "PSNR":lambda:(PSNR(data_range=1.0)(predB, gtB) + PSNR(data_range=1.0)(predC, gtC)) / 2,
            "PSNRPIQ":lambda:(piq.psnr(predB, gtB, data_range=1.0) + piq.psnr(predC, gtC, data_range=1.0))/2,
            "LPIPS_B":lambda:LPIPS()(predB, gtB),
            "LPIPS_C":lambda:LPIPS()(predC, gtC),
            "LPIPS":lambda:(LPIPS()(predB, gtB) + LPIPS()(predC, gtC)) / 2,
            "ACC":lambda:(ACC(num_classes=5, task='multiclass')(predB, classB)+ACC(num_classes=5, task='multiclass')(predC, classC))/2,
            "ACC_run":lambda:(ACC_run(num_classes=5, task='multiclass')(predB, classB)+ACC_run(num_classes=5, task='multiclass')(predC, classC))/2,
            "ACC_walk_run":lambda:(ACC_walk_run(num_classes=10, task='multiclass')(predB, classB)+ACC_walk_run(num_classes=10, task='multiclass')(predC, classC))/2
        }

        for metric in self.metric_list:
            assert metric in metrics_cfgs, f"The Metric '{metric}' has not been defined."
            results[metric] = metrics_cfgs[metric]().item()

        return results

    def reset(self):
        """
        重置所有存储的预测、分数和目标。
        """
        self.pred_imgs_B_libs = []
        self.pred_imgs_C_libs = []
        self.gt_B_libs = []
        self.gt_C_libs = []
        self.class_B_libs = []
        self.class_C_libs = []