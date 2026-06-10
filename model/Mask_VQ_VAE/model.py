import torch
import torch.nn as nn
from tqdm import tqdm
from libs.metric import metric
from libs.base_model import base_model
from model.Mask_VQ_VAE.networks import VQVAE_DualOutput
from model.Mask_VQ_VAE.loss import DualOutputLoss

class Mask_VQ_VAE(base_model):
    def __init__(self,parser):
        super().__init__(parser)

        self.model = VQVAE_DualOutput(in_channels =self.input_nc,hidden_dim=self.hidden_dim,
                                      num_residual=self.num_residual,num_embeddings=self.num_embeddings,
                                      embedding_dim=self.embedding_dim,commitment_cost=self.commitment_cost,
                                      use_color_mask=self.color_mask).to(self.device)

        self.criterion = DualOutputLoss(self.alpha, self.beta, self.gamma,self.delta).to(self.device)

        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.lr, betas=(0.9, 0.999))
        
        self.net_dict = ["model"]
        self.loss_list = ["recon_loss","vq_loss","mask_loss"]

        self.weights_init() if self.weight_cfgs["load_weight"] else None

    def train(self, train_loader, test_loader):
        for epoch in range(0, self.epochs):
            self.loss_dict["epoch"+str(epoch)] = self.train_epoch(train_loader)
            if (self.train_with_test) and (epoch%self.test_interval==0 or epoch == self.epochs-1):
                self.results_dict["epoch"+str(epoch)], img_mix_libs,pred_imgs1_dict,pred_imgs2_dict,gt_B_dict,gt_C_dict = self.test(train_loader, test_loader)
                self.metric.reset()
            self.message(epoch)   
            self.save_weights(epoch)
            self.save_images(epoch, img_mix_libs, pred_imgs1_dict, pred_imgs2_dict,gt_B_dict,gt_C_dict)

    def test(self, train_loader, test_loader):
        with torch.no_grad():
            self.model.eval()
            img_mix_libs = []
            pred_imgs_B = []
            pred_imgs_C = []
            gt_B_libs = []
            gt_C_libs = []
            for data in tqdm(test_loader, total=len(test_loader), leave=False):
                img_mix,gt_B,gt_C,alpha1,alpha2,class_B,class_C = data
                img_mix = img_mix.to(self.device)
                gt_B = gt_B.to(self.device)
                gt_C = gt_C.to(self.device)
                fake_B, fake_C, _ = self.model(img_mix)
                fake_B = fake_B.clamp(0, 1)
                fake_C = fake_C.clamp(0, 1)
                img_mix_libs.append(img_mix)
                pred_imgs_B.append(fake_B)
                pred_imgs_C.append(fake_C)
                gt_B_libs.append(gt_B)
                gt_C_libs.append(gt_C)
                self.metric(fake_B, fake_C,gt_B,gt_C,class_B,class_C)
        results = {key: value for key, value in self.metric.print_results().items()}
        return results, img_mix_libs,pred_imgs_B,pred_imgs_C,gt_B_libs,gt_C_libs if self.phase == "train" else self.message(results)

    def train_epoch(self, data_loader):
        self.model.train()
        total_recon_loss = 0
        total_vq_loss = 0
        total_mask_loss = 0
        total_loss = 0
        for data in tqdm(data_loader, total=len(data_loader), leave=False):
            img_mix,gtB,gtC,alpha1,alpha2,class_B,class_C = data
            img_mix = img_mix.to(self.device)
            gtB = gtB.to(self.device)
            gtC = gtC.to(self.device)
            output1, output2, vq = self.model(img_mix)
            total_loss,recon_loss,vq_loss,mask_loss = self.criterion(output1, output2, vq,gtB, gtC)
            # 反向传播
            self.optimizer.zero_grad()
            total_loss.backward()
            self.optimizer.step()
            total_recon_loss += recon_loss.detach().item()
            total_vq_loss += vq_loss.detach().item()
            total_mask_loss += mask_loss.detach().item()

        loss_results = {self.loss_list[0] : total_recon_loss/len(data_loader),
                        self.loss_list[1] : total_vq_loss/len(data_loader),
                        self.loss_list[2] : total_mask_loss/len(data_loader)}
        return loss_results
