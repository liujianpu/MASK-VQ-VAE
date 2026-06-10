import os, torch
from PIL import Image
from libs.logger import DualLogger
from pathlib import Path
import torch.nn as nn
from libs.metric import metric
import numpy as np
import pdb

class base_model(nn.Module):
    def __init__(self, parser):
        super().__init__()
        self.metric = metric(parser)
        self.logger = DualLogger(parser)

        for key, value in vars(parser).items():
            exec(f"self.{key} = value")

        self.loss_dict = dict()
        self.results_dict = dict()
        self.best_weight = dict()
        self.final_weight = dict()

    def train(self, train_dataloader, test_dataloader):

        raise NotImplementedError

    def test(self, train_dataloader, test_dataloader):

        raise NotImplementedError


    def message(self, current_epoch):
        if self.phase == "train":
            primary_best_result = max([v[self.primary_metrics] for v in self.results_dict.values()])
            primary_current_result = self.results_dict['epoch'+str(current_epoch)][self.primary_metrics]
            self.best_trigger = False if not primary_best_result ==  primary_current_result else True
            if self.best_trigger: self.best_epoch = current_epoch

            # 定义 train 阶段的消息模板
            train_message_print = (
                f"Epoch : {current_epoch + 1}/{self.epochs}, " +
                "".join([f"Train {loss}: {self.loss_dict['epoch' + str(current_epoch)][loss]:.4f}, " for loss in self.loss_list]) +
                f"Current {self.primary_metrics}: {primary_current_result:.4f}, The best {self.primary_metrics}: {primary_best_result:.4f}"
            )

            train_message_log = (
                f"Epoch : {current_epoch + 1}/{self.epochs}, " +
                "".join([f"\n \t Train {loss}: {self.loss_dict['epoch' + str(current_epoch)][loss]:.4f}, " for loss in self.loss_list]) +
                "".join([  
                    f"\n \t Current {aff_m}: {self.results_dict['epoch' + str(current_epoch)][aff_m]:.4f}, "
                    f"The best {aff_m}: {max([v[aff_m] for v in self.results_dict.values()]):.4f}"
                    for aff_m in self.Affiliated_metrics
                ])
            )

        else:
            assert isinstance(current_epoch, dict), "[Error] In testing phase, the results should be a dictionary."
            results = current_epoch

            # 定义 test 阶段的消息模板
            test_message_print = (
                f"Epoch : {self.phase}/{self.phase}, "
                f"Testing {self.primary_metrics}: {results[self.primary_metrics]:.4f}"
            )

            test_message_log = (
                f"Epoch : {self.phase}/{self.phase}"
                "".join([  
                    f", \n \t Testing {aff_m}: {results[aff_m]:.4f}"
                    for aff_m in self.Affiliated_metrics
                ])
            )

        # 根据 self.phase 选择适当的消息模板
        Main_message_print = train_message_print if self.phase == "train" else test_message_print
        Main_message_log = train_message_log if self.phase == "train" else test_message_log

        # 直接输出
        self.logger.write(Main_message_print, Main_message_log)

    def save_weights(self, current_epoch):
        if not self.weight_cfgs['save_weight']:
            return

        if self.best_trigger:
            for net_name in self.net_dict:
                net = getattr(self, net_name)
                self.best_weight = {
                    net_name : net.state_dict()
                }

        if current_epoch + 1 == self.epochs:

            for net_name in self.net_dict:
                net = getattr(self, net_name)
                self.final_weight = {
                    net_name: net.state_dict()
                }
            print('best权重存放位置是：',self.output_dir)
            torch.save(self.best_weight, os.path.join(self.output_dir, f"model_best.pth"))
            torch.save(self.final_weight, os.path.join(self.output_dir, f"model_final.pth"))


    def weights_init(self):
        if self.phase == "train" and self.weight_cfgs['load_weight'] is True:
            print("[Info] In 'train' phase, the load_weight trigger is set to True, which means the model will be executed in the pre-training mode.")

        if self.phase == "test":
            assert self.weight_cfgs['load_weight'] is True, "[Error] In 'test' phase, load_weight must be True."
            assert self.weight_cfgs['weight_loadpath'] is not None, f"[Error] Weight file not found: {self.weight_cfgs['weight_loadpath']}." #assert: 权重文件路径必须存在

        # assert 所有 init_list 都必须存在于 net_dict 中
        assert set(self.init_list).issubset(set(self.net_dict)), \
            f"[Error]  Variable '{set(self.init_list) - set(self.net_dict)}' not found in self.net_dict."   

        if self.weight_cfgs['load_weight']:
            state_dict = torch.load(self.weight_cfgs['weight_loadpath'], map_location = self.device, weights_only=True)
            for module in self.init_list:
                assert module in state_dict.keys(), f"[Error] '{module}' not found in state_dict from: {self.weight_cfgs['weight_loadpath']}."
                model = getattr(self, module)
                model.load_state_dict(state_dict[module])
                print(f"[Info] Loaded weights for '{module}' from '{self.weight_cfgs['weight_loadpath']}'")
        else:
            print(f"The model has not initialized by any pre-trained weights.")


    def save_images(self, current_epoch, img_mix_libs,pred_imgs1_dict,pred_imgs2_dict,gt_B_dict,gt_C_dict):
        if not self.img_cfgs['save_imgs']:
            return

        if self.best_trigger:
            self.best1_images = pred_imgs1_dict
            self.best2_images = pred_imgs2_dict
        if current_epoch + 1 == self.epochs:
            # 构造保存路径
            base_dir = Path(os.path.join(self.output_dir)) /  "imgs"
            (base_dir / "best1").mkdir(parents=True, exist_ok=True)
            (base_dir / "best2").mkdir(parents=True, exist_ok=True)
            (base_dir / "mix").mkdir(parents=True, exist_ok=True)
            (base_dir / "final1").mkdir(parents=True, exist_ok=True)
            (base_dir / "final2").mkdir(parents=True, exist_ok=True)
            (base_dir / "gt1").mkdir(parents=True, exist_ok=True)
            (base_dir / "gt2").mkdir(parents=True, exist_ok=True)
            self.best1_images = torch.cat(self.best1_images,dim=0)
            self.best2_images = torch.cat(self.best2_images,dim=0)
            img_mix_dict = torch.cat(img_mix_libs,dim=0)
            pred_imgs1_dict = torch.cat(pred_imgs1_dict,dim=0)
            pred_imgs2_dict = torch.cat(pred_imgs2_dict,dim=0)
            gt_B_dict = torch.cat(gt_B_dict,dim=0)
            gt_C_dict = torch.cat(gt_C_dict,dim=0)
            # 保存图片
            self.save_dict_to_folder(self.best1_images, base_dir / "best1", "best1")
            self.save_dict_to_folder(self.best2_images, base_dir / "best2", "best2")
            self.save_dict_to_folder(img_mix_dict, base_dir / "mix", "mix")
            self.save_dict_to_folder(pred_imgs1_dict, base_dir / "final1", "final1")
            self.save_dict_to_folder(pred_imgs2_dict, base_dir / "final2", "final2")
            self.save_dict_to_folder(gt_B_dict, base_dir / "gt1", "gt1")
            self.save_dict_to_folder(gt_C_dict, base_dir / "gt2", "gt2")
            print("Images saved.")


    def save_dict_to_folder(self, image_tensor, folder, tag):
        folder.mkdir(parents=True, exist_ok=True)
        image_tensor = image_tensor.detach().cpu()  # [B, C, H, W]
        for i in range(image_tensor.size(0)):
            img = image_tensor[i].numpy()
            if img.shape[0] == 1:  # grayscale → RGB
                img = np.tile(img, (3, 1, 1))
            # img = (np.transpose(img, (1, 2, 0)) + 1) / 2.0 * 255.0  #归一化存图方式
            img = (np.transpose(img, (1, 2, 0))) * 255.0
            img = np.clip(img, 0, 255).astype(np.uint8)
            Image.fromarray(img).save(folder / f"{tag}_{i}.png")

    def load_weights(self):
        for i in range(len(self.net_dict["name"])):
            if self.args.weight_path == "None":
                weight_dir = os.path.join(self.oufdir, "weight")  ########changed
                weight_dir = os.path.join(weight_dir, self.net_dict["name"][i] + "_" + self.args.test_weight_choose + ".pth") if self.args.test_weight_choose == "best" or self.args.test_weight_choose == "final" else os.path.join(weight_dir, self.net_dict["name"][i] + "_current.pth")
            else:
                weight_dir = self.args.weight_path
            self.pretrain_dict = torch.load(weight_dir)
            self.net_dict["network"][i].load_state_dict(self.pretrain_dict["net_params"])

    def save_loggin_print(self, current_epoch, metric_cluster, best):
        self.final_epoch_trigger = True if current_epoch == self.args.epochs else False
        if self.args.control_print or self.args.control_save:
            self.vis.loggin( metric_cluster, current_epoch, best, self.indicator_for_best)
        if self.args.control_save:
            self.vis.save()
        # if self.args.control_print:
        #     self.vis.output()
        if self.final_epoch_trigger and self.args.control_save:
            self.vis.plot_menu(best)

    def save_logs_results(self, parser):
        """
        @Args: 保存权重和生成图
        """
        self.makedirs(os.path.join(self.outf, "GAN_image", self.model_name, "logs"))
        self.makedirs(os.path.join(self.outf, "GAN_image", self.model_name, "results"))

        self.log_dir = os.path.join(self.outf, "GAN_image", self.model_name, "logs", self.model_name)
        self.res_dir = os.path.join(self.outf,"GAN_image",self.model_name,"results",self.model_name)

        # parser.add_args({"--log_dir": self.log_dir, "--res_dir": self.res_dir})

        self.makedirs(self.log_dir)
        self.makedirs(self.res_dir)
        self.makedirs(os.path.join(self.res_dir, self.dataset, "generate"))

    def print_losses(self, epoch, d_loss, g_loss, other_loss):
        self.vis.print_current_losses(epoch, d_loss, g_loss, other_loss)

    def load_model(self, networks, opts):
        if self.args.weight_path == "None":
            weight_dir = (os.path.join(self.args.log_dir, "model_" + self.args.test_weight_choose + ".pth")if self.args.test_weight_choose == "best" or self.args.test_weight_choose == "final" else os.path.join(self.args.log_dir, "model_current.pth"))
        else:
            weight_dir = self.args.weight_path

        checkpoint = torch.load(weight_dir, map_location="cpu")

        for name, net in networks.items():
            if net != None:
                net.load_state_dict(checkpoint[name + "_state_dict"])
            networks[name] = net

        for name, opt in opts.items():
            if opt != None:
                opt.load_state_dict(checkpoint[name.lower() + "_optimizer"]) 
            opts[name] = opt
        print(
            "=> loaded checkpoint '{}' (epoch {})".format(
                weight_dir, checkpoint["epoch"]
            )
        )
        return checkpoint["epoch"], networks, opts

    def load_model_interval(self, networks, opts):
        if self.args.weight_path == "None":
            weight_dir = (os.path.join(self.args.log_dir, "model_" + str(self.args.test_epoch) + ".pth"))
        else:
            weight_dir = self.args.weight_path

        checkpoint = torch.load(weight_dir, map_location="cpu")

        for name, net in networks.items():
            if net != None:
                net.load_state_dict(checkpoint[name + "_state_dict"])
            networks[name] = net

        for name, opt in opts.items():
            if opt != None:
                opt.load_state_dict(checkpoint[name.lower() + "_optimizer"]) 
            opts[name] = opt
        print(
            "=> loaded checkpoint '{}' (epoch {})".format(
                weight_dir, checkpoint["epoch"]
            )
        )
        return checkpoint["epoch"], networks, opts

    def save_model(self, epoch, networks, opts):
        if self.args.control_save_end:
            if self.best_trigger or self.final_epoch_trigger:
                with torch.no_grad():
                    save_dict = {}
                    save_dict["epoch"] = epoch + 1
                    for name, net in networks.items():
                        if not net == None:
                            save_dict[name + "_state_dict"] = net.state_dict()
                    for name, _ in opts.items():
                        save_dict[name.lower() + "_optimizer"] = opts[name].state_dict()
                    torch.save(save_dict, os.path.join(self.args.log_dir, "model_current.pth"))

                    if self.best_trigger:
                        cmd = "cp {}/model_current.pth {}/model_best.pth".format(self.args.log_dir, self.args.log_dir)
                        os.system(cmd)
                        #cp命令用来将一个或多个源文件或者目录复制到指定的目的文件或目录

                    if self.final_epoch_trigger:
                        cmd = "mv {}/model_current.pth {}/model_final.pth".format(self.args.log_dir, self.args.log_dir)
                        os.system(cmd)
                        # mv命令用来对文件或目录重新命名，或者将文件从一个目录移到另一个目录中

    def save_model_interval(self, epoch, networks, opts):
        if self.args.control_save_end:
            if self.best_trigger or self.final_epoch_trigger:
                with torch.no_grad():
                    save_dict = {}
                    save_dict["epoch"] = epoch + 1
                    for name, net in networks.items():
                        if not net == None:
                            save_dict[name + "_state_dict"] = net.state_dict()
                    for name, _ in opts.items():
                        save_dict[name.lower() + "_optimizer"] = opts[name].state_dict()
                    torch.save(save_dict, os.path.join(self.args.log_dir, "model_"+str(epoch)+".pth"))


    def save_img(self, img, path):
        self.vis.imsave(img, path)

    def save_result_img(self, current_epoch, networks, opts, metric_cluster,embedding, real,lossdict, model_layer_list=None):  #多两个参数 embedding, real, mgy
        self.final_epoch_trigger = True if current_epoch == self.epochs else False
        if self.args.control_save_img_type is not None:
            #########记录每个epoch的非曲线metric值###########
            def get_metric_log():
                metric_name = self.args.metric
                for i in range(len(metric_name)):
                    if current_epoch == 1:
                        self.metricdic[metric_name[i]] = []
                    self.metricdic[metric_name[i]].append(metric_cluster.get_metric([metric_name[i]])[0])
            if metric_cluster is not None:
                if current_epoch != "test" and "metricepoch" in self.args.control_save_img_type:
                    if (current_epoch-1) % self.args.test_interval == 0:
                        get_metric_log()
            
                ############################################
                if "t-SNE" in self.args.control_save_img_type:  #######最优，多一个指标
                    self.vis.save_embedding(embedding, real, self.res_dir, self.args.pic_name)
                if self.final_epoch_trigger:  ####最后
                    if "lossepoch" in self.args.control_save_img_type:
                        self.vis.save_lossepochimg(lossdict, self.res_dir)
                    if "metricepoch" in self.args.control_save_img_type:
                        self.vis.save_metricepochimg(self.metricdic, self.res_dir)
                if self.final_epoch_trigger or current_epoch == "test":  #####最后或test
                    if self.final_epoch_trigger:
                        _, self.networks, self.opts = self.load_model(networks, opts)
                    if "attentionmap" in self.args.control_save_img_type:
                        self.vis.save_attentionmap(model_layer_list, self.res_dir, image_size=self.args.img_size)
                    if "featuremap" in self.args.control_save_img_type:
                        self.vis.save_featuremap(model_layer_list, self.res_dir, image_size=self.args.img_size)
                    if "filter" in self.args.control_save_img_type:
                        self.vis.save_filter(model_layer_list, self.res_dir)
        if self.args.control_monitor and current_epoch != "test":  ######实时,不要更改顺序
            self.vis.monitor(self.viz, current_epoch, lossdict, metric_cluster)


    def makedirs(self, path):
        if not os.path.exists(path):
            os.makedirs(path)

    def check_args(self):
        """
        @Args: 对于A域和B域的转换，创建对应的文件夹，fakeA/fakeB保存的是生成图，realA/realB保存的是与生成图尺寸匹配的原图（计算指标时需要尺寸一致）
        """
        # self.makedirs(os.path.join(self.res_dir, self.args.dataset, "realA"))
        # self.makedirs(os.path.join(self.res_dir, self.args.dataset, "realB"))
        # self.makedirs(os.path.join(self.res_dir, self.args.dataset, "fakeA"))
        # self.makedirs(os.path.join(self.res_dir, self.args.dataset, "fakeB"))
        # self.makedirs(os.path.join(self.res_dir, self.args.dataset, "fakeBthred"))
        # self.makedirs(os.path.join(self.res_dir, self.args.dataset, "fakeAthred"))
        self.makedirs(os.path.join(self.res_dir, self.dataset, "generate"))
        
    def save_args(self):  ###########保存opt参数
        args_dir = self.args.log_dir
        if not os.path.exists(args_dir):
            os.makedirs(args_dir)
        with open(os.path.join(args_dir, "options.txt"), "w", newline="\n") as file:
            file.seek(0)
            file.truncate()
            for arg, content in self.args.__dict__.items():
                file.write("{}:{},\n".format(arg, content))

