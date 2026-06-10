from PIL import Image
import os, random
import torch
from torch.utils.data import Dataset
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

class data:
    def __init__(self, cfgs):
        self.args = cfgs
        exec("""{}""".format(self.transform_all("train")))
        exec("""{}""".format(self.transform_all("test")))
        if self.args.dataset == 'radar' or self.args.dataset == 'radar_person_run' or self.args.dataset == 'radar_person_walk_run' or self.args.dataset == 'radar2':
            self.train_dataset =RadarDataset(os.path.join(self.args.data_path, self.args.dataset, "train"), transform = self.transform_train,dataname = self.args.dataset)
            self.test_dataset = RadarDataset(os.path.join(self.args.data_path, self.args.dataset, "test"), transform=self.transform_test, dataname = self.args.dataset)
        else:
            self.train_dataset = SplitDataset(os.path.join(self.args.data_path, self.args.dataset, "train"),self.args.pic1_root,self.args.pic2_root, transform = self.transform_train, mode_str = 'train')
            self.test_dataset = SplitDataset(os.path.join(self.args.data_path, self.args.dataset, "test"),self.args.pic1_root,self.args.pic2_root, transform=self.transform_test, mode_str = 'test')
        
    def transform_all(self, mode_str):
        methods = {
                #    "center_crop": f"CenterCrop(({self.args.CS}, {self.args.CS}))"
                   }

        transform_statement = """self.transform_""" + mode_str + """= transforms.Compose(["""

        if mode_str == "train" and hasattr(self.args, 'aug_methods'):
            for tran in self.args.aug_methods:
                transform_statement += f"transforms.{methods[tran]},"""

        transform_statement += "transforms.Resize((self.args.input_size,self.args.input_size), Image.BICUBIC), transforms.ToTensor()"

        return transform_statement + "])"

    def get_data(self):
        self.train_loader = DataLoader(self.train_dataset,batch_size=self.args.batchsize, shuffle=True, pin_memory=True,drop_last=True)
        self.test_loader = DataLoader(self.test_dataset, batch_size=self.args.batchsize, shuffle=False, pin_memory=True)
        return self.train_loader, self.test_loader

class SplitDataset(Dataset):
    def __init__(self, data_root,pic1_root,pic2_root, transform = None, mode_str = 'train'):
        super().__init__()
        self.data_root = data_root
        self.pic1_root = pic1_root
        self.pic2_root = pic2_root
        self.transform = transform
        self.mode_str = mode_str
        self.gt1_libs = []
        self.gt2_libs = []

        self.image1_root = sorted(os.listdir(os.path.join(data_root, self.pic1_root)))
        self.image2_root = sorted(os.listdir(os.path.join(data_root, self.pic2_root)))
        for i in range(len(self.image1_root)):
            self.gt1 = Image.open(os.path.join(self.data_root, self.pic1_root, self.image1_root[i])).convert('RGB')
            self.gt2 = Image.open(os.path.join(self.data_root, self.pic2_root, self.image2_root[i])).convert('RGB')
            self.gt1_libs.append(self.gt1)
            self.gt2_libs.append(self.gt2)

    def __len__(self):
        return len(self.image1_root)

    def __getitem__(self, index):
        if self.mode_str == 'train':
            rand_idx = random.randint(0, len(self.image1_root) - 1)
        else:#test 时，
            rand_idx = index
        gt1 = self.gt1_libs[rand_idx]
        gt2 = self.gt2_libs[rand_idx]
        if self.transform:
            gt1 = self.transform(gt1)
            gt2 = self.transform(gt2)
        img_imput, gt1, gt2, alpha1,alpha2 = self.mixture(gt1, gt2, self.mode_str)

        return img_imput,gt1, gt2, alpha1, alpha2, rand_idx, rand_idx
    
    def mixture(self,img1, img2, mode_str):
        ALPHA_MAX = 0.6
        ALPHA_MIN = 0.4
        if mode_str == 'train':
            # alpha ~ uniform(ALPHA_MIN, ALPHA_MAX)
            alpha1 = random.random() * (ALPHA_MAX - ALPHA_MIN) + ALPHA_MIN
            alpha1 = torch.tensor(alpha1, dtype=torch.float32)
            alpha2 = 1 - alpha1
            gt1 = img1 * alpha1
            gt2 = img2 * alpha2
            img_mix = gt1 + gt2
        elif mode_str == 'test':
            alpha1 = 0.5
            alpha1 = torch.tensor(alpha1, dtype=torch.float32)
            alpha2 = 1 - alpha1
            gt1 = img1 * alpha1
            gt2 = img2 * alpha2
            img_mix = gt1 + gt2
        return img_mix, gt1, gt2, alpha1, alpha2#注意gt1，gt2不是原图，而是原图乘以alpha倍数后的
    
class RadarDataset(Dataset):
    def __init__(self, data_root, transform = None,dataname = 'radar'):
        self.data_root = data_root
        self.transform = transform
        self.dataname = dataname
        # 动作类别到标签的映射
        # self.action_to_idx = {
        #     'climb': 0,
        #     'jump': 1,
        #     'kickball': 2,
        #     'run': 3,
        #     'sit': 4,
        #     'walk': 5
        # }
        if self.dataname == 'radar' or self.dataname == 'radar2':
            self.action_to_idx = {
                '02_01': 0,
                '08_06': 1,
                '16_15': 2,
                '35_09': 3,
                '37_01': 4
            }
        elif self.dataname == 'radar_person_run':
            self.action_to_idx = {
                '02_03': 0,
                '09_11': 1,
                '16_56': 2,
                '35_21': 3,
                '35_25': 4
            }
        elif self.dataname == 'radar_person_walk_run':
            self.action_to_idx = {
                '02_01': 0,
                '02_03': 1,
                '08_06': 2,
                '09_11': 3,
                '16_15': 4,
                '16_56': 5,
                '35_09': 6,
                '35_21': 7,
                '35_25': 8,
                '37_01': 9
            }
        # 加载所有单动作图像到内存 {filename: (label, image)}
        self.single_map = {}
        single_dir = os.path.join(self.data_root, 'single')
        for action in self.action_to_idx:
            label = self.action_to_idx[action]
            action_path = os.path.join(single_dir, action)
            for filename in sorted(os.listdir(action_path)):
                img = Image.open(os.path.join(action_path, filename)).convert('RGB')
                self.single_map[filename] = (label, img)
        # 加载所有组合图像及其对应的两个单动作文件名
        self.mix_samples = []
        mix_dir = os.path.join(self.data_root, 'mix')
        for subdir in sorted(os.listdir(mix_dir)):
            mix_subdir_path = os.path.join(mix_dir, subdir)
            for filename in sorted(os.listdir(mix_subdir_path)):
                mix_img = Image.open(os.path.join(mix_subdir_path, filename)).convert('RGB')
                # 解析文件名（假设已清洗，格式为 part1-part2_angle...）
                part1, part2_and_angle = filename.split('-', 1)
                part2, angle_part = part2_and_angle.split('_angle', 1)
                gt1_fn = f"{part1}_angle{angle_part}"
                gt2_fn = f"{part2}_angle{angle_part}"
                self.mix_samples.append((mix_img, gt1_fn, gt2_fn))
    def __len__(self):
        return len(self.mix_samples)

    def __getitem__(self, idx):
        alpha1 = torch.tensor(0.5, dtype=torch.float32)
        alpha2 = 1 - alpha1
        mix_img, gt1_fn, gt2_fn = self.mix_samples[idx]
        label1, gt1_img = self.single_map[gt1_fn]
        label2, gt2_img = self.single_map[gt2_fn]

        if self.transform:
            mix_img = self.transform(mix_img)
            gt1_img = self.transform(gt1_img)
            gt2_img = self.transform(gt2_img)

        return mix_img, gt1_img, gt2_img,alpha1,alpha2, label1, label2