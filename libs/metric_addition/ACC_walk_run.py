import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
import torchmetrics
import pdb
class ACC_walk_run(nn.Module):
    def __init__(self, num_classes=10, task='multiclass'):
        super().__init__()
        self.classifier = Yang2019person_network(nums=num_classes, nc=3)
        weights_path = "libs/metric_addition/yang_best_walk_run.pth"
        state_dict = torch.load(weights_path, map_location='cpu',weights_only=True)
        model_state_dict = state_dict['model']
        self.classifier.load_state_dict(model_state_dict)
        for param in self.classifier.parameters():
            param.requires_grad = False
        self.classifier.eval()
        self.resize = transforms.Resize((128, 128))
        self.num_classes = num_classes

    def forward(self, pred, label):
        with torch.no_grad():
            pred = self.resize(pred)
            logit = self.classifier(pred)
            score = F.softmax(logit, dim=1)
            acc = torchmetrics.functional.classification.multiclass_accuracy(score, label, num_classes=self.num_classes, top_k=1)
        return acc


def sgap(x):
    s = torch.mean(x, dim=-3)
    s = s.view(s.size(0),1,s.size(1),s.size(2))
    return s

def agap(x):
    s = torch.mean(x, dim=-2)
    s = s.view(s.size(0),s.size(1),1,s.size(2))
    return s

def bgap(x):
    s = torch.mean(x, dim=-1)
    s = s.view(s.size(0),s.size(1),s.size(2),1)
    return s

def cgap(x):
    s = torch.mean(x, dim=-4)
    s = s.view(1,s.size(0),s.size(1),s.size(2))
    return s

def gap(x):
    # input x [n, c, h, w]
    # output l [n, c]
    s = torch.mean(x, dim=-1)
    s = torch.mean(s, dim=-1)
    return s

class Yang2019person_network(nn.Module):
    def __init__(self,nums,nc):
        super().__init__()
        self.c = 16
        self.layer1 = nn.Sequential(nn.Conv2d(nc,64,kernel_size=3 ,padding = 1),
                                 nn.ReLU(),
                                 nn.MaxPool2d(4))
        self.layer2 = nn.Sequential(nn.Conv2d(64,128,kernel_size=3,padding = 1),
                                 nn.ReLU(),
                                 nn.MaxPool2d(4))
        self.layer3 = nn.Sequential(nn.Conv2d(128,256,kernel_size=3),
                                 nn.ReLU(),
                                 nn.MaxPool2d(4))

        self.senet_1 = nn.Sequential(
            nn.Sigmoid(),
            )
        self.senet_2 = nn.Sequential(
            nn.Sigmoid(),
            )
        self.senet_3 = nn.Sequential(
            nn.Sigmoid(),
            )

        self.classifier = nn.Sequential(
            nn.Dropout(),
            nn.Linear(448,nums),#1280
            #nn.ReLU(inplace=True),
            #nn.Dropout(),
            #nn.Linear(96,7),
            )
        # self.classifier = nn.Sequential(
        #     nn.Dropout(),
        #     nn.Linear(736,self.o),#1280
        #     #nn.ReLU(inplace=True),
        #     #nn.Dropout(),
        #     #nn.Linear(96,7),
        #     )

    def forward(self,x):
        x = self.layer1(x)
        x_s1 = sgap(x)
        # x_s1 = self.senet_1(x_s1)
        x_a1 = agap(x)
        # x_a1 = self.senet_1(x_a1)
        x_b1 = bgap(x)
        # x_b1 = self.senet_1(x_b1)
        x_c1 = cgap(x)
        # x_c1 = self.senet_1(x_c1)
        # x_f1 = x_f1.view(x_f1.size(0),x_f1.size(1),1,1)
        x_cp1 = x_b1 * x *x_a1 * x_c1 * x_s1
        x_cp1 = self.senet_1(x_cp1)


        x = self.layer2(x)
        x_s2 = sgap(x)
        # x_s2 = self.senet_2(x_s2)
        x_a2 = agap(x)
        # x_a2 = self.senet_2(x_a2)
        x_b2 = bgap(x)
        # x_b2 = self.senet_2(x_b2)
        x_c2 = cgap(x)
        # x_c2 = self.senet_2(x_c2)
        # x_f2 = x_f2.view(x_f2.size(0),x_f2.size(2),2,2)
        x_cp2 = x_b2 * x *x_a2 * x_c2 * x_s2
        x_cp2 = self.senet_2(x_cp2)

        x = self.layer3(x)
        x_s3 = sgap(x)
        # x_s3 = self.senet_3(x_s3)
        x_a3 = agap(x)
        # x_a3 = self.senet_3(x_a3)
        x_b3 = bgap(x)
        # x_b3 = self.senet_3(x_b3)
        x_c3 = cgap(x)
        # x_c3 = self.senet_3(x_c3)
        # x_f3 = x_f3.view(x_f3.size(0),x_f3.size(3),3,3)
        x_cp3 = x_b3 * x *x_a3 * x_c3 * x_s3
        x_cp3 = self.senet_3(x_cp3)

        xg1=gap(x_cp1)
        xg2=gap(x_cp2)
        xg3=gap(x_cp3)
        data = torch.cat([xg1, xg2, xg3], dim=1)

        out = self.classifier(data)
        return out