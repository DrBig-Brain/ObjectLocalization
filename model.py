import torch.nn as nn
import torchvision
vgg16 = torchvision.models.vgg16(pretrained=True)

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = vgg16.features
        self.flat = nn.Flatten()
        self.dense = nn.Linear(25088,512)
        self.class_head = nn.Linear(512,3)
        self.box_head = nn.Linear(512,4)
    def forward(self,x):
        x = self.conv(x)
        x = self.flat(x)
        x = nn.functional.relu(self.dense(x))
        class_out = self.class_head(x)
        box_out = self.box_head(x)

        return class_out, box_out
