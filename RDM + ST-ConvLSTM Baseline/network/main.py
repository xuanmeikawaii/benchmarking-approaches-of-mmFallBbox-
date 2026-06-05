import os

import numpy as np
import sklearn.model_selection
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from PIL import Image
from sklearn.metrics import accuracy_score
from torch.optim.lr_scheduler import StepLR
from torchvision import models

from convlstm import *


class rv_dataset(torch.utils.data.Dataset):
    def __init__(self,data_path,filelist):
        super(rv_dataset,self).__init__()
        self.data_path=data_path
        self.filelist=filelist

    def comframe(self,data):#补空帧
        if data.shape[0]<41: 
            temp=np.zeros((41-data.shape[0],data.shape[1],data.shape[2]),dtype=np.float64)
            data=np.append(data,temp,axis=0)
        return data

    def __getitem__(self,index):
        filename=self.filelist[index]
        filename=os.path.join(self.data_path,filename)
        data=np.load(filename)
        data=self.comframe(data)
        data=data[0:40,:,:]

        data=torch.from_numpy(data.copy()).float()
        data.unsqueeze_(1)


        labels=filename.split('_')[0].split('/')[-1]
        label_to_index={'fall':1,'notfall':0}
        labels=label_to_index[labels]

        return data,labels   #2333

    def __len__(self):
        return len(self.filelist)

class EncoderCNN(nn.Module):
    def __init__(self, img_x=128, img_y=64, in_channels=1,fc_hidden1=1024, drop_p=0.5, CNN_embed_dim=512):
        super(EncoderCNN, self).__init__()

        self.img_x = img_x
        self.img_y = img_y
        self.in_channels = in_channels
        self.CNN_embed_dim = CNN_embed_dim

        # CNN architechtures
        self.ch1, self.ch2, self.ch3 = 8, 16, 32
        self.k1, self.k2, self.k3 = (3, 3), (3, 3), (3, 3)   # 2d kernal size
        self.s1, self.s2, self.s3 = (2, 2), (2, 2), (2, 2)   # 2d strides
        self.pd1, self.pd2, self.pd3 = (0, 0), (0, 0), (0, 0)  # 2d padding

        # conv2D output shapes
        self.conv1_outshape = self.conv2D_output_size((self.img_x, self.img_y), self.pd1, self.k1, self.s1)  # Conv1 output shape
        self.conv2_outshape = self.conv2D_output_size(self.conv1_outshape, self.pd2, self.k2, self.s2)
        self.conv3_outshape = self.conv2D_output_size(self.conv2_outshape, self.pd3, self.k3, self.s3)

        # fully connected layer hidden nodes
        self.fc_hidden1 = fc_hidden1
        self.drop_p = drop_p

        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels=self.in_channels, out_channels=self.ch1, kernel_size=self.k1, stride=self.s1, padding=self.pd1),
            nn.BatchNorm2d(self.ch1, momentum=0.01),
            nn.ReLU(inplace=True),   
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(in_channels=self.ch1, out_channels=self.ch2, kernel_size=self.k2, stride=self.s2, padding=self.pd2),
            nn.BatchNorm2d(self.ch2, momentum=0.01),
            nn.ReLU(inplace=True),
        )

        self.conv3 = nn.Sequential(
            nn.Conv2d(in_channels=self.ch2, out_channels=self.ch3, kernel_size=self.k3, stride=self.s3, padding=self.pd3),
            nn.BatchNorm2d(self.ch3, momentum=0.01),
            nn.ReLU(inplace=True),
        )
        
        self.fc1 = nn.Linear(self.ch3 * self.conv3_outshape[0] * self.conv3_outshape[1],  self.CNN_embed_dim)   # fully connected layer, output k classes
    def conv2D_output_size(self, img_size, padding, kernel_size, stride):
        # compute output shape of conv2D
        outshape = (np.floor((img_size[0] + 2 * padding[0] - (kernel_size[0] - 1) - 1) / stride[0] + 1).astype(int),
                    np.floor((img_size[1] + 2 * padding[1] - (kernel_size[1] - 1) - 1) / stride[1] + 1).astype(int))
        return outshape

    def forward(self, x_3d):
        cnn_embed_seq = []
        for t in range(x_3d.size(1)):
            x = self.conv1(x_3d[:, t, :, :, :])
            x = self.conv2(x)
            x = self.conv3(x)
            x = x.view(x.size(0), -1)           # flatten the output of conv
            x = self.fc1(x)
            x = F.dropout(x, p=self.drop_p, training=self.training)
            cnn_embed_seq.append(x)

        # swap time and sample dim such that (sample dim, time dim, CNN latent dim)
        cnn_embed_seq = torch.stack(cnn_embed_seq, dim=0).transpose_(0, 1)
        # cnn_embed_seq: shape=(batch, time_step, input_size)

        return cnn_embed_seq

class DecoderRNN(nn.Module):
    def __init__(self, CNN_embed_dim=512, h_RNN_layers=2, h_RNN=256, h_FC_dim=128, drop_p=0.3, num_classes=50,biflag = False):
        super(DecoderRNN, self).__init__()

        self.RNN_input_size = CNN_embed_dim
        self.h_RNN_layers = h_RNN_layers   # RNN hidden layers
        self.h_RNN = h_RNN                 # RNN hidden nodes
        self.h_FC_dim = h_FC_dim
        self.drop_p = drop_p
        self.num_classes = num_classes
        self.biflag = biflag
        if self.biflag :
            self.binum = 2
        else:
            self.binum = 1
        
        self.LSTM = nn.LSTM(
            input_size=self.RNN_input_size,
            hidden_size=self.h_RNN,        
            num_layers=h_RNN_layers,       
            batch_first=True,       # input & output will has batch size as 1s dimension. e.g. (batch, time_step, input_size)
            bidirectional = biflag
        )

        #self.fc1 = nn.Linear(self.h_RNN, self.h_FC_dim)
        #self.fc2 = nn.Linear(self.h_FC_dim, self.num_classes)

        self.fc1 = nn.Linear(self.h_RNN * self.binum, self.num_classes)
    def forward(self, x_RNN):
        
        self.LSTM.flatten_parameters()
        RNN_out, (h_n, h_c) = self.LSTM(x_RNN, None)  
        x = self.fc1(RNN_out[:, -1, :])   # choose RNN_out at the last time step

        return x


class ST_ConvLSTM(nn.Module):

    def __init__(self):
        super().__init__()
        self.encoder = EncoderCNN()
        self.decoder = DecoderRNN()

        pass
    def forward(self,x):
        x = self.encoder(x)
        x = self.decoder(x)
        return x




def train(model,device,train_loader,optimizer,epoch):
    model.train()
    N_count=0
    scores=[]
    correct_num=0
    model = model.to(device)
    for i,(inputs1,labels) in enumerate(train_loader):
        
        N_count+=inputs1.size(0)

        inputs1,labels=inputs1.to(device),labels.to(device)

        optimizer.zero_grad()
        output=model(inputs1)
        torch.reshape(labels,(-1,))

        # focalloss=FocalLoss_Ori(2,alpha=0.1)
        # loss=focalloss(output,labels)
        loss=F.cross_entropy(output,labels)

        labels_pred = torch.max(output, 1)[1]  # y_pred != output
        step_score = accuracy_score(y_true = labels.cpu().data.squeeze().numpy(), y_pred = labels_pred.cpu().data.squeeze().numpy())
        loss.backward()
        optimizer.step()
        if i % 10==1:
            print('Train Epoch: {} [{}/{} ({:.0f}%)]  \tLoss: {:.6f}, Accu: {:.2f}%'.format(
                epoch, N_count, len(train_loader.dataset), 100. * (i + 1) / len(train_loader), loss.item(), 100 * step_score))
            #print('train epoch:{}  Loss:{}'.format(epoch,loss.item()))

def test(model,data_path,filelist):
    use_cuda = torch.cuda.is_available()                  
    device = torch.device("cuda" if use_cuda else "cpu")
    #device='cpu'
    model=model.to(device)
    model.eval()
    correct=0
    pred_fall=0
    true_fall=0
    tp=0
    line_i=0
    dataset1=rv_dataset(data_path,filelist)

    train_loader=torch.utils.data.DataLoader(dataset1,batch_size=32)
    for inputs1,labels in train_loader:

        fall=torch.ones(labels.shape[0],dtype=torch.int64)
        inputs1, labels, fall = inputs1.to(device), labels.to(device), fall.to(device)
        output = model(inputs1)
        loss=F.cross_entropy(output,labels)

        pred=output.argmax(dim=1,keepdim=True)

        correct+=pred.eq(labels.view_as(pred)).sum().item()
        true_fall+=labels.eq(fall.view_as(labels)).sum().item()
        pred_fall+=pred.eq(fall.view_as(pred)).sum().item()
        tp+=torch.mul(pred,labels.view_as(pred)).sum().item()

    accuracy=100*correct/len(train_loader.dataset)

    if pred_fall != 0:
        precision = tp/pred_fall
    else :
        precision = 0

    recall=tp/true_fall
        
    if precision + recall != 0:
        f_score = 2*precision*recall/(precision+recall)
    else:
        f_score = 0

    print('tp:{} ,truefall:{} ,predfall:{} \naccuracy:{}% , precision:{} , recall:{} , F1 score:{} ,loss:{}'.format(
        tp, true_fall, pred_fall, accuracy, precision, recall, f_score, loss))#测试集实验###########


def main():
    modelsavepath='D:/falldetection/复现/Human Motion Recognition With/model/latest.pth'
    data_path='D:/falldetection/复现/Human Motion Recognition With/dataset/'

    fnamelist=[]
    trainlist=[]
    testlist=[]
    fnames=os.listdir(data_path)
    for f in fnames:
        if f.find('c1')!=-1 or f.find('c1')!=-1 :#or f.find('c3')!=-1 :#or f.find('c4')!=-1 :
            trainlist.append(f)
        
        if f.find('c4')!=-1 :
            testlist.append(f)
    # trainlist,testlist,label233,label2333=sklearn.model_selection.train_test_split(trainlist,trainlist,test_size=0.2,random_state=233)
    use_cuda = torch.cuda.is_available()                  
    device = torch.device("cuda" if use_cuda else "cpu")

    dataset=rv_dataset(data_path, trainlist)
    train_loader=torch.utils.data.DataLoader(dataset,batch_size=128,shuffle=True)

    model=ST_ConvLSTM().to(device)
    # model = EncoderCNN + DecoderRNN

    optimizer=optim.Adam(model.parameters(),lr=0.0001,weight_decay=0.01)#
    scheduler=StepLR(optimizer,step_size=5,gamma=0.7)

    for epoch in range(1,15):
        train(model,device,train_loader,optimizer,epoch)
        if epoch>0 and epoch%1==0:
            test(model,data_path,testlist)
        scheduler.step()
        torch.save(model.state_dict(), modelsavepath)


if __name__=='__main__':
    main()