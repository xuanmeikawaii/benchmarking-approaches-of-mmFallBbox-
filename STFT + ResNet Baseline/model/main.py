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


class stft_dataset(torch.utils.data.Dataset):
    def __init__(self,data_path,filelist):
        super(stft_dataset,self).__init__()
        self.data_path=data_path
        self.filelist=filelist

    def __getitem__(self,index):
        filename=self.filelist[index]
        filepath=os.path.join(self.data_path,filename)
        data=np.load(filepath)
        # data = Image.open(filename)
        data=torch.from_numpy(data.copy()).float()
        data.unsqueeze_(0)

        labels=filename.split('_')[0].split('/')[-1]
        label_to_index={'fall':1,'nonfall':0}
        labels=label_to_index[labels]

        return data,labels   #2333

    def __len__(self):
        return len(self.filelist)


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
        if i % 2==1:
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
    dataset1=stft_dataset(data_path,filelist)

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
    modelsavepath='H:\\fall_data_tjw\\falldata\\stft_data\\model\\latest.pth'
    data_path='H:\\fall_data_tjw\\falldata\\stft_data\\livingroom\\'

    fnamelist=[]
    trainlist=[]
    testlist=[]
    fnames=os.listdir(data_path)
    # for f in fnames:
    #     if f.find('c1')!=-1 or f.find('c1')!=-1 :#or f.find('c3')!=-1 :#or f.find('c4')!=-1 :
    #         trainlist.append(f)
        
    #     if f.find('c5')!=-1 :
    #         testlist.append(f)
    trainlist,testlist,label233,label2333=sklearn.model_selection.train_test_split(fnames,fnames,test_size=0.2,random_state=233)
    use_cuda = torch.cuda.is_available()                  
    device = torch.device("cuda" if use_cuda else "cpu")

    dataset=stft_dataset(data_path, trainlist)
    train_loader=torch.utils.data.DataLoader(dataset,batch_size=128,shuffle=True)

    model=models.resnet18().to(device)
    model.conv1 = nn.Conv2d(1, 64, kernel_size=(7, 7), stride=(2, 2), padding=(3, 3), bias=False)
    # print(model.fc)
    model.fc = nn.Linear(in_features=512, out_features=2, bias=True)

    optimizer=optim.Adam(model.parameters(),lr=0.0001,weight_decay=0.01)#
    scheduler=StepLR(optimizer,step_size=5,gamma=0.7)

    for epoch in range(1,50):
        train(model,device,train_loader,optimizer,epoch)
        if epoch>0 and epoch%1==0:
            test(model,data_path,testlist)
        scheduler.step()
        torch.save(model.state_dict(), modelsavepath)


if __name__=='__main__':
    main()
