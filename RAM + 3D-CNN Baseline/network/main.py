import math
import os

import numpy as np
import sklearn.model_selection
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from sklearn.metrics import accuracy_score
from sklearn.utils import shuffle
from torch.optim.lr_scheduler import StepLR
from torch.utils.data import dataset
from torchvision import models

import moco_builder
from focalloss import *
from fun import *

# from torchvision import models


# from lydHGR_CRNN import *

actionname={'fall':1,'not fall':0}




def train(model,device,train_loader,optimizer,epoch):
    model.train()
    model = model.to(device)
    N_count=0
    scores=[]
    correct_num=0
    for i,(inputs1,labels) in enumerate(train_loader):
        
        N_count+=inputs1[0].size(0)

        inputs1,  labels = inputs1.to(device),  labels.to(device)

        optimizer.zero_grad()

        output=model(inputs1)

        focalloss=FocalLoss_Ori(2,alpha=0.1)
        classification_loss=focalloss(output,labels)


        # contrast_output, contrast_target = contrast_model(im_q=inputs1[0], im_k=inputs1[1])
        torch.reshape(labels,(-1,))

        # contrast_loss=F.cross_entropy(contrast_output, contrast_target)

        loss = classification_loss 


        labels_pred = torch.max(output, 1)[1]  # y_pred != output
        step_score = accuracy_score(y_true = labels.cpu().data.squeeze().numpy(), y_pred = labels_pred.cpu().data.squeeze().numpy())
        classification_loss.backward()
        optimizer.step()
        if i % 10==1:
            print('Train Epoch: {} [{}/{} ({:.0f}%)]  \tLoss: {:.6f}, Accu: {:.2f}%'.format(
                epoch, N_count, len(train_loader.dataset), 100. * (i + 1) / len(train_loader), loss.item(), 100 * step_score))
            #print('train epoch:{}  Loss:{}'.format(epoch,loss.item()))


def main():
    # modelloadpath='D:/falldetection/model/c123_lr_wd0.pth'
    modelsavepath='D:/falldetection/model/model_9.8_82.pth'
    data_path='F:/falldetection/processeddata/lastdataset/'

    #data_path2='D:/falldetection/slideradataset/'


    fnamelist=[]
    trainlist=[]
    testlist=[]
    fnames=os.listdir(data_path)
    for f in fnames:
        #if f.find('c1')!=-1 and f.find('aug')==-1:
        
        if f.find('c1')!=-1 or f.find('c2')!=-1 or f.find('c3')!=-1 or f.find('c4')!=-1 or f.find('c5')!=-1:
            trainlist.append(f)
        
    trainlist,testlist,label233,label2333=sklearn.model_selection.train_test_split(trainlist,trainlist,test_size=0.2,random_state=235)
    # testlist,sblist,label233,label2333=sklearn.model_selection.train_test_split(testlist,testlist,test_size=0.8,random_state=233)
    use_cuda = torch.cuda.is_available()                  
    device = torch.device("cuda" if use_cuda else "cpu")

    dataset=one_input_dataset(data_path, trainlist, is_train=False)



    #dataset=two_input_dataset(data_path,data_path2,trainlist)
    #dataset=rv_lie_dataset(data_path,trainlist)
    train_loader=torch.utils.data.DataLoader(dataset,batch_size=64,shuffle=True)

    model=CNN3d().to(device)


    optimizer=optim.Adam(model.parameters(),lr=0.003)#
    scheduler=StepLR(optimizer,step_size=5,gamma=0.7)

    #testdata_path='D:/falldetection/processeddata/rv/c1_test/'
    for epoch in range(1,101):
        train(model,  device,train_loader,optimizer,epoch)
        if epoch>3 and epoch%1==0:
            #testdata_path='D:/falldetection/processeddata/rv/c1_train/'
            #print('testdataset:c1_train')
            test(model,data_path,testlist)
        scheduler.step()
        torch.save(model.state_dict(), modelsavepath)


if __name__=='__main__':
    main()


