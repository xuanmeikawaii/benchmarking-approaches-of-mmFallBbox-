
import os
import random
import shutil
import time
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import PyQt5
import torch
import torch.nn as nn
import torch.nn.functional as F
from numpy import flip, int64
from PIL import Image
from scipy.ndimage import rotate
from skimage import io, transform
from torch.utils.data import dataset
from torchvision import transforms

radar_height = list(map(lambda x : int((x-190)//5.7),  [310, 230, 295, 305, 350 ]))  #[21, 7, 18, 20, 28]

#%%     model   

class basicblock(nn.Module):
    def __init__(self,in_planes,planes,stride=1,downsample=None):
        super().__init__()

        self.conv1=nn.Conv3d(in_planes, planes, kernel_size=3,stride=stride, padding=1, bias=False)
        self.bn1=nn.BatchNorm3d(planes)
        self.relu=nn.ReLU(inplace=True) 
        self.conv2=nn.Conv3d(planes, planes, kernel_size=3,stride=1, padding=1, bias=False)      
        self.bn2=nn.BatchNorm3d(planes)
        self.downsample=downsample
        self.stride=stride

    def forward(self,x):
        residual=x

        out=self.conv1(x)
        out=self.bn1(out)
        out=self.relu(out)
        out=self.conv2(out)
        out=self.bn2(out)

        if self.downsample is not None:
            residual=self.downsample(x)
        out+=residual
        out=self.relu(out)

        return out
    
class resnet(nn.Module):
    def __init__(self,block,layers,block_inplanes,input_channels=1,classes=2):
        #layers:层数数组[1,1,1,1]
        #block_inplanes:块层数-卷积核数量？
        super().__init__()

        block_inplanes=[int (x) for x in block_inplanes]
        self.in_planes=block_inplanes[0]

        self.conv1=nn.Conv3d(input_channels,self.in_planes,kernel_size=(7,7,7),stride=(1,2,2),padding=(3,3,3),bias=False)
        self.bn1=nn.BatchNorm3d(self.in_planes)
        self.relu=nn.ReLU(inplace=True)
        self.maxpool=nn.MaxPool3d(kernel_size=3,stride=2,padding=1)
        self.layer1=self._make_layer(block,block_inplanes[0],layers[0])
        self.layer2=self._make_layer(block,block_inplanes[1],layers[1],stride=2)
        self.layer3=self._make_layer(block,block_inplanes[2],layers[2],stride=2)
        self.layer4=self._make_layer(block,block_inplanes[3],layers[3],stride=2)
        self.avgpool=nn.AdaptiveAvgPool3d((1,1,1))
        self.fc=nn.Linear(block_inplanes[3],classes)
        for m in self.modules():
            if isinstance(m,nn.Conv3d):
                nn.init.kaiming_normal_(m.weight,mode='fan_out',nonlinearity='relu')
            elif isinstance(m,nn.BatchNorm3d):
                nn.init.constant_(m.weight,1)
                nn.init.constant_(m.bias,0)

    def _make_layer(self,block,planes,blocks,stride=1):
        ##block：块种类，只有basic。
        ##planes：卷积核数量，比如64，128，256
        ##blocks：某类型的层数，比如18层是2，2，2，2。
        downsample=None
        if stride!=1:
            downsample = nn.Sequential(
                    nn.Conv3d(self.in_planes, planes,kernel_size=1, stride=stride,bias=False),
                    nn.BatchNorm3d(planes))
        layers=[]
        layers.append(
            block(in_planes=self.in_planes,planes=planes,stride=stride,downsample=downsample)
        )
        self.in_planes=planes
        for i in range(1,blocks):
            layers.append(block(self.in_planes,planes))
        return nn.Sequential(*layers)

    def forward_once(self,x):
        x=self.conv1(x)
        x=self.bn1(x)
        x=self.relu(x)
        #最大池化？
        x=self.layer1(x)
        x=self.layer2(x)
        x=self.layer3(x)
        x=self.layer4(x)
        x=self.avgpool(x)
        x=x.view(x.size(0),-1)#转化为x.size乘以其商的矩阵，-1是自动补正(实际上拉成一维向量)
        #x=self.fc(x)
        return x

    def forward(self,input1):#,input2
        output1=self.forward_once(input1)
        # output2=self.forward_once(input2)
        # output=torch.cat([output1,output2],dim=1)
        output=self.fc(output1)
        return output



#x2

class CNN3d(nn.Module):
    def __init__(self,stride=2,downsample=None):
        super().__init__()
        self.conv1=nn.Conv3d(in_channels=1, out_channels=8, kernel_size=7,stride=(1,2,2), padding=3, bias=False)
        self.bn1=nn.BatchNorm3d(8)
        self.conv2=nn.Conv3d(in_channels=8, out_channels=16, kernel_size=3,stride=stride, padding=1, bias=False)      
        self.bn2=nn.BatchNorm3d(16)
        self.conv3=nn.Conv3d(in_channels=16, out_channels=32, kernel_size=3,stride=stride, padding=1, bias=False)     
        self.bn3=nn.BatchNorm3d(32)
        self.downsample=downsample
        self.relu=nn.ReLU(inplace=True) 
        self.drop=nn.Dropout3d(0.2)
        self.pool=nn.MaxPool3d(2,2)
        self.stride=stride
        self.fc1 = nn.Linear(32*5*4*4 , 64) 
        self.fc2 = nn.Linear(64, 2)

    def forward(self,x):

        out=self.conv1(x)
        out=self.bn1(out)
        out=self.relu(out)
        out=self.drop(out)
        out=self.conv2(out)
        out=self.bn2(out)
        out=self.relu(out)
        out=self.drop(out)
        out=self.conv3(out)

        out=self.pool(out)

        out=self.bn3(out)
        out=self.drop(out)
        out=self.relu(out)
        out=out.view(out.size(0),-1)
        out = F.relu(self.fc1(out))
        out = self.fc2(out)

        return out

class two_input_CNN3d(nn.Module):
    def __init__(self,stride=2,downsample=None):
        super().__init__()
        self.conv1=nn.Conv3d(in_channels=1, out_channels=8, kernel_size=7,stride=(1,2,2), padding=3, bias=False)
        self.bn1=nn.BatchNorm3d(8)
        self.conv2=nn.Conv3d(in_channels=8, out_channels=16, kernel_size=3,stride=stride, padding=1, bias=False)      
        self.bn2=nn.BatchNorm3d(16)
        self.conv3=nn.Conv3d(in_channels=16, out_channels=32, kernel_size=3,stride=stride, padding=1, bias=False)     
        self.bn3=nn.BatchNorm3d(32)
        self.downsample=downsample
        self.relu=nn.ReLU(inplace=True) 
        self.drop=nn.Dropout3d(0.2)
        self.pool=nn.MaxPool3d(2,2)
        self.stride=stride
        self.fc1 = nn.Linear(32*5*4*4*2 , 64) 
        self.fc2 = nn.Linear(64, 2)

    def forward_once(self,x):

        out=self.conv1(x)
        out=self.bn1(out)
        out=self.relu(out)
        out=self.drop(out)
        out=self.conv2(out)
        out=self.bn2(out)
        out=self.relu(out)
        out=self.drop(out)
        out=self.conv3(out)

        out=self.pool(out)

        out=self.bn3(out)
        out=self.drop(out)
        out=self.relu(out)
        out=out.view(out.size(0),-1)
        # out = F.relu(self.fc1(out))
        # out = self.fc2(out)

        return out

    def forward(self,inputrv,inputra):
        output1=self.forward_once(inputrv)
        output2=self.forward_once(inputra)
        output=torch.cat([output1,output2],dim=1)
        output=F.relu(self.fc1(output))
        output=self.fc2(output)
        return output


# class CNN3d(nn.Module):
#     def __init__(self,stride=2,downsample=None):
#         super().__init__()
#         self.conv1=nn.Conv3d(in_channels=1, out_channels=16, kernel_size=5,stride=stride, padding=2, bias=False)
#         self.bn1=nn.BatchNorm3d(16)
#         self.conv2=nn.Conv3d(in_channels=16, out_channels=32, kernel_size=3,stride=stride, padding=1, bias=False)      
#         self.bn2=nn.BatchNorm3d(32)
#         self.conv3=nn.Conv3d(in_channels=32, out_channels=64, kernel_size=3,stride=stride, padding=1, bias=False)     
#         self.bn3=nn.BatchNorm3d(64)
#         self.downsample=downsample
#         self.relu=nn.ReLU(inplace=True) 
#         self.drop=nn.Dropout3d(0.2)
#         self.stride=stride
#         self.fc1 = nn.Linear(64*5*8*8 , 64) 
#         self.fc2 = nn.Linear(64, 2)
#     def forward(self,x):

#         out=self.conv1(x)
#         out=self.bn1(out)
#         out=self.relu(out)
#         out=self.drop(out)
#         out=self.conv2(out)
#         out=self.bn2(out)
#         out=self.relu(out)
#         out=self.drop(out)
#         out=self.conv3(out)
#         out=self.bn3(out)
#         out=self.drop(out)
#         out=self.relu(out)
#         out=out.view(out.size(0),-1)
#         out = F.relu(self.fc1(out))
#         out = self.fc2(out)

#         return out

#%%     model end  #######  dataset start

# class one_input_dataset(torch.utils.data.Dataset):
#     def __init__(self,data_path):
#         super(one_input_dataset,self).__init__()
#         self.data_path=data_path
#         self.filename=os.listdir(self.data_path)
#     def __getitem__(self,index):
#         filename=self.filename[index]
#         filename=os.path.join(self.data_path,filename)
#         rf=np.load(filename)
#         rf=comframe(rf)
#         rf=rf[0:40,:,:]
#         rf=normalization(rf)
#         rf=standardization(rf)
#         rf=torch.from_numpy(rf).float()
#         rf.unsqueeze_(0)

#         labels=filename.split('_')[1].split('/')[-1]
#         label_to_index={'fall':1,'not fall':0}
#         labels=label_to_index[labels]

#         return rf,labels

#     def __len__(self):
#         return len(self.filename)#原本的数据集

class one_input_dataset(torch.utils.data.Dataset):
    def __init__(self,data_path,filelist,dataaug=False):
        super(one_input_dataset,self).__init__()
        self.data_path=data_path
        self.filelist=filelist
        self.dataaug=dataaug

    def __getitem__(self,index):
        filename=self.filelist[index]
        filename=os.path.join(self.data_path,filename)
        rf=np.load(filename)
        rf=comframe(rf)
        rf=rf[0:40,:,:]

        # if filename.find('c1')!=-1:
        #     rf = rf[:, radar_height[0]:radar_height[0]+64, :]
        # elif filename.find('c2')!=-1:
        #     rf = rf[:, radar_height[1]:radar_height[1]+64, :]
        # elif filename.find('c3')!=-1:
        #     rf = rf[:, radar_height[2]:radar_height[2]+64, :]
        # elif filename.find('c4')!=-1:
        #     rf = rf[:, radar_height[3]:radar_height[3]+64, :]
        # elif filename.find('c5')!=-1:
        #     rf = rf[:, radar_height[4]:radar_height[4]+64, :]

        if filename.find('c4')!=-1:
             rf = angle_resize(rf, [192,64])
        elif filename.find('c5')!=-1:
             rf = angle_resize(rf, [256,64])

        rf = region_propose(rf)


        rf=normalization(rf)
        rf=standardization(rf)



        if self.dataaug == True :
            aug_type = 9#random.randint(1,10)
            if aug_type == 1:
                rf = Augmentation(rf).angle_flip()
            elif aug_type == 2:
                rf = Augmentation(rf).range_flip()
            elif aug_type == 3:
                rf = Augmentation(rf).advance()
            elif aug_type == 4:
                rf = Augmentation(rf).delay()
            elif aug_type == 5:
                rf = Augmentation(rf).close_to()
            elif aug_type == 6:
                rf = Augmentation(rf).far_from()
            elif aug_type == 7:
                rf = Augmentation(rf).interpolating()
            elif aug_type == 8:
                rf = Augmentation(rf).Decamating()
            elif aug_type == 9:
                rf = Augmentation(rf).compress()

        rf=torch.from_numpy(rf.copy()).float()
        rf.unsqueeze_(0)

        labels=filename.split('_')[0].split('/')[-1]
        label_to_index={'fall':1,'notfall':0}
        labels=label_to_index[labels]

        return rf,labels   #2333

    def __len__(self):
        return len(self.filelist)



class two_input_dataset(torch.utils.data.Dataset):
    def __init__(self,data_path1,data_path2,filelist,dataaug=False):
        super(two_input_dataset,self).__init__()
        self.data_path1=data_path1
        self.data_path2=data_path2
        self.filelist=filelist
        self.dataaug=dataaug

    def __getitem__(self,index):
        filename=self.filelist[index]
        filename1=os.path.join(self.data_path1,filename)
        filename2=os.path.join(self.data_path2,filename)
        rvrf=np.load(filename1)
        rarf=np.load(filename2)

        rvrf=comframe(rvrf)
        rvrf=rvrf[0:40,:,:]
        rvrf=normalization(rvrf)
        rvrf=standardization(rvrf)
        rvrf=torch.from_numpy(rvrf).float()
        rvrf.unsqueeze_(0)

        rarf=comframe(rarf)
        rarf=rarf[0:40,:,:]
        rarf=normalization(rarf)
        rarf=standardization(rarf)
        rarf=torch.from_numpy(rarf).float()
        rarf.unsqueeze_(0)

        labels=filename.split('_')[0].split('/')[-1]
        label_to_index={'fall':1,'notfall':0}
        labels=label_to_index[labels]

        return rvrf,rarf,labels   #2333

    def __len__(self):
        return len(self.filelist)



class rv_lie_dataset(torch.utils.data.Dataset):
    def __init__(self,data_path,filelist):
        super(rv_lie_dataset,self).__init__()
        self.data_path=data_path
        self.filelist=filelist
    def __getitem__(self,index):
        filename=self.filelist[index]
        filename=os.path.join(self.data_path,filename)
        rf=np.load(filename)
        rf=comframe(rf)
        rf=rf[0:40,:,:]
        rf=normalization(rf)
        rf=standardization(rf)
        rf=torch.from_numpy(rf).float()
        rf.unsqueeze_(0)

        labels=filename.split('_')[0].split('/')[-1]
        label_to_index={'notlie':1,'lie':0,'liereal':0}
        labels=label_to_index[labels]

        return rf,labels   #2333

    def __len__(self):
        return len(self.filelist)


class Dataset_3dcnn(torch.utils.data.Dataset):
    def __init__(self,data_path,transform=None):
        super(Dataset_3dcnn, self).__init__()
        #self.labels=labels
        self.data_path=data_path
        self.transform=transform

        self.folder1=os.path.join(self.data_path,'horizon')
        self.folder2=os.path.join(self.data_path,'vertical')
        
        self.filename1=os.listdir(self.folder1)
        self.filename2=os.listdir(self.folder2)
    

    def __getitem__(self, index):
        filename1=self.filename1[index]
        filename1=os.path.join(self.folder1,filename1)
        rf1=np.load(filename1)
        rf1=comframe(rf1)
        rf1=rf1[0:40,:,:]
        rf1=normalization(rf1)#mark
        rf1=standardization(rf1)#
        rf1=torch.from_numpy(rf1).float()
        rf1.unsqueeze_(0)

        # filename2=self.filename2[index]
        # filename2=os.path.join(self.folder2,filename2)
        # rf2=np.load(filename2)
        # rf2=comframe(rf2)
        # rf2=rf2[0:40,:,:]
        # rf2=normalization(rf2)#mark
        # rf2=standardization(rf2)#
        # rf2=torch.from_numpy(rf2).float()
        # rf2.unsqueeze_(0)

        labels=filename1.split('_')[0].split('\\')[-1]
        label_to_index={'fall':1,'not fall':0}
        labels=label_to_index[labels]
        return rf1,labels

    def __len__(self):
        return len(self.filename1)


def image_show(data_path):
    image=np.load(data_path)
    image=normalization(image)
    # vmax = np.max(image)
    # image = image*1.2
    for frame_idx in range(0,image.shape[0]):
        
        plt.cla()
        ss = str(frame_idx)+'th frame'
        x=np.linspace(-1.8,1.8,65)
        y=np.linspace(114,479,65)
        plt.title('rv '+ss,fontsize=24)
        plt.xlabel('velocity', fontsize=22)
        plt.ylabel('range',fontsize=22)
        plt.pcolormesh(x,y,image[frame_idx,:,:],cmap='jet' )
        plt.savefig('D:/falldetection/fallrv_c1_p1_d3aug+1 jpg/frame'+str(frame_idx)+'.jpg')
        plt.pause(0.1)



def normalization(data):
    _range = 30000-0
    return 255*(data - 0) / (_range)#mark


def standardization(data):
    mu = np.mean(data, axis=0)
    sigma = np.std(data, axis=0)
    return (data - mu) / (sigma+0.1)


def comframe(data):#补空帧
    if data.shape[0]<41: 
        temp=np.zeros((41-data.shape[0],data.shape[1],data.shape[2]),dtype=np.float64)
        data=np.append(data,temp,axis=0)
    return data

def region_propose(data):
    windows = data[:,0:64,:]
    maxpower = 0
    for height in range(0,64,4):
        windows = data[:,height:height+64,:]
        power = np.sum(windows)
        if power > maxpower:
            maxpower = power
            output = windows
    return output

def angle_resize(data, size):
    frame,_,_ = data.shape
    r, a = size
    output = np.zeros([frame,r,a])
    for i in range(frame):
        output[i,:,:] = transform.resize(data[i,:,:], size)
    return output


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
    dataset1=one_input_dataset(data_path,filelist,dataaug=False)

    train_loader=torch.utils.data.DataLoader(dataset1,batch_size=32)
    for inputs1,labels in train_loader:
        starttime=time.time()

        fall=torch.ones(labels.shape[0],dtype=torch.int64)
        inputs1, labels, fall = inputs1.to(device), labels.to(device), fall.to(device)
        output = model(inputs1)
        # inputs1, inputs2, labels, fall = inputs1.to(device), inputs2.to(device), labels.to(device), fall.to(device)
        # output = model(inputs1,inputs2)
        loss=F.cross_entropy(output,labels)

        endtime=time.time()



        # labelROC=str(labels.cuda().data.cpu().numpy().squeeze())
        # outputROC=output.cuda().data.cpu().numpy().squeeze()
        # ROCprob=str(outputROC[1]-outputROC[0])
        # ROCrvc1path='D:/falldetection/ROC/2test1.txt'
        # with open(ROCrvc1path,'a') as f:
        #     f.write(labelROC+'\t'+ROCprob+'\n')


        # outputROC=output.cuda().data.cpu().numpy().squeeze()
        # ROCprob=str(outputROC[1]-outputROC[0])
        # ROCrvc1path='D:/falldetection/ROC/2test1.txt'
        # ROCpath='D:/falldetection/ROC/aug2.txt'
        # ff=open(ROCpath,'a')
        # with open(ROCrvc1path,'r') as f:
        #     line_list=f.readlines()
        #     line=line_list[line_i]
        #     line_i=line_i+1
        #     line_new=line.replace('\n','\t'+ROCprob+'\n')
        #     #f.write('\t'+ROCprob+'\n')
        #     ff.write(line_new)
        # ff.close()



        pred=output.argmax(dim=1,keepdim=True)


        # if labels==1 and pred==0:
        #     savefilename='D:/falldetection/rvslide_testwrong/label1_pred0.txt'
        #     with open(savefilename,'a') as f:
        #         f.write(filename[0])
        #         f.write("\n")
        # elif labels==0 and pred==1:
        #     savefilename='D:/falldetection/rvslide_testwrong/label0_pred1.txt'
        #     with open(savefilename,'a') as f:
        #         f.write(filename[0])
        #         f.write("\n")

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

    print('tp:{} ,truefall:{} ,predfall:{} \naccuracy:{}% , precision:{} , recall:{} , F1 score:{} ,loss:{},time={}'.format(
        tp, true_fall, pred_fall, accuracy, precision, recall, f_score, loss, endtime-starttime))#测试集实验###########



def movefile(filedir,tardir):
    filelist=os.listdir(filedir)
    picknumber=1000
    sample=random.sample(filelist,picknumber)
    for name in sample:
                shutil.move(filedir+name, tardir+name)
    return


class Augmentation():

    def __init__(self, data):
        self.data = data

    def angle_flip(self):                  #上下反转图片：角度相反
        qh_flip = flip(self.data, 2)
        return qh_flip       

    def range_flip(self):                  #左右反转图片：距离相反
        zy_data = flip(self.data, 1)
        return zy_data

    def advance(self):            #在后面补8帧空帧，前面截掉（但是本来就是后补帧，所以不用）
        datashape = self.data.shape
        height = datashape[0]
        width = datashape[1]
        depth = datashape[2]
        dst = np.zeros(datashape,np.float64)
        for j in range(width):
            for k in range(depth):
                for i in range(8,height):
                    dst[i - 8,j,k] = self.data[i,j,k]
        a_data = dst
        return a_data

    def delay(self):                     #在前面补8帧空帧，后面截掉,表示延迟（这个问题是，实际上在连续序列用不到）
        datashape = self.data.shape
        height = datashape[0]
        width = datashape[1]
        depth = datashape[2]
        dst = np.zeros(datashape,np.float64)
        for j in range(width):
            for k in range(depth):
                for i in range(height - 8):
                    dst[i+8,j,k] = self.data[i,j,k]
        d_data = dst
        return d_data

    def close_to(self,distance = 8):            #每帧图像左移10个像素点：距离雷达减小57cm
        datashape = self.data.shape
        height = datashape[0]
        width = datashape[1]
        depth = datashape[2]
        dst = np.zeros(datashape,np.float64)
        for i in range(height):
            for k in range(depth):
                for j in range(distance,width):
                    dst[i,j - distance,k] = self.data[i,j,k]
        c_data = dst
        return c_data

    def far_from(self,distance = 8):            #每帧图像右移动10个像素点：距离雷达增大57cm
        datashape = self.data.shape
        height = datashape[0]
        width = datashape[1]
        depth = datashape[2]
        dst = np.zeros(datashape, np.float64)
        for i in range(height):
            for k in range(depth):
                for j in range(width - distance):
                    dst[i, j + distance, k] = self.data[i, j, k]
        f_data = dst
        return f_data

    def interpolating(self):                        #插帧
        datashape = self.data.shape
        length = datashape[0]
        k=random.randint(3,5)
        for j in range(0, length-length//(k+1)+1):
            frame = self.data[j,:,:]
            if j == 0:
                processed_frames = np.array([frame])
            else :
                processed_frames = np.concatenate((processed_frames, frame[None, :]))
                if j%k==0 and j<length:
                    insert_frame = 0.5*frame+0.5*self.data[j-1,:,:]
                    processed_frames = np.concatenate((processed_frames, insert_frame[None, :]))
        return processed_frames

    def Decamating(self):                           #抽帧
        datashape = self.data.shape
        length = datashape[0]
        k=random.randint(3,5)
        for j in range(0, length):
            frame = self.data[j,:,:]
            if j == 0:
                processed_frames = np.array([frame])
            elif j%k != 0 :
                processed_frames = np.concatenate((processed_frames, frame[None, :]))
        processed_frames = comframe(processed_frames)
        return processed_frames
        
    def compress(self):
        datashape = self.data.shape
        compress = transforms.Compose([
            transforms.RandomCrop((48,64),padding=0),
            transforms.Resize((64,64)),
            ])
        dst = np.zeros(datashape, np.float64)
        for i in range(datashape[0]):
            PIL_image = Image.fromarray(self.data[i,:,:])
            dst[i,:,:] = compress(PIL_image)
        return dst