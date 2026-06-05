import os
import socket
import sys
import time

import matplotlib.pyplot as plt
import numpy as np
import PyQt5

env_and_sub=[[  1,2,3,4,5,6,7       ],
             [  1,  3,4,5           ],#,6,7
             [0,1,2,3,4,5,6,7,8,9,10],
             [0,1,  3,4],
             [0,          6,         11,12,13,14,15,16,17]]

radar_height = list(map(lambda x : int((x-190)//5.7),  [310, 230, 295, 305, 350 ]))  #[21, 7, 18, 20, 28]

# range fft
def data_path_range(fftsize, input):
    rangeWindowCoeffVec = np.hanning(input.shape[0] + 2)
    rangeWindowCoeffVec = rangeWindowCoeffVec[1:-1]
    numLines = input.shape[1]
    numAnt = input.shape[2]
    out = np.zeros((fftsize, numLines, numAnt), dtype=complex)
    for i_an in range(0, numAnt):
        inputMat = np.squeeze(input[:, :, i_an])
        inputMat = np.subtract(inputMat, np.mean(inputMat, axis=0))
        inputMat = inputMat * rangeWindowCoeffVec[:, None]
        fftOutput = np.fft.fft(inputMat, fftsize, axis=0)
        out[:, :, i_an] = fftOutput
    return out

# doppler fft
def data_path_doppler(fftsize, input):
    dopplerWindowCoeffVec = np.hanning(input.shape[1] + 2)
    dopplerWindowCoeffVec = dopplerWindowCoeffVec[1:-1]
    numLines = input.shape[0]
    numAnt = input.shape[2]
    out = np.zeros((numLines, fftsize, numAnt), dtype=complex)
    for i_an in range(0, numAnt):
        inputMat = np.squeeze(input[:, :, i_an])
        inputMat = inputMat * dopplerWindowCoeffVec[None, :]
        fftOutput = np.fft.fft(inputMat, fftsize, axis=1)
        fftOutput = np.fft.fftshift(fftOutput, axes=1)
        out[:, :, i_an] = fftOutput
    return out

def data_path_angle(fftsize, input):
    # angleWindowCoeffVec = np.hanning(input.shape[1] + 2)
    # angleWindowCoeffVec = angleWindowCoeffVec[1:-1]
    numRange = input.shape[0]
    numDopper = input.shape[1]
    out = np.zeros((numRange,numDopper,fftsize),dtype=complex)
    fftOutput = np.fft.fft(input, fftsize, axis=2)   
    fftOutput = np.fft.fftshift(fftOutput, axes=2)
    return fftOutput

    pass


# range-doppler picture
def radar_process_frame_rv(radarObj, frameComplexFinalTmp):
    range_fftsize = radarObj['range_fftsize']
    height = radarObj['height']
    doppler_fftsize = radarObj['doppler_fftsize']
    rangeFFTOut = radarObj['rangeFFTOut']
    DopplerFFTOut = radarObj['DopplerFFTOut']
    numRxChan = radarObj['numRxChan']
    nChirpsIn1Loop = radarObj['nChirpsIn1Loop']
    #距离速度图
    for i_tx in range(0, nChirpsIn1Loop):
        rangeFFTOut[:, :, :, i_tx] = data_path_range(range_fftsize, frameComplexFinalTmp[:, :, :, i_tx])
        DopplerFFTOut[:, :, :, i_tx] = data_path_doppler(doppler_fftsize, rangeFFTOut[:, :, :, i_tx])

    radar_data_pre_3dfft = np.reshape(DopplerFFTOut,
                                      (range_fftsize, doppler_fftsize, numRxChan * nChirpsIn1Loop),
                                      order='F')
    radar_range_velocity=radar_data_pre_3dfft[height:height+64,:,1]
    radar_range_velocity[:,28:36]=0
    if range_fftsize == 128 : 
        radar_range_velocity=radar_data_pre_3dfft[height:height+64,:,1]
        radar_range_velocity[:,28:36]=0
    elif range_fftsize == 64 :
        radar_range_velocity=radar_data_pre_3dfft[: ,: ,1 ]
        radar_range_velocity[0:2, 28:36]=0
    range_velocity = np.squeeze(np.abs(radar_range_velocity[:,:]))

    # plt.cla
    # plt.pcolormesh(range_velocity, cmap = 'jet')
    # plt.pause(0.001)

    
    return range_velocity

# range-angle picture
def radar_process_frame(radarObj, frameComplexFinalTmp):
    range_fftsize = radarObj['range_fftsize']
    doppler_fftsize = radarObj['doppler_fftsize']
    angle_fftsize = radarObj['angle_fftsize']
    rangeFFTOut = radarObj['rangeFFTOut']
    height = radarObj['height']     
    DopplerFFTOut = radarObj['DopplerFFTOut']
    numRxChan = radarObj['numRxChan']
    nChirpsIn1Loop = radarObj['nChirpsIn1Loop']
    # horizental range-angle picture

    frameComplexFinalTmp = np.reshape(frameComplexFinalTmp,
                                      (range_fftsize, doppler_fftsize, numRxChan * nChirpsIn1Loop),
                                      order='F')
    rangeFFTOut[:, :, :] = data_path_range(range_fftsize, frameComplexFinalTmp[:, :, :])

    
    DopplerFFTOut[:, :, :,] = data_path_doppler(doppler_fftsize, rangeFFTOut[:, :, :])

    radar_data_pre_3dfft_all = DopplerFFTOut

    if range_fftsize == 128 : 
        # radar_data_pre_3dfft = radar_data_pre_3dfft_all[height:height+64, :, [0,1,2,3,8,9,10,11]]
        radar_data_pre_3dfft = radar_data_pre_3dfft_all[:, :, [0,1,2,3,8,9,10,11]]
        radar_data_pre_3dfft[:, 28:36, :] = 0
    elif range_fftsize == 64 :
        radar_data_pre_3dfft = radar_data_pre_3dfft_all[ :, :, [0,1,2,3,8,9,10,11]]
        radar_data_pre_3dfft[0:4, 28:36, :] = 0
    #vertical_data_pre_3dfft=radar_data_pre_3dfft_all[height:height+64,:,[3,9]] #mark

    radar_data_angle_range = data_path_angle(angle_fftsize, radar_data_pre_3dfft)

    

    # range_doppler = np.mean(np.abs(radar_data_pre_3dfft), axis=2)
    # DopplerPower = np.sum(range_doppler, axis=0)
    # DopplerPower_noDC = DopplerPower
    # peakVal = np.max(DopplerPower_noDC)
    # threshold = peakVal * 0.5
    # indSel = np.where(DopplerPower_noDC>threshold)

    # maxPower = np.max(range_doppler, axis = 1)
    # maxIndex = np.where(range_doppler == maxPower[:, np.newaxis])
    # Powerthreshold = np.max(maxPower) * 0.5

    weight = np.abs(np.arange(-32,32))

    # power = np.abs(radar_data_angle_range[:,indSel[0],:])
    power = np.abs(radar_data_angle_range[:,:,:])

    radar_data_angle_range_dynamic = np.squeeze(np.average(power, axis=1, weights = weight))




    # plt.cla
    # plt.pcolormesh(radar_data_angle_range_dynamic, cmap = 'jet')
    # plt.pause(0.001)


    # vertical range-angle picture

    # vertical_data_pre_3dfft[0:4,:,:] = 0
    # vertical_data_pre_3dfft[:, 26:36, :] = 0
    # v_DopplerPower = np.sum(np.mean(np.abs(vertical_data_pre_3dfft), axis=2), axis=0)
    # v_DopplerPower_noDC = v_DopplerPower
    # v_peakVal = np.max(v_DopplerPower_noDC)
    # v_threshold = v_peakVal * 0.5
    # v_indSel = np.where(v_DopplerPower_noDC>v_threshold)
    # vertical_data_angle_range = np.fft.fft(vertical_data_pre_3dfft, angle_fftsize, axis=2)
    # vertical_data_angle_range_dynamic = np.squeeze(np.sum(np.abs(vertical_data_angle_range[:,v_indSel[0],:]), axis=1))
    # vertical_data_angle_range_dynamic = np.fft.fftshift(vertical_data_angle_range_dynamic, axes=1)

    return radar_data_angle_range_dynamic #, vertical_data_angle_range_dynamic




def process_data_fall_ra(radar_info):
    #plt.figure(figsize=(15,6))
    radarObj = radar_info['radarObj']
    for c in range(1,6):
        radarObj['height'] = radar_height[c-1]
        for p in env_and_sub[c-1]:
            length=os.listdir('F:/falldetection/data/c'+str(c)+'_p'+str(p)+'/')
            for sampple_idx in range(1,len(length)):
                loadfilename = 'F:/falldetection/data/c'+str(c)+'_p'+str(p)+'/u' +'_'+str(sampple_idx)+'.npy'
                path='D:/falldetection/lastradatasetmaxv/'
                if not os.path.exists(path):
                    os.mkdir(path)
                savefilename1 = path+ 'fall' + '_' + 'c'+str(c)+'_p'+str(p)+ '_d' + str(sampple_idx) + '.npy'
                
                currentfile = np.load(loadfilename)

                print('当前处理文件:',loadfilename)
                print('保存文件 :' ,savefilename1)
                processed_frames = np.array([])
                for frame_idx in range(0,currentfile.shape[0]):
                    radar_data_angle_range_dynamic = radar_process_frame(radarObj, currentfile[frame_idx,:,:,:,:])
                    #frame = radar_data_angle_range_dynamic[5:69, :]
                    if frame_idx == 0:
                        processed_frames = np.array([radar_data_angle_range_dynamic])
                        
                    else:
                        processed_frames = np.concatenate((processed_frames, radar_data_angle_range_dynamic[None, :]))

                np.save(savefilename1,processed_frames)


def process_data_notfall_ra(radar_info):
    radarObj = radar_info['radarObj']
    for c in range(1,6):
        radarObj['height'] = radar_height[c-1]
        for p in env_and_sub[c-1]:
            filepath='F:/falldetection/data/c'+str(c)+'_p'+str(p)+'/notfall/u'
            length=len(os.listdir('F:/falldetection/data/c'+str(c)+'_p'+str(p)+'/notfall/'))
            for i in range(0,int(length/20)-1):
                for j in range(0,40):
                    currentfile = np.load(filepath+'_'+str(i*20+j)+'.npy')
                    
                    radar_data_angle_range_dynamic = radar_process_frame(radarObj, currentfile[:,:,:,:])
                    if j==0:
                        data_h=np.array([radar_data_angle_range_dynamic])
                    else:
                        data_h=np.concatenate((data_h, radar_data_angle_range_dynamic[None, :]))
                
                savefilename1 = 'D:/falldetection/lastradatasetmaxv/'+ 'notfall' + '_' + 'c'+str(c)+'_p'+str(p)+ '_d' + str(i) + '.npy'
                
                print('当前处理文件:',str(i*20),'_0.npy')
                print('保存文件 :' ,savefilename1)
                np.save(savefilename1,data_h)


def process_data_fall_rv(radar_info):
    radarObj = radar_info['radarObj']
    for c in range(1,6):
        radarObj['height'] = radar_height[c-1]
        for p in env_and_sub[c-1]:
            length=len(os.listdir('F:/falldetection/data/c'+str(c)+'_p'+str(p)+'/'))
            #os.mkdir('D:/falldetection/processeddata/rv/c3_p'+str(p)+'/')
            for sample_idx in range(1,length):
                loadfilename = 'F:/falldetection/data/c'+str(c)+'_p'+str(p)+'/u' +'_'+str(sample_idx)+'.npy'
                path='D:/falldetection/lastdataset/'
                if not os.path.exists(path):
                    os.mkdir(path)
                savefilename1 = 'D:/falldetection/lastdataset/'+ 'fall' + '_' + 'c'+str(c)+'_p'+str(p)+ '_d' + str(sample_idx) + '.npy'
                
                currentfile = np.load(loadfilename)

                print('当前处理文件:',loadfilename)
                print('保存文件 :' ,savefilename1)
                processed_frames = np.array([])
                for frame_idx in range(0,currentfile.shape[0]):
                    radar_range_velocity = radar_process_frame_rv(radarObj, currentfile[frame_idx,:,:,:,:])
                    if frame_idx == 0:
                        processed_frames = np.array([radar_range_velocity])
                    else:
                        processed_frames = np.concatenate((processed_frames, radar_range_velocity[None, :]))

                np.save(savefilename1,processed_frames)
        

def process_data_notfall_rv(radar_info):
    radarObj = radar_info['radarObj']
    for c in range(1,6):
        radarObj['height'] = radar_height[c-1]
        for p in env_and_sub[c-1]:
            filepath='F:/falldetection/data/c'+str(c)+'_p'+str(p)+'/notfall/u'
            length=len(os.listdir('F:/falldetection/data/c'+str(c)+'_p'+str(p)+'/notfall/'))
            for i in range(0,int(length/20)-1):
                for j in range(0,40):
                    currentfile = np.load(filepath+'_'+str(i*20+j)+'.npy')
                    
                    range_velocity = radar_process_frame_rv(radarObj, currentfile[:,:,:,:])
                    if j==0:
                        data_h=np.array([range_velocity])
                    else:
                        data_h=np.concatenate((data_h, range_velocity[None, :]))
                
                savefilename1 = 'D:/falldetection/lastdataset/'+ 'notfall' + '_' + 'c'+str(c)+'_p'+str(p)+ '_d' + str(i) + '.npy'
                
                print('当前处理文件:',str(i*20),'_0.npy')
                print('保存文件 :' ,savefilename1)
                np.save(savefilename1,data_h)
