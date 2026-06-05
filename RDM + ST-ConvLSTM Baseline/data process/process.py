import os
import socket
import sys
import time

import matplotlib.pyplot as plt
import numpy as np
import PyQt5

env_and_sub=[[  1,2,3,4,5,6,7       ],
             [  1,  3,4,5           ],
             [0,1,2,3,4,5,6,7,8,9,10],
             [0,1,  3,4],
             [0,          6,         11,12,13,14,15,16,17]]

# range fft
def data_path_range(fftsize, input):
    # rangeWindowCoeffVec = np.hanning(input.shape[0] + 2)
    # rangeWindowCoeffVec = rangeWindowCoeffVec[1:-1]
    # numLines = input.shape[1]
    # numAnt = input.shape[2]
    # out = np.zeros((fftsize, numLines, numAnt), dtype=complex)
    inputMat = np.squeeze(input)
    inputMat = np.subtract(inputMat, np.mean(inputMat, axis=0))
    # inputMat = inputMat * rangeWindowCoeffVec[:, None]
    fftOutput = np.fft.fft(inputMat, fftsize, axis=0)
    return fftOutput

# doppler fft
def data_path_doppler(fftsize, input):
    # dopplerWindowCoeffVec = np.hanning(input.shape[1] + 2)
    # dopplerWindowCoeffVec = dopplerWindowCoeffVec[1:-1]
    # numLines = input.shape[0]
    # numAnt = input.shape[2]
    # out = np.zeros((numLines, fftsize, numAnt), dtype=complex)
    # for i_an in range(0, numAnt):
    inputMat = np.squeeze(input)
    inputMat = np.subtract(inputMat, np.mean(inputMat, axis=0))
    # inputMat = inputMat * dopplerWindowCoeffVec[None, :]
    fftOutput = np.fft.fft(inputMat, fftsize, axis=1)
    fftOutput = np.fft.fftshift(fftOutput, axes=1)
    # out[:, :, i_an] = fftOutput
    return fftOutput

def radar_process_frame_rv(radarObj, frameComplexFinalTmp):
    range_fftsize = radarObj['range_fftsize']
    height = radarObj['height']
    doppler_fftsize = radarObj['doppler_fftsize']
    rangeFFTOut = radarObj['rangeFFTOut']
    DopplerFFTOut = radarObj['DopplerFFTOut']
    numRxChan = radarObj['numRxChan']
    nChirpsIn1Loop = radarObj['nChirpsIn1Loop']
    #距离速度图
    rangeFFTOut = np.squeeze(rangeFFTOut)
    DopplerFFTOut = np.squeeze(DopplerFFTOut)

    rangeFFTOut = data_path_range(range_fftsize, frameComplexFinalTmp)
    DopplerFFTOut = data_path_doppler(doppler_fftsize, rangeFFTOut)

    # radar_range_velocity[:,28:36]=0

    range_velocity = DopplerFFTOut.T
    range_velocity = np.abs(range_velocity)

    threshold = np.max(range_velocity)*0.003
    range_velocity = np.maximum(0, range_velocity - threshold)

    image = 20 * np.log10((abs(range_velocity) / np.max(range_velocity))+ 1e-5 )+100

    plt.cla
    plt.pcolormesh(image,vmax= None, cmap = 'hot')
    plt.pause(0.001)

    
    return range_velocity


def process_data_fall(radar_info):
    radarObj = radar_info['radarObj']
    for c in range(1,6):
        for p in env_and_sub[c-1]:
            length=len(os.listdir('F:/falldetection/data/c'+str(c)+'_p'+str(p)+'/'))
            #os.mkdir('D:/falldetection/processeddata/rv/c3_p'+str(p)+'/')
            for sample_idx in range(1,length):
                loadfilename = 'F:/falldetection/data/c'+str(c)+'_p'+str(p)+'/u' +'_'+str(sample_idx)+'.npy'
                path='D:/falldetection/lastdataset/'
                if not os.path.exists(path):
                    os.mkdir(path)
                savefilename1 = 'D:/falldetection/复现/Human Motion Recognition With/dataset/'+ 'fall' + '_' + 'c'+str(c)+'_p'+str(p)+ '_d' + str(sample_idx) + '.npy'
                
                currentfile = np.load(loadfilename)

                print('当前处理文件:',loadfilename)
                print('保存文件 :' ,savefilename1)
                processed_frames = np.array([])
                for frame_idx in range(0,currentfile.shape[0]):
                    radar_range_velocity = radar_process_frame_rv(radarObj, currentfile[frame_idx,:,:,2,2])
                    if frame_idx == 0:
                        processed_frames = np.array([radar_range_velocity])
                    else:
                        processed_frames = np.concatenate((processed_frames, radar_range_velocity[None, :]))

                np.save(savefilename1,processed_frames)
        

def process_data_notfall(radar_info):
    radarObj = radar_info['radarObj']
    for c in range(1,6):
        for p in env_and_sub[c-1]:
            filepath='F:/falldetection/data/c'+str(c)+'_p'+str(p)+'/notfall/u'
            length=len(os.listdir('F:/falldetection/data/c'+str(c)+'_p'+str(p)+'/notfall/'))
            for i in range(0,int(length/20)-1):
                for j in range(0,40):
                    currentfile = np.load(filepath+'_'+str(i*20+j)+'.npy')
                    
                    range_velocity = radar_process_frame_rv(radarObj, currentfile[:,:,2,2])
                    if j==0:
                        data_h=np.array([range_velocity])
                    else:
                        data_h=np.concatenate((data_h, range_velocity[None, :]))
                
                savefilename1 = 'D:/falldetection/复现/Human Motion Recognition With/dataset/'+ 'notfall' + '_' + 'c'+str(c)+'_p'+str(p)+ '_d' + str(i) + '.npy'
                
                print('当前处理文件:',str(i*20),'_0.npy')
                print('保存文件 :' ,savefilename1)
                np.save(savefilename1,data_h)


if __name__ == '__main__':
    radar_info = {}
    radar_info['radarObj'] = {}
    radarObj = radar_info['radarObj']
    radarObj['gAdcOneSampleSize'] = 4
    radarObj['numAdcSamples'] = 128
    radarObj['numRxChan'] = 1
    radarObj['numChirpsPerFrame'] = 192
    radarObj['nLoopsIn1Frame'] = 64
    radarObj['nChirpsIn1Loop'] = 1
    radarObj['range_fftsize'] = 128         # range or resolution ? 64/128
    radarObj['height'] = 0                  # if range_fftsize=128, choose detection range from height to height+4m
    radarObj['doppler_fftsize'] = 64
    radarObj['angle_fftsize'] = 64
    radarObj['frameComplex'] = np.zeros(
        (radarObj['numChirpsPerFrame'], radarObj['numRxChan'], radarObj['numAdcSamples']), dtype=complex)
    radarObj['frameComplexFinal'] = np.zeros(
        (radarObj['nLoopsIn1Frame'], radarObj['nChirpsIn1Loop'], radarObj['numRxChan'], radarObj['numAdcSamples']),
        dtype=complex)
    radarObj['rangeFFTOut'] = np.zeros(
        (radarObj['range_fftsize'], radarObj['nLoopsIn1Frame'], radarObj['numRxChan']* radarObj['nChirpsIn1Loop']),
        dtype=complex)
    radarObj['DopplerFFTOut'] = np.zeros(
        (radarObj['range_fftsize'], radarObj['doppler_fftsize'], radarObj['numRxChan']* radarObj['nChirpsIn1Loop']),
        dtype=complex)

    process_data_fall(radar_info)
    process_data_notfall(radar_info)