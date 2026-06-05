import os

import numpy as np
# from scipy.signal import stft
from matplotlib import colors
from matplotlib import pyplot as plt
# from postprocess import *
from scipy import signal


def median(matrix):
    """
    median filter for a single RGB image
    Args:
        image:RGB image
   Returns:
       filterd image
    """
    mean_image = np.zeros(shape=matrix.shape, dtype=np.float32)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
                mean_image[i][j] = np.mean(matrix[i:i+2,j:j+2])
    return mean_image


def stft(data, window, nfft, shift):
    n = (len(data) - window - 1) // shift
    out1 = np.zeros((nfft, n), dtype=complex)

    for i in range(n):
        tmp1 = data[i * shift: i * shift + window].T
        tmp2 = np.hanning(window)
        tmp3 = tmp1 * tmp2
        tmp4 = np.subtract(tmp1, np.mean(tmp1))
        tmp = np.fft.fft(tmp4, n=nfft)
        out1[:, i] = tmp
    return out1

def micro_doppler(data, filename, beamform = False):

    save_spectrograms = False
    SweepTime = 50e-3
    NTS = 256
    numADCSamples = NTS
    numTX = 2
    NoC = 64
    NPpF = numTX * NoC
    numRX = 4
    numChirps = data.shape[0] * 64 * 2
    NoF = round(numChirps / NPpF)
    dT = SweepTime / NPpF
    prf = 1 / dT / numTX

    duration = numChirps*dT

    #b, a = signal.iirnotch(1, Q=, fs=4e6)
    b, a = signal.butter(2, 0.1, 'highpass')


    if not beamform:
        data = data.transpose((1,2,0,3))
        data = data.reshape(data.shape[0], data.shape[1]*data.shape[2],data.shape[3],order='F')
        data = data[:,:,1]
    else :
        #data = np.diff(data, n=2,axis=0)
        frame_len = data.shape[0]
        if frame_len <32 :
            pad_num = 32 - frame_len
            padding = np.zeros((pad_num, 64), dtype=complex)
            padding = padding.reshape(padding.shape[0] * padding.shape[1], order='F')
            #data = np.concatenate((data,padding),axis=0)
        elif frame_len > 32:

            start_idx = int(frame_len/2)
            data = data[start_idx-16:start_idx+16,:,:]


        data = data.transpose((1, 2, 0))
        data = data.reshape(data.shape[0], data.shape[1] * data.shape[2], order='F')



    # rBin = np.arange(1, 128)
    # fs = 128/ 40;
    # print(data.shape)
    # data = np.sum(data[rBin, :], 0)
    # filtedData = np.zeros((128, frame_len*64), dtype=complex)
    # for k in range(0,128):
    #     filtedData[k,:] = signal.filtfilt(b,a,data[k,:])
        #filtedData = data-np.mean(data)
    # STFT
    # f, t, Z = stft(data[:,1], fs=fs, window='hann', nperseg=256)
    # # 求幅值
    # Z = np.abs(Z)
    #
    # plt.pcolormesh(t, f, Z, shading='gouraud')
    # plt.ylabel('Frequency [Hz]')
    # plt.xlabel('Time [sec]')
    # plt.show()

    # Range FFT
    rp = np.fft.fft(data,n=128,axis=0)
    #rp = signal.filtfilt(b, a, rp)
    # micro-Doppler Spectrogram
    rBin = np.arange(6,32)
    nfft = 128
    window = 64
    noverlap = 32
    shift = window - noverlap
    range_sum = np.sum(rp[rBin,:], 0)

    #range_sum = np.diff(range_sum)

    if frame_len<32:
        range_sum = np.concatenate((range_sum,padding))
    #range_sum = np.diff(range_sum)
    #range_sum = range_sum-np.mean(range_sum)
    md = stft(range_sum, window, nfft, shift)

    md = np.fft.fftshift(md, 0)


    md = np.abs(md)
    #md[60:69,:] = 0
    #md = md - np.mean(md)
    maxval = np.max(md)
    #md = filters.gaussian_filter(md, 0.1)
    threshold = 0.05*maxval
    # for m in range(0,md.shape[0]):
    #     for n in range(0,md.shape[1]):
    #         if md[m,n]<threshold:
    #             md[m,n]=0
    #
    # md = median(md)


    # Plot
    if save_spectrograms:


        fig = plt.figure(frameon=False)
        ax = plt.Axes(fig, [0., 0., 1., 1.])
        savename = filename + '.png'

        maxval = np.max(md)
        minval = np.min(md)
        norm = colors.Normalize(vmin=-45, vmax=None, clip=True)

        # imwrite (no axes)
        # ax.imshow(20 * np.log10((abs(sx2) / maxval)), cmap='jet', norm=norm, aspect="auto",
        #           extent=[0, duration, -prf/2, prf/2])
        # ax.set_xlabel('Time (sec)')
        # ax.set_ylabel('Frequency (Hz)')
        # ax.set_title('Complex mmwave ASL python')
        # ax.set_ylim([-prf/6, prf/6])
        # # ax.set_axis_off()
        # fig.add_axes(ax)
        # fig.savefig(savename, dpi=200)

        # gcf (with axes)
        plt.imshow(20 * np.log10((abs(md) / maxval)), norm = norm, cmap='jet', aspect="auto",
                  extent=[0, duration, -prf/2, prf/2])
        plt.xlabel('Time (sec)')
        plt.ylabel('Frequency (Hz)')
        # plt.ylim([-prf/6, prf/6])
        plt.title('micro doppler')
        fig.savefig(savename, dpi=200)

    return md




def save_mds_fig(md,savefilename,channel_idx = 0,len=32):
    SweepTime = 50e-3
    NTS = 128
    numADCSamples = NTS
    numTX = 2
    NoC = 64
    NPpF = numTX * NoC
    numRX = 4
    numChirps =len* 64 * 2
    NoF = round(numChirps / NPpF)
    dT = SweepTime / NPpF
    prf = 1 / dT / numTX
    duration = numChirps*dT

    fig = plt.figure(frameon=False)
    #ax = plt.Axes(fig, [0., 0., 1., 1.])
    savename = 'D:/falldetection/复现/Discrete Human Activity Recognition/dataset_image/' + savefilename +'.png'
    maxval = np.max(md)

    norm = colors.Normalize(vmin=-45, vmax=None, clip=True)

    # np.save(savename, md)
    #fig.tight_layout()
    # plt.axis('off')
    #plt.margins(0, 0)
    # gcf (with axes)
    #plt.xlabel('Time (sec)')
    #plt.ylabel('Frequency (Hz)')
    #plt.ylim([-prf/6, prf/6])
    #plt.title('micro doppler')
    image = 20 * np.log10((abs(md) / maxval) +1e-5)
    image = abs(md) / maxval

    plt.imshow(image, norm = None, cmap='hot', aspect="auto",
              extent=[0, duration, -prf/2, prf/2])

    fig.savefig(savename, dpi=100 , bbox_inches='tight',pad_inches=0.0)
    print('保存文件',savefilename)
    # plt.close(fig)




env_and_sub=[[  1,2,3,4,5,6,7       ],
             [  1,  3,4,5           ],
             [0,1,2,3,4,5,6,7,8,9,10],
             [0,1,  3,4],
             [0,          6,         11,12,13,14,15,16,17]]
base = 'F:/falldetection/data/'
fnames = os.listdir(base)

fnum = 0

# for c in range(1,6):
#     for p in env_and_sub[c-1]:
#         length=os.listdir('F:/falldetection/data/c'+str(c)+'_p'+str(p)+'/')
#         for sampple_idx in range(1,len(length)):
#             loadfilename = '/c'+str(c)+'_p'+str(p)+'/u' +'_'+str(sampple_idx)+'.npy'
#             savefilename = 'fall' + '_' + 'c'+str(c)+'_p'+str(p)+ '_d' + str(sampple_idx) + '.npy'
# # f = 'c1_p1/u_3.npy'
#             data = np.load(base+loadfilename)
#             data = data.reshape(data.shape[0],data.shape[1],data.shape[2],data.shape[3]*data.shape[4],order='F')
#             onechanneldata = data[:,:,:,3]
#             md = micro_doppler(onechanneldata,savefilename,True)
#             save_mds_fig(md,savefilename,3,data.shape[0])


for c in range(1,6):
    for p in env_and_sub[c-1]:
        filepath='F:/falldetection/data/c'+str(c)+'_p'+str(p)+'/notfall/u'
        length=len(os.listdir('F:/falldetection/data/c'+str(c)+'_p'+str(p)+'/notfall/'))
        for i in range(0,int(length/20)-1):
            for j in range(0,40):
                currentfile = np.load(filepath+'_'+str(i*20+j)+'.npy')
                if j==0:
                    data=np.array([currentfile])
                else:
                    data=np.concatenate((data, currentfile[None, :]))
            savefilename = 'notfall' + '_' + 'c'+str(c)+'_p'+str(p)+ '_d' + str(i) + '.npy'
            data = data.reshape(data.shape[0],data.shape[1],data.shape[2],data.shape[3]*data.shape[4],order='F')
            onechanneldata = data[:,:,:,3]
            md = micro_doppler(onechanneldata,savefilename,True)
            save_mds_fig(md,savefilename,3,data.shape[0])