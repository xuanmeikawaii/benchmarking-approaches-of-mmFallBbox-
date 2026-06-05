from func_process import *

if __name__ == '__main__':
    radar_info = {}
    radar_info['radarObj'] = {}
    radarObj = radar_info['radarObj']
    radarObj['gAdcOneSampleSize'] = 4
    radarObj['numAdcSamples'] = 128
    radarObj['numRxChan'] = 4
    radarObj['numChirpsPerFrame'] = 192
    radarObj['nLoopsIn1Frame'] = 64
    radarObj['nChirpsIn1Loop'] = 3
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
 
    # process_data_fall_rv(radar_info)
    # process_data_notfall_rv(radar_info)
    process_data_fall_ra(radar_info)
    # process_data_notfall_ra(radar_info)

  