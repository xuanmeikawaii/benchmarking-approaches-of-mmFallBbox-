function [N_obj, Ind_obj, data_detect_1bit]  = mycfar2d(data_range_doppler, Radar, detect, N_obj, Ind_obj)
data_detect = zeros(Radar.para.numsample,Radar.para.numrx,Radar.para.numtx,Radar.para.numchirp);
ref_mask = ones((detect.guardWinSize+detect.refWinSize)*2+1,(detect.guardWinSize_doppler+detect.refWinSize_doppler*2)*2+1);
bin2ref = zeros((detect.guardWinSize+detect.refWinSize)*2+1,(detect.guardWinSize_doppler+detect.refWinSize_doppler*2)*2+1);
bin2ref_temp = zeros((detect.guardWinSize+detect.refWinSize)*2+1,(detect.guardWinSize_doppler+detect.refWinSize_doppler*2)*2+1);
for i = detect.refWinSize+1:detect.guardWinSize*2+detect.refWinSize+1
    for j = detect.refWinSize_doppler*2+1:detect.guardWinSize_doppler*2+detect.refWinSize_doppler*2+1
        ref_mask(i,j) = 0;
    end
end
%     figure();
%     imagesc(ref_mask);
%     grid on;
%     [N_obj, Ind_obj, noise_obj, CFAR_SNR] = CFAR_CASO_2D(detect, abs(data_range_doppler));
% range process
data_detect_temp = squeeze(abs(data_range_doppler(:,2,2,:)));
data_detect_1bit = zeros(Radar.para.numsample, Radar.para.numchirp);
data_detect_temp_exp = 500*ones(Radar.para.numsample + (detect.refWinSize+detect.guardWinSize)*2, Radar.para.numchirp + (detect.refWinSize_doppler*2+detect.guardWinSize_doppler)*2);
data_detect_temp_exp(detect.refWinSize+detect.guardWinSize+1:Radar.para.numsample+detect.refWinSize+detect.guardWinSize, detect.refWinSize_doppler*2+detect.guardWinSize_doppler+1:Radar.para.numchirp + detect.refWinSize_doppler*2+detect.guardWinSize_doppler) = data_detect_temp;
for range_ind = detect.refWinSize+detect.guardWinSize+detect.discardCellLeft+1:Radar.para.numsample+detect.refWinSize+detect.guardWinSize-detect.discardCellRight
    for doppler_ind = detect.refWinSize_doppler*2+detect.guardWinSize_doppler+detect.discardCellLeft_doppler+1:Radar.para.numchirp+detect.refWinSize_doppler*2+detect.guardWinSize_doppler-detect.discardCellRight_doppler
        %get data2ref
        for i = 1:(detect.refWinSize+detect.guardWinSize)*2+1
            for j = 1:(detect.refWinSize_doppler*2+detect.guardWinSize_doppler)*2+1
                bin2ref_temp(i,j) = data_detect_temp_exp(range_ind+i-detect.refWinSize-detect.guardWinSize-1,doppler_ind+j-detect.refWinSize_doppler*2-detect.guardWinSize_doppler-1);
            end
        end
        bin2ref = bin2ref_temp.*ref_mask;
        ref_amp = mean(mean(bin2ref));
        if ref_amp*detect.th < data_detect_temp_exp(range_ind,doppler_ind)
            N_obj = N_obj + 1;
            data_detect_1bit(range_ind-detect.refWinSize-detect.guardWinSize, doppler_ind-detect.refWinSize_doppler*2-detect.guardWinSize_doppler) = 1;
            Ind_obj(N_obj,:)=[range_ind-detect.refWinSize-detect.guardWinSize, doppler_ind-detect.refWinSize_doppler*2-detect.guardWinSize_doppler];
        else
            data_detect_1bit(range_ind-detect.refWinSize-detect.guardWinSize, doppler_ind-detect.refWinSize_doppler*2-detect.guardWinSize_doppler) = 0;
        end
    end
end