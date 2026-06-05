function [radar_cube_complex] = get_oneframe_data(t, nrange, nchirp, ntx, nrx)
    NSample = nrange;
    NChan = ntx*nrx;
    NChirp = nchirp;
    chirp_len = NSample*NChan*NChirp;
%     nchirp = 2; 
    frame = fread(t, chirp_len*2, 'int16'); 
    rawData4 = reshape(frame, [4, length(frame)/4]);% 2 lane mode
    rawDataI = reshape(rawData4(1:2,:), [], 1);
    rawDataQ = reshape(rawData4(3:4,:), [], 1);
    temp = reshape(rawDataI+1j*rawDataQ, [nrange*nrx*ntx, nchirp]); 
%     interleave data
    data_chirp_iq_interleave = reshape(temp(:,:), [nrange, nrx, ntx, nchirp]);
%     non-interleave data
    data_chirp_iq_noninterleave = reshape(temp(:,:), [nrx, ntx, nrange, nchirp]);
    radar_cube_complex = data_chirp_iq_interleave;
%     figure();
%     plot(squeeze(real(radar_cube_complex(:,3,3,44))));
%     hold on;
%     plot(squeeze(imag(radar_cube_complex(:,3,3,44))),'r');
end

% function [radar_cube_complex] = get_oneframe_data(t, nrange, nchirp, ntx, nrx)
%     chirp_len = nrange*ntx*nrx*2; 
%     frame = fread(t, chirp_len*nchirp, 'int16'); 
% %     frameData = dp_reshape4LaneLVDS(rawData);   
%     rawData4 = reshape(frame, [8, length(frame)/8]);
%     rawDataI = reshape(rawData4(1:4,:), [], 1);
%     rawDataQ = reshape(rawData4(5:8,:), [], 1);
%     frameData = [rawDataI, rawDataQ];
%     frameCplx = frameData(:,1) + 1i*frameData(:,2); 
% 
% %     temp = reshape(frameCplx, [NSample * NChan, nchirp]).'; 
% %     data_chirp_tx1_iq = reshape(temp(1,:), [NSample, NChan]).'./2048;
% %     data_chirp_tx2_iq = reshape(temp(2,:), [NSample, NChan]).'./2048;
% %     framedata = [data_chirp_tx1_iq;data_chirp_tx2_iq].';
%     chInterleave = 0;
%     if(chInterleave == 1)
%         % non-interleave data
%         temp = reshape(frameCplx, [NSample * NChan, NChirp]).'; 
%         for chirp=1:NChirp                            
%             framedata(chirp,:,:) = reshape(temp(chirp,:), [NSample, NChan]).';
%         end 
%     else
%         % interleave data  tjw
%         temp = reshape(frameCplx, [NSample * NChan, NChirp]).'; 
%         for chirp=1:NChirp                            
%             framedata(chirp,:,:) = reshape(temp(chirp,:), [NChan, NSample]);
%         end 
%     end   
% end
% 
% function [radar_cube_complex] = get_oneframe_data(t, nrange, nchirp, ntx, nrx)
%     NSample = nrange;
%     NChan = ntx*nrx;
%     NChirp = nchirp;
%     chirp_len = NSample*NChan*NChirp;
% %     nchirp = 2; 
%     frame = fread(t, chirp_len*2, 'int16'); 
%     rawData4 = reshape(frame, [4, length(frame)/4]);% 2 lane mode
%     rawDataI = reshape(rawData4(1:2,:), [], 1);
%     rawDataQ = reshape(rawData4(3:4,:), [], 1);
%         
%     framedata = abs(reshape(rawDataI+1j*rawDataQ,NSample,[]));
%     temp = reshape(framedata, [NSample * NChan, NChirp]).'; 
% %     interleave data
%     data_chirp_tx1_iq = reshape(temp(1,:), [NSample, NChan]).';
%     data_chirp_tx2_iq = reshape(temp(2,:), [NSample, NChan]).';
% %     non-interleave data
%     data_chirp_tx1_iq = reshape(temp(1,:), [NChan, NSample]);
%     data_chirp_tx2_iq = reshape(temp(2,:), [NChan, NSample]);
%     framedata1 = [data_chirp_tx1_iq;data_chirp_tx2_iq].';
% end

% %test for data formate
% tx_n = 1;
% rx_n = 3;
% chirp_n = 82;
% start_ind = 64*(((chirp_n-1)*3+(tx_n-1))*4+(rx_n-1));
% figure();
% plot(rawDataI(start_ind+1:start_ind+64));
% hold on;
% plot(rawDataQ(start_ind+1:start_ind+64),'r');

 





















