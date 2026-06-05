function [succese_flag]  = falldown_data_ANA_onepath4(Radar, numchirp, toilet)
succese_flag = 0;
display_process = 1;
frame_video = 1;
% 天线配置
aziGrid = -60:2:60; % 单位是角度？ 21份,方位角，间隔为5度
eleGrid = -60:2:60; % 单位是角度？ 29份，俯仰角 45

%% Init GUI
fig0 = figure(100);
fig1 = figure(101);
fig2 = figure(102);
fig3 = figure(103);
x_label_limit = [-0.8 0.8];
y_label_limit = [-0.8 0.8];
z_label_limit = [-0.5 3];

%% Calibation
% load calibmat.mat
% Radar.calib = calib_mat;
Radar.calibflag = 0;

%% Read data from record files and process data
oneframebyte = Radar.para.numchirp*Radar.para.numsample*Radar.para.numtx*Radar.para.numrx*2*2;
if numchirp == 224
    if toilet == 1
        Path = 'E:\toilet\224\';                   % 设置数据存放的文件夹路径
        Path_save_mat = 'E:\toilet\224\';                   % 设置数据存放的文件夹路径
    else
        Path = 'E:\\lounge\224\';                   % 设置数据存放的文件夹路径
        Path_save_mat = 'E:\lounge\224\';                   % 设置数据存放的文件夹路径
    end
else
    if toilet == 1
        Path = 'E:\toilet\112\';                   % 设置数据存放的文件夹路径
        Path_save_mat = 'E:\toilet\112\';                   % 设置数据存放的文件夹路径
    else
        Path = 'E:\lounge\112\';                   % 设置数据存放的文件夹路径
        Path_save_mat = 'E:\lounge\112\';                   % 设置数据存放的文件夹路径
    end
end
File = dir(fullfile(Path,'*.bin'));  % 显示文件夹下所有符合后缀名为.bin文件的完整信息
FileNames = {File.name}';            % 提取符合后缀名为.bin的所有文件的文件名，转换为n行1列
Length_Names = size(FileNames,1);    % 获取所提取数据文件的个数
for k = 1 : Length_Names
    % 连接路径和文件名得到完整的文件路径
    K_Trace = strcat(Path, FileNames(k));
    save_result_name = strrep(File(k).name, 'bin', 'mat');
    t= fopen(K_Trace{1,1});
    fseek(t, 0, 'eof');
    recordframes = fix(ftell(t)/oneframebyte);
    fseek(t, 0, 'bof');
    disp(['Read File ' num2str(k) ' of Total File ' num2str(Length_Names) ' Success! \n']);
    %%
    idx = 0;
    data_frame_range = zeros(Radar.para.numsample, recordframes);
    heigth_dis = zeros(13,recordframes);
    data_detect_1bit_recordframes = zeros(Radar.para.numsample, Radar.para.numchirp,recordframes);
    dbscan_result_show_recordframes = zeros(Radar.para.numsample, Radar.para.numchirp,recordframes);
    while idx<recordframes
        
        %% Step 1: read rawdata
        idx = idx + 1;                                                          % frame
        [radar_cube_complex] = get_oneframe_data(t, Radar.para.numsample, Radar.para.numchirp, Radar.para.numtx, Radar.para.numrx);
        
        %% Step 2: Range fft
        data_range = zeros(Radar.para.numsample,Radar.para.numrx,Radar.para.numtx,Radar.para.numchirp);
        % range process
        win = hann(Radar.para.numsample);
        for chirp_n = 1:Radar.para.numchirp
            for tx_n = 1:Radar.para.numtx
                for rx_n = 1:Radar.para.numrx
                    temp_data = squeeze(radar_cube_complex(:,rx_n,tx_n,chirp_n)).';
                    %                 temp_range = fftshift(fft(temp_data .* win', Radar.para.numsample));
                    temp_range = (fft(temp_data .* win', Radar.para.numsample));
                    data_range(:,rx_n,tx_n,chirp_n) = temp_range;
                end
            end
        end
        if display_process == 1
            figure(fig0);
            mesh(abs(squeeze(data_range(:,2,2,:))));
        end
        data_frame_range(:,idx) = abs(squeeze(data_range(:,2,2,1)));
        
        %% Step 3: mti
        data_range_mti = zeros(Radar.para.numsample,Radar.para.numrx,Radar.para.numtx,Radar.para.numchirp);
        for tx_n = 1:Radar.para.numtx
            for rx_n = 1:Radar.para.numrx
                for range_n = 1:Radar.para.numsample
                    temp_data = squeeze(data_range(range_n,rx_n,tx_n,:));
                    temp_data_mean = mean(temp_data);
                    data_range_mti_temp = temp_data-temp_data_mean;
                    data_range_mti(range_n,rx_n,tx_n,:) = data_range_mti_temp;
                end
            end
        end
        % figure();
        % mesh(abs(squeeze(data_range_mti(:,2,2,:))));
        
        %% Step 4: doppler
        data_range_doppler = zeros(Radar.para.numsample,Radar.para.numrx,Radar.para.numtx,Radar.para.numchirp);
        win = hann(Radar.para.numchirp);
        for tx_n = 1:Radar.para.numtx
            for rx_n = 1:Radar.para.numrx
                for range_n = 1:Radar.para.numsample
                    temp_data = squeeze(data_range_mti(range_n,rx_n,tx_n,:)).';
                    temp_doppler = fftshift(fft(temp_data .* win', Radar.para.numchirp));
                    data_range_doppler(range_n,rx_n,tx_n,:) = temp_doppler;
                end
            end
        end
        data_range_doppler(64,2,2,1) = 6000+sqrt(-1)*0;
        if display_process == 1
            figure(fig1);
            subplot(2,2,1);
            mesh(abs(squeeze(data_range_doppler(:,2,2,:))));
            view(3);
            zlim([0 3000]);
            subplot(2,2,2);
            mesh(abs(squeeze(data_range_doppler(:,2,2,:))));
            view(0,0);
            zlim([0 3000]);
            subplot(2,2,3);
            mesh(abs(squeeze(data_range_doppler(:,2,2,:))));
            view(270,0);
            zlim([0 3000]);
            subplot(2,2,4);
            mesh(abs(squeeze(data_range_doppler(:,2,2,:))));
            view(2);
            zlim([0 3000]);
        end
        
        %% Step 5: Target Auto-detection
        data_detect_1bit = zeros(Radar.para.numsample, Radar.para.numchirp);
        detect.refWinSize = 4;
        detect.guardWinSize = 2;
        detect.refWinSize_doppler = 8;
        detect.guardWinSize_doppler = 2;
        detect.th = 3.6;%4  3.6
        detect.discardCellLeft = 1;
        detect.discardCellRight = 1;
        detect.discardCellLeft_doppler = 1;
        detect.discardCellRight_doppler = 1;
        detect.maxEnable = 1;
        N_obj = 0;
        Ind_obj=[];
        [N_obj, Ind_obj, data_detect_1bit]  = mycfar2d(data_range_doppler, Radar, detect, N_obj, Ind_obj);
        data_detect_1bit_recordframes(:,:,idx) = data_detect_1bit;
        if display_process == 1
            figure(fig2);
            imagesc(data_detect_1bit);
            title(['framenum: ', num2str(idx)]);
        end
        %dbscan of range and doppler
        epsilon = 7;
        minpts = 2;
        if N_obj>0
            labels = dbscan(Ind_obj,epsilon,minpts);
            labels_1bit = labels>0;
        end
        
        dbscan_result_show = zeros(size(data_detect_1bit));
        for i=1:N_obj
            dbscan_result_show(Ind_obj(i,1),Ind_obj(i,2)) = labels(i)*labels_1bit(i);
        end
        if display_process == 1
            figure(fig3);
            imagesc(dbscan_result_show);
        end
        dbscan_result_show_recordframes(:,:,idx) = dbscan_result_show;
        
        %% Step 6: Beamforming
        obj_pos_ind = zeros(N_obj,4);
        for i = 1:N_obj
            if dbscan_result_show(Ind_obj(i,1),Ind_obj(i,2)) > 0 %Ind_obj(i,1)>0
                data2dbf = squeeze(data_range_mti(Ind_obj(i,1),:,:,2));
                data2dbf([2,4],:) = -data2dbf([2,4],:);
                temp = data2dbf(:).';
                bfDataAll =  temp * Radar.directBfGrid;
                anaDataAllMat1 = abs(reshape(bfDataAll,length( Radar.aziGrid),length( Radar.eleGrid)));
                [M,I] = max(anaDataAllMat1);
                [M2,I2] = max(M);
                dir_ind_of_obj = [I(I2), I2];
                obj_pos_ind(i,:) = [Ind_obj(i,1), I(I2), I2, Ind_obj(i,2)];
                obj_pos_sph(i,:) = [(Ind_obj(i,1)-0)*0.085, Radar.aziGrid(I(I2)), Radar.eleGrid(I2), Ind_obj(i,2)];
            end
            %         pause(0.0001)
        end
        world_cart = zeros(N_obj,4);
        % plot detect obj

        for i = 1:N_obj
            if dbscan_result_show(Ind_obj(i,1),Ind_obj(i,2)) > 0 %Ind_obj(i,1)>0
                obj_sph = squeeze(obj_pos_sph(i,1:3)); % obj_pos_sph r azi ele doppler
                if (abs(obj_sph(2)) > 60)||(abs(obj_sph(3)) > 60)
                    obj_sph(1) = 0;
                end
                if obj_sph(1) == 0
                    continue;
                else
                    [x_Radar,y_Radar,z_Radar] = sph2cart((90-obj_sph(2))*pi/180,obj_sph(3)*pi/180,obj_sph(1)); % [x,y,z] = sph2cart(azimuth,elevation,r)
                    x_World = x_Radar;
                    y_World = z_Radar;
                    z_World = Radar.sensor_heigth-y_Radar;
                    world_cart(i,:) = [x_World, y_World, z_World, obj_pos_sph(i,4)];
                end
            end
        end
        for i = 1:N_obj
            point_h_ind = ceil(world_cart(i,3)/0.2);
            if point_h_ind<1
                point_h_ind = 1;
            end
            heigth_dis(point_h_ind,idx) = heigth_dis(point_h_ind,idx) + 1;
        end
    end
    if frame_video == 1
        figure();
        mesh(data_frame_range);
    end
    disp('Process Success! \n');
    heigth_dis_detect = heigth_dis>0;
    heigth_dis_detect_new = zeros(size(heigth_dis));
    for frame_ind = 1:recordframes
        temp_point_sum = sum(heigth_dis(2:end,frame_ind));
        heigth_dis_detect_new(:,frame_ind) = heigth_dis(:,frame_ind)>temp_point_sum/6;
    end
    temp_sum = squeeze(sum(sum(data_detect_1bit_recordframes)));
    temp_sum_smooth = smooth(temp_sum,0.1,'rloess');
    heigth_dis_detect_heigth = zeros(recordframes,1);
    heigth_dis_detect_new_flip = flip(heigth_dis_detect_new);
    [C, I] = max(heigth_dis_detect_new_flip);
    temp_heigth = 13-I;
    temp_heigth_filter = temp_heigth;
    for frame_ind = 2:recordframes
        if temp_heigth_filter(frame_ind)==12
            temp_heigth_filter(frame_ind) = temp_heigth_filter(frame_ind-1);
        end
    end
    temp_heigth_smooth = smooth(temp_heigth_filter,0.1,'rloess');
    
    %% 保存结果
    filepath=pwd;           %保存当前工作目录
    mkdir(Path_save_mat)
    cd(Path_save_mat)          %把当前工作目录切换到指定文件夹
    save(save_result_name,"temp_heigth_filter","temp_heigth_smooth","temp_sum","temp_sum_smooth","heigth_dis","data_detect_1bit_recordframes","dbscan_result_show_recordframes")
    cd(filepath)            %切回原工作目录
end
succese_flag = 1;
end