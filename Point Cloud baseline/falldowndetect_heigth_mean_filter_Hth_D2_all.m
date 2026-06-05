clc;
clear all;
close all;
heigth_th_H = 3.5;
heigth_th_M = 3.2;
heigth_th_L = 2.5;
doppler_center_id = 0;
fig1 = figure();
set(gcf,'outerposition',get(0,'screensize'));

for i = 2
    Path_process = ['E:\FalldownAllin\2024\DCA1000record\20240115\matdata\process' num2str(i) '\'];
    Path_detect = ['E:\FalldownAllin\2024\DCA1000record\20240115\detectM2Doppler\process' num2str(i) '\'];
    for j = 1:4
        switch j
            case 1
                Path_sensor = ['toilet\224\'];
                doppler_center_id = 113;
            case 2
                Path_sensor = ['toilet\112\'];
                doppler_center_id = 57;
            case 3
                Path_sensor = ['lounge\224\'];
                doppler_center_id = 113;
            otherwise
                Path_sensor = ['lounge\112\'];
                doppler_center_id = 57;
        end
        Path = strcat(Path_process, Path_sensor);
        File = dir(fullfile(Path,'*.mat'));  % 显示文件夹下所有符合后缀名为.mat文件的完整信息
        FileNames = {File.name}';            % 提取符合后缀名为.bin的所有文件的文件名，转换为n行1列
        Length_Names = size(FileNames,1);    % 获取所提取数据文件的个数
        for k = 1 : Length_Names
            % 连接路径和文件名得到完整的文件路径
            K_Trace = strcat(Path, FileNames(k));
            % 读取数据
            eval(['load(K_Trace{1,1})',';']);
            % %% 分析摔倒判决逻辑
            recordframes = length(temp_sum_smooth);
            %             temp_sum = squeeze(sum(sum(data_detect_1bit_recordframes)));
            temp_sum = squeeze(sum(sum(dbscan_result_show_recordframes)));
            dbscan_result_doppler = squeeze(sum(dbscan_result_show_recordframes,1));
            dbscan_result_doppler_flip = flip(dbscan_result_doppler);
            dbscan_result_doppler_sum = dbscan_result_doppler(doppler_center_id:end,:) + dbscan_result_doppler_flip(doppler_center_id:end,:);
            % point num smooth
            windowSize = 9;
            b = (1/windowSize)*ones(1,windowSize);
            temp_sum_smooth_temp = filter(b,1,temp_sum);
            temp_sum_smooth_new = zeros(1,recordframes);
            temp_sum_smooth_new(1:end-4) = temp_sum_smooth_temp(5:end);
            % heigth filter
            heigth_dis_detect_new = zeros(size(heigth_dis));
            doppler_dis_detect_new = zeros(size(dbscan_result_doppler_sum));
            for frame_ind = 1:recordframes
                temp_point_sum = sum(heigth_dis(2:end,frame_ind));
                if temp_sum_smooth_new(frame_ind)> 5
                    heigth_dis_detect_new(:,frame_ind) = heigth_dis(:,frame_ind)>temp_point_sum/6;
                    doppler_dis_detect_new(:,frame_ind) = dbscan_result_doppler_sum(:,frame_ind)>0;
                end
            end
            % heigth smooth
            heigth_dis_detect_heigth = zeros(recordframes,1);
            heigth_dis_detect_new_flip = flip(heigth_dis_detect_new);
            [C, I] = max(heigth_dis_detect_new_flip);
            temp_heigth = 13-I;
            temp_heigth_filter = temp_heigth;
            for frame_ind = 2:recordframes
                %         if (temp_heigth_filter(frame_ind)==12)||(temp_heigth_filter(frame_ind)==0)
                if (temp_heigth_filter(frame_ind)==12)
                    temp_heigth_filter(frame_ind) = temp_heigth_filter(frame_ind-1);
                end
            end
            windowSize = 9;
            b = (1/windowSize)*ones(1,windowSize);
            temp_heigth_smooth_temp = filter(b,1,temp_heigth_filter);
            temp_heigth_smooth = zeros(1,recordframes);
            temp_heigth_smooth(1:end-4) = temp_heigth_smooth_temp(5:end);
            falldown_flag_all = zeros(1,recordframes);
            fall_before_contor_all = zeros(1,recordframes);
            fall_after_contor_move_all = zeros(1,recordframes);
            fall_after_contor_stable_all = zeros(1,recordframes);
            temp_sum_smooth_1bit = temp_sum_smooth_new>10;
            windowSize = 9;
            b = (1/windowSize)*ones(1,windowSize);
            temp_sum_smooth_1bit_filter_temp = filter(b,1,temp_sum_smooth_1bit);
            temp_sum_smooth_1bit_filter = zeros(1,recordframes);
            temp_sum_smooth_1bit_filter(1:end-4) = temp_sum_smooth_1bit_filter_temp(5:end)>0.5;
            for fall_ind = 17:recordframes-33
                falldown_flag = 0;
                fall_before_contor = 0;
                fall_before_contor_Hth = 0;
                fall_after_contor_Hth = 0;
                fall_after_contor_move = 0;
                fall_after_contor_move_h = 0;
                fall_after_contor_stable = 0;
                if (temp_heigth_smooth(fall_ind)<heigth_th_L)&&(temp_sum_smooth_1bit_filter(fall_ind)>0)&&(temp_heigth_smooth(fall_ind-1)>=heigth_th_L)&&(temp_sum_smooth_1bit_filter(fall_ind-1)>0)
                    for fall_before_ind = 1:16
                        if (temp_heigth_smooth(fall_ind - fall_before_ind)>=heigth_th_L)&&(temp_sum_smooth_1bit_filter(fall_ind - fall_before_ind)>0)
                            fall_before_contor = fall_before_contor + 1;
                        end
                        if (temp_heigth_smooth(fall_ind - fall_before_ind)>=3.5)&&(temp_sum_smooth_1bit_filter(fall_ind - fall_before_ind)>0)
                            fall_before_contor_Hth = fall_before_contor_Hth + 1;
                        end
                    end
                    for fall_after_ind = 0:31
                        if (temp_heigth_smooth(fall_ind + fall_after_ind)<heigth_th_M)
                            fall_after_contor_stable = fall_after_contor_stable + 1;
                            if(temp_sum_smooth_1bit_filter(fall_ind + fall_after_ind)>0)
                                fall_after_contor_move_h = fall_after_contor_move_h + 1;
                            end
                        end
                        if(temp_heigth_smooth(fall_ind + fall_after_ind)<heigth_th_H)
                            fall_after_contor_Hth = fall_after_contor_Hth + 1;
                        end

                    end
                end
                if (fall_before_contor>10)&&(fall_before_contor_Hth>4)&&(fall_after_contor_move_h>10)&&(fall_after_contor_stable>20)
                    falldown_flag = 1;
                elseif (fall_before_contor>10)&&(fall_before_contor_Hth>4)&&(fall_after_contor_move_h>6)&&(fall_after_contor_Hth>30)&&(fall_after_contor_stable>20)
                    falldown_flag = 1;
                end
                falldown_flag_all(fall_ind) = falldown_flag;
                fall_before_contor_all(fall_ind) = fall_before_contor;
                fall_after_contor_move_all(fall_ind) = fall_after_contor_Hth;
                fall_after_contor_stable_all(fall_ind) = fall_after_contor_stable;
            end
            figure(fig1);
            plot(temp_heigth_smooth);
            hold on;
            plot(falldown_flag_all*15,'ob');
            hold off;
            grid on;
            legend('heigth', 'falldown flag');
            title(['max heigth and process result of ', File(k).name]);
        end
        disp('Process Success! \n');
    end
end
% close all;