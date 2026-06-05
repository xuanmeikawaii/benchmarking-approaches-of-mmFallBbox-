clear;
clc;
close all;
delete(instrfind);
warning('off');
display_process = 0;
%% load kalman filter
addpath('./kf');

%% sensor config
for i = 4:-1:1
    if i==1
        numchirp = 224;
        toilet = 1;
    elseif i==2
        numchirp = 112;
        toilet = 1;
    elseif i==3
        numchirp = 224;
        toilet = 0;
    else
        numchirp = 112;
        toilet = 0;
    end
    Radar = DCA1000_Radar_para_init(numchirp, toilet);                                     % Init Radar parameter
    Radar.rangeidx = 5:40;
    succese_flag  = falldown_data_ANA_onepath4(Radar, numchirp, toilet)
end
close all;