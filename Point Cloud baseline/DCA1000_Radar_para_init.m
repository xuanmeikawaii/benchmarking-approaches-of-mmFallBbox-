function radar = DCA1000_Radar_para_init(numchirp, toilet)
c0 = 3e8;                       % Speed of light

%% radar parameters
radar.para.numchirp = numchirp;% num of chirps per frame
radar.para.numsample = 64;% num of samples per chirp
radar.para.numtx = 3;% num of tx
radar.para.numrx = 4;% num of rx
radar.para.numantena = radar.para.numtx*radar.para.numrx;% num of Antena
radar.para.lambda = 0.0048;

%% antena para
xPhaseShift = [0.00241607770208976;0.00241607770208976;0;0;0.00724823310626928;0.00724823310626928;0.00483215540417952;0.00483215540417952;0.00241607770208976;0.00241607770208976;0;0];
zPhaseShift = [[0.00483215540417952;0.00724823310626928;0.00483215540417952;0.00724823310626928;0;0.00241607770208976;0;0.00241607770208976;0;0.00241607770208976;0;0.00241607770208976]]

%% aoa scan
Nazi = 128;
Nele = 128;
radar.aziGrid = linspace(-90,90,Nazi); % 单位是度 方位角
radar.eleGrid = linspace(-90,90,Nele); % 单位是度 俯仰角
[aziMesh,eleMesh] = meshgrid(radar.aziGrid, radar.eleGrid);  %生成对应的二维平面
radar.dirctionGrid = [aziMesh(:),eleMesh(:)];
n_directions = size(radar.dirctionGrid,1);%共有N个网格点
n_channels = radar.para.numantena;
radar.directBfGrid = zeros(n_channels, n_directions);
for p=1:n_directions%二维平面
    tot_shift = xPhaseShift * sind(radar.dirctionGrid(p,1)) * cosd(radar.dirctionGrid(p,2)) +  zPhaseShift * sind(radar.dirctionGrid(p,2));
    s = exp(-2j*pi/radar.para.lambda * tot_shift);  %标准bf
    radar.directBfGrid(:,p) = s;%补偿相位
end

if toilet == 1
    radar.sensor_heigth = 2.4;
else
    radar.sensor_heigth = 2.7;
end
end