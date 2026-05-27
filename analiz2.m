%% KUKA Dinamik Beyin V13 - ŞAMPİYON MODEL (Tüm Eksenler, Random Forest)
clc; clear; close all;

%% 1. Veri Yükleme
fprintf('Veri yükleniyor...\n');
opts = delimitedTextImportOptions("NumVariables", 32, "Delimiter", ";", ...
    "VariableNamesLine", 1, "DataLines", [2, Inf]);
opts.VariableTypes = repmat({'char'}, 1, 32);
data = readtable('kuka_log_900scnd_100hz(=5,8hz).csv', opts);
numRows = height(data);

ts = datetime(data.timestamp, 'InputFormat', 'yyyy-MM-dd HH:mm:ss.SSS');
t  = seconds(ts - ts(1));
dt = median(diff(t));

%% 2. Kinematik Verileri Çekme
q = zeros(numRows, 6);
tau_real = zeros(numRows, 6);
torqCols = {'TORQUE_A1','TORQUE_A2','TORQUE_A3','TORQUE_A4','TORQUE_A5','TORQUE_A6'};
colNames = data.Properties.VariableNames;

for i = 1:numRows
    tokens = regexp(data.AXIS_ACT{i}, 'A(\d)\s+([-]?[\d.]+(?:E[-+]?\d+)?)', 'tokens');
    for k = 1:min(6, length(tokens))
        axIdx = str2double(tokens{k}{1});
        if axIdx >= 1 && axIdx <= 6
            q(i, axIdx) = deg2rad(str2double(tokens{k}{2}));
        end
    end
end

for j = 1:6
    cIdx = find(strcmpi(colNames, torqCols{j}), 1);
    if ~isempty(cIdx), tau_real(:,j) = str2double(data.(colNames{cIdx})); end
end

q_smooth = sgolayfilt(q, 2, 7);
q_dot = zeros(size(q)); q_ddot = zeros(size(q));
for j = 1:6
    q_dot(:,j)  = gradient(q_smooth(:,j), dt);
    q_ddot(:,j) = gradient(q_dot(:,j), dt); 
end

%% 3. Altın Veriyi Filtrele
brake_vals = str2double(data.BRAKE_SIG);
valid_idx = find(brake_vals == 63);

q_valid      = q(valid_idx, :);
q_dot_valid  = q_dot(valid_idx, :);
q_ddot_valid = q_ddot(valid_idx, :);
tau_real_valid = tau_real(valid_idx, :);

%% 4. URDF
robot = importrobot('robot.urdf', 'DataFormat', 'column');
robot.Gravity = [0 0 -9.81];
tau_model_valid = zeros(length(valid_idx), 6);
for idx = 1:length(valid_idx)
    tau_model_valid(idx,:) = inverseDynamics(robot, q_valid(idx,:)', q_dot_valid(idx,:)', q_ddot_valid(idx,:)')';
end

%% 5. ŞAMPİYON MODEL (EĞİTİM VE TEST)
fprintf('\n--- ŞAMPİYON GREY-BOX MODELİ (RANDOM FOREST) SONUÇLARI ---\n');

cv = cvpartition(length(valid_idx), 'HoldOut', 0.2);
idx_train = training(cv);
idx_test  = test(cv);

for j = 1:6
    % Sıcaklık Çıkarıldı! Sadece Açı, Hız ve URDF Tahmini.
    X_features = [q_valid, q_dot_valid, tau_model_valid(:, j)];
    Y_target = tau_real_valid(:, j);
    
    X_train = X_features(idx_train, :); Y_train = Y_target(idx_train, :);
    X_test  = X_features(idx_test, :);  Y_test  = Y_target(idx_test, :);
    
    % V11'deki başarılı "Bag" algoritmasına dönüldü
    mdl = fitrensemble(X_train, Y_train, 'Method', 'Bag', 'NumLearningCycles', 50);
    
    tau_ML_test = predict(mdl, X_test);
    urdf_rms = rms(Y_test - tau_model_valid(idx_test, j));
    ML_rms   = rms(Y_test - tau_ML_test);
    
    fprintf('Eksen A%d -> URDF: %8.4f Nm | Grey-Box: %8.4f Nm\n', j, urdf_rms, ML_rms);
end