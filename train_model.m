clc; clear; close all;

fprintf('Model eğitiliyor...\n');

%% 1. VERİ OKUMA
opts = delimitedTextImportOptions("NumVariables", 32, "Delimiter", ";", ...
    "VariableNamesLine", 1, "DataLines", [2, Inf]);
opts.VariableTypes = repmat({'char'}, 1, 32);

data = readtable('kuka_log_900scnd_100hz(=5,8hz).csv', opts);
numRows = height(data);

ts = datetime(data.timestamp, 'InputFormat', 'yyyy-MM-dd HH:mm:ss.SSS');
t  = seconds(ts - ts(1));
dt = median(diff(t));

%% 2. VERİ PARSE
q = zeros(numRows, 6);
tau_real = zeros(numRows, 3);

torqCols = {'TORQUE_A1','TORQUE_A2','TORQUE_A3'};
colNames = data.Properties.VariableNames;

for i = 1:numRows
    tokens = regexp(data.AXIS_ACT{i}, ...
        'A(\d)\s+([-]?[\d.]+(?:E[-+]?\d+)?)', 'tokens');
    
    for k = 1:min(6, length(tokens))
        axIdx = str2double(tokens{k}{1});
        if axIdx >= 1 && axIdx <= 6
            q(i, axIdx) = deg2rad(str2double(tokens{k}{2}));
        end
    end
end

for j = 1:3
    cIdx = find(strcmpi(colNames, torqCols{j}), 1);
    if ~isempty(cIdx)
        tau_real(:,j) = str2double(data.(colNames{cIdx}));
    end
end

%% 3. TÜREVLER
q_smooth = sgolayfilt(q, 2, 7);
q_dot  = gradient(q_smooth, dt);
q_ddot = gradient(q_dot, dt);

%% 4. VALID DATA
brake_vals = str2double(data.BRAKE_SIG);
valid_idx = find(brake_vals == 63);

q_valid = q(valid_idx, :);
q_dot_valid = q_dot(valid_idx, :);
q_ddot_valid = q_ddot(valid_idx, :);
tau_real_valid = tau_real(valid_idx, :);

%% 5. INVERSE DYNAMICS (FIXLİ)
robot = importrobot('robot.urdf', 'DataFormat', 'column');
robot.Gravity = [0 0 -9.81];

tau_model_all = zeros(length(valid_idx), 6);

for i = 1:length(valid_idx)
    tau_model_all(i,:) = inverseDynamics(robot, ...
        q_valid(i,:)', q_dot_valid(i,:)', q_ddot_valid(i,:)')';
end

tau_model_valid = tau_model_all(:, 1:3); % SADECE A1-A3

%% 6. MODEL EĞİT
models = cell(1,3);
thresholds = zeros(1,3);

for j = 1:3
    fprintf('A%d modeli eğitiliyor...\n', j);

    X = [q_valid, q_dot_valid, tau_model_valid(:, j)];
    Y = tau_real_valid(:, j);

    mdl = fitrensemble(X, Y, ...
        'Method', 'Bag', ...
        'NumLearningCycles', 50);

    models{j} = mdl;

    % TRAIN residual ile threshold hesapla (DOĞRU YÖNTEM)
    Y_pred = predict(mdl, X);
    residual = Y - Y_pred;

    thresholds(j) = 3 * std(residual);
end

%% 7. KAYDET
save('kuka_trained_model.mat', 'models', 'thresholds');

fprintf('Model başarıyla kaydedildi!\n');