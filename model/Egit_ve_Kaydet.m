%% 1. ADIM: EĞİT VE KAYDET (Egit_ve_Kaydet.m)
clc; clear; close all;

fprintf('1. Eğitim Verisi Yükleniyor...\n');
opts = delimitedTextImportOptions("NumVariables", 32, "Delimiter", ";", "VariableNamesLine", 1, "DataLines", [2, Inf]);
opts.VariableTypes = repmat({'char'}, 1, 32);
data = readtable('kuka_log_900scnd_100hz(=5,8hz).csv', opts); % Eski Eğitim Dosyan
numRows = height(data);

ts = datetime(data.timestamp, 'InputFormat', 'yyyy-MM-dd HH:mm:ss.SSS');
t  = seconds(ts - ts(1)); dt = median(diff(t));

q = zeros(numRows, 6); tau_real = zeros(numRows, 6);
torqCols = {'TORQUE_A1','TORQUE_A2','TORQUE_A3'};
colNames = data.Properties.VariableNames;

for i = 1:numRows
    tokens = regexp(data.AXIS_ACT{i}, 'A(\d)\s+([-]?[\d.]+(?:E[-+]?\d+)?)', 'tokens');
    for k = 1:min(6, length(tokens))
        axIdx = str2double(tokens{k}{1});
        if axIdx >= 1 && axIdx <= 6, q(i, axIdx) = deg2rad(str2double(tokens{k}{2})); end
    end
end
for j = 1:3
    cIdx = find(strcmpi(colNames, torqCols{j}), 1);
    if ~isempty(cIdx), tau_real(:,j) = str2double(data.(colNames{cIdx})); end
end

q_smooth = sgolayfilt(q, 2, 7); q_dot = zeros(size(q)); q_ddot = zeros(size(q));
for j = 1:6
    q_dot(:,j) = gradient(q_smooth(:,j), dt); q_ddot(:,j) = gradient(q_dot(:,j), dt); 
end

brake_vals = str2double(data.BRAKE_SIG); valid_idx = find(brake_vals == 63);
q_valid = q(valid_idx, :); q_dot_valid = q_dot(valid_idx, :); q_ddot_valid = q_ddot(valid_idx, :);
tau_real_valid = tau_real(valid_idx, :); 

fprintf('2. URDF Hesaplanıyor...\n');
robot = importrobot('robot.urdf', 'DataFormat', 'column'); robot.Gravity = [0 0 -9.81];
tau_model_valid = zeros(length(valid_idx), 6);
for idx = 1:length(valid_idx)
    tau_model_valid(idx,:) = inverseDynamics(robot, q_valid(idx,:)', q_dot_valid(idx,:)', q_ddot_valid(idx,:)')';
end

fprintf('3. A1, A2, A3 İçin Modeller Eğitiliyor ve Eşikler Belirleniyor...\n');
modeller = cell(1, 3);
esikler = zeros(1, 3);

for j = 1:3
    X_train = [q_valid, q_dot_valid, tau_model_valid(:, j)];
    Y_train = tau_real_valid(:, j);
    
    % Modeli Eğit
    mdl = fitrensemble(X_train, Y_train, 'Method', 'Bag', 'NumLearningCycles', 50);
    modeller{j} = mdl;
    
    % Kendi eğitim verisindeki standart sapmayı (sağlıklı durumu) öğren
    tau_ML_train = predict(mdl, X_train);
    esikler(j) = mean(Y_train - tau_ML_train)+3 * std(Y_train - tau_ML_train); % 3-Sigma kuralı
end

% BEynimizi Kaydedelim!
save('Kuka_AnaEksen_Modelleri.mat', 'modeller', 'esikler');
fprintf('>>> BAŞARILI: Modeller ve eşikler "Kuka_AnaEksen_Modelleri.mat" dosyasına kaydedildi!\n');

