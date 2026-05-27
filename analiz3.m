%% KUKA Dinamik Beyin V14 - ANOMALİ TESPİTİ VE 3-SIGMA KONTROL GRAFİĞİ
clc; clear; close all;

%% 1. Veri Hazırlığı (Şampiyon Model Altyapısı)
fprintf('Veriler hazırlanıyor ve modeller eğitiliyor, lütfen bekleyin...\n');
opts = delimitedTextImportOptions("NumVariables", 32, "Delimiter", ";", ...
    "VariableNamesLine", 1, "DataLines", [2, Inf]);
opts.VariableTypes = repmat({'char'}, 1, 32);
data = readtable('kuka_log_900scnd_100hz(=5,8hz).csv', opts);
numRows = height(data);

ts = datetime(data.timestamp, 'InputFormat', 'yyyy-MM-dd HH:mm:ss.SSS');
t  = seconds(ts - ts(1)); dt = median(diff(t));

q = zeros(numRows, 6); tau_real = zeros(numRows, 6);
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
    q_dot(:,j)  = gradient(q_smooth(:,j), dt); q_ddot(:,j) = gradient(q_dot(:,j), dt); 
end

brake_vals = str2double(data.BRAKE_SIG);
valid_idx = find(brake_vals == 63);
q_valid = q(valid_idx, :); q_dot_valid = q_dot(valid_idx, :); q_ddot_valid = q_ddot(valid_idx, :);
tau_real_valid = tau_real(valid_idx, :); t_valid = t(valid_idx);

robot = importrobot('robot.urdf', 'DataFormat', 'column'); robot.Gravity = [0 0 -9.81];
tau_model_valid = zeros(length(valid_idx), 6);
for idx = 1:length(valid_idx)
    tau_model_valid(idx,:) = inverseDynamics(robot, q_valid(idx,:)', q_dot_valid(idx,:)', q_ddot_valid(idx,:)')';
end

%% 2. ANOMALİ EŞİKLERİNİN HESAPLANMASI (Tüm Eksenler)
fprintf('\n--- ANOMALİ TESPİT EŞİKLERİ (3-SIGMA) ---\n');
cv = cvpartition(length(valid_idx), 'HoldOut', 0.2);
idx_train = training(cv); idx_test = test(cv);

sigma_values = zeros(1, 6);
thresholds   = zeros(1, 6);
test_residuals_A2 = []; % Grafik için saklayacağız

for j = 1:6
    X_features = [q_valid, q_dot_valid, tau_model_valid(:, j)];
    Y_target = tau_real_valid(:, j);
    
    X_train = X_features(idx_train, :); Y_train = Y_target(idx_train, :);
    X_test  = X_features(idx_test, :);  Y_test  = Y_target(idx_test, :);
    
    mdl = fitrensemble(X_train, Y_train, 'Method', 'Bag', 'NumLearningCycles', 50);
    tau_ML_test = predict(mdl, X_test);
    
    % Hata (Residual) Hesaplama
    residual = Y_test - tau_ML_test;
    
    % İstatistikler
    mu = mean(residual);
    sigma = std(residual);
    threshold = 3 * sigma; % 3-Sigma Kuralı
    
    sigma_values(j) = sigma;
    thresholds(j) = threshold;
    
    fprintf('A%d Ekseni -> Ortalama Hata: %6.2f Nm | 3-Sigma Anomali Eşiği: %6.2f Nm\n', j, mu, threshold);
    
    if j == 2
        test_residuals_A2 = residual; % A2'nin hatalarını grafik için kaydet
    end
end

%% 3. TEZ İÇİN GÖRSELLEŞTİRME: A2 Ekseni Kontrol Grafiği
figure('Name','A2 Ekseni Anomali Kontrol Grafiği','NumberTitle','off', 'Position', [100, 100, 800, 400]);
plot(test_residuals_A2, 'b-', 'LineWidth', 1); hold on;

% 3-Sigma Sınır Çizgileri
yline(thresholds(2), 'r--', 'LineWidth', 2, 'Label', '+3 Sigma (Üst Limit)');
yline(-thresholds(2), 'r--', 'LineWidth', 2, 'Label', '-3 Sigma (Alt Limit)');
yline(mean(test_residuals_A2), 'k-', 'LineWidth', 1, 'Label', 'Ortalama (\mu)');

% Grafik Süslemeleri
title('A2 Ekseni: YZ Tahmin Hatası ve Anomali Sınırları (Sağlıklı Durum)');
xlabel('Test Verisi Örnekleri');
ylabel('Hata (Gerçek Tork - YZ Tahmini) [Nm]');
legend('Anlık Hata (Residual)', 'Anomali Eşikleri', 'Location', 'Best');
grid on;
ylim([-thresholds(2)*1.5, thresholds(2)*1.5]); % Sınırları rahat görmek için

fprintf('\n>>> Grafik ekranda açıldı. Tüm mavi dalgalanmaların kırmızı kesik çizgiler (3-Sigma) içinde kaldığını teyit ediniz.\n');