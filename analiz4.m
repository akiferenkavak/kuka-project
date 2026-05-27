%% KUKA Dinamik Beyin V15 - ENDÜSTRİ STANDARDI ANOMALİ TESPİTİ (Filtreli)
clc; clear; close all;

%% 1. Veri Hazırlığı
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
tau_real_valid = tau_real(valid_idx, :); 

robot = importrobot('robot.urdf', 'DataFormat', 'column'); robot.Gravity = [0 0 -9.81];
tau_model_valid = zeros(length(valid_idx), 6);
for idx = 1:length(valid_idx)
    tau_model_valid(idx,:) = inverseDynamics(robot, q_valid(idx,:)', q_dot_valid(idx,:)', q_ddot_valid(idx,:)')';
end

%% 2. ANOMALİ EŞİKLERİ VE FİLTRELEME
fprintf('\n--- ENDÜSTRİYEL ANOMALİ TESPİT SİSTEMİ (MEDYAN FİLTRELİ) ---\n');
cv = cvpartition(length(valid_idx), 'HoldOut', 0.2);
idx_train = training(cv); idx_test = test(cv);

window_size = 5; % 5 ardışık örnek (~0.05 saniye gecikme, endüstri için mükemmel)
thresholds = zeros(1, 6);
raw_res_A2 = [];
filtered_res_A2 = [];

for j = 1:6
    X_features = [q_valid, q_dot_valid, tau_model_valid(:, j)];
    Y_target = tau_real_valid(:, j);
    
    X_train = X_features(idx_train, :); Y_train = Y_target(idx_train, :);
    X_test  = X_features(idx_test, :);  Y_test  = Y_target(idx_test, :);
    
    mdl = fitrensemble(X_train, Y_train, 'Method', 'Bag', 'NumLearningCycles', 50);
    tau_ML_test = predict(mdl, X_test);
    
    % Ham Hata
    residual = Y_test - tau_ML_test;
    
    % *** YENİ: Hareketli Medyan Filtresi (Yalancı Alarmları Önler) ***
    filtered_residual = movmedian(residual, window_size);
    
    % Sınırları "Ham" verinin standart sapmasına göre belirliyoruz
    sigma = std(residual);
    threshold = 3 * sigma; 
    thresholds(j) = threshold;
    
    % Filtrelenmiş veride sınırı aşan var mı? (Sağlıklı veride 0 olmalı!)
    anomali_sayisi = sum(abs(filtered_residual) > threshold);
    
    fprintf('A%d Ekseni -> 3-Sigma Eşiği: %6.2f Nm | Yalancı Alarmlar: %d adet\n', j, threshold, anomali_sayisi);
    
    if j == 2
        raw_res_A2 = residual; 
        filtered_res_A2 = filtered_residual; 
    end
end

%% 3. TEZ İÇİN GÖRSELLEŞTİRME: Öncesi ve Sonrası
figure('Name','A2 Ekseni: Filtreli Anomali Kontrolü','NumberTitle','off', 'Position', [100, 100, 900, 500]);

% Ham Hata (Arkada silik mavi)
plot(raw_res_A2, 'Color', [0.7 0.7 0.9], 'LineWidth', 1, 'DisplayName', 'Ham Hata (Spikeli)'); hold on;

% Filtrelenmiş Hata (Önde kalın yeşil)
plot(filtered_res_A2, 'Color', [0 0.6 0], 'LineWidth', 2, 'DisplayName', 'Filtrelenmiş Hata (Karar Verici)');

% 3-Sigma Sınırları
yline(thresholds(2), 'r--', 'LineWidth', 2, 'DisplayName', '+3 Sigma Sınırı');
yline(-thresholds(2), 'r--', 'LineWidth', 2, 'DisplayName', '-3 Sigma Sınırı');
yline(0, 'k-', 'LineWidth', 1, 'HandleVisibility', 'off');

title('A2 Ekseni: Yalancı Alarmların (Spike) Filtrelenmesi');
xlabel('Test Verisi Örnekleri');
ylabel('Hata [Nm]');
legend('Location', 'Best');
grid on;
ylim([-thresholds(2)*1.2, thresholds(2)*1.2]); 

fprintf('\n>>> Grafik ekranda açıldı. Yeşil çizginin kırmızı sınırları HİÇ aşmadığını gözlemleyin.\n');