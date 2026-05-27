clc; clear; close all;
fprintf('Model yükleniyor...\n');
load('kuka_trained_model.mat'); % models + thresholds

%% 1. CSV SEÇ (OTOMATİK)
[file, path] = uigetfile('*.csv', 'Test edilecek log dosyasını seç');
if isequal(file,0)
    error('Dosya seçilmedi.');
end

%% 2. VERİ OKUMA (FIXED)
opts = delimitedTextImportOptions( ...
    "NumVariables", 32, ...
    "Delimiter", ";", ... % 🔥 DÜZELTİLDİ: Virgül yerine noktalı virgül
    "VariableNamesLine", 1, ...
    "DataLines", [2, Inf]);
opts.VariableTypes = repmat({'char'}, 1, 32);
opts.VariableNamingRule = 'preserve';
data = readtable(fullfile(path, file), opts);
colNames = data.Properties.VariableNames;

%% 3. ZAMAN PARSE ETME (FIXED)
timeCol = colNames{find(contains(lower(colNames), 'time'), 1)};
ts = datetime(string(data.(timeCol)), 'InputFormat', 'yyyy-MM-dd HH:mm:ss.SSS');
t  = seconds(ts - ts(1));
dt = median(diff(t));

%% 4. VERİ PARSE
numRows = height(data); 
q = zeros(numRows, 6);
tau_real = zeros(numRows, 3);

% Tork kolonlarını otomatik bul
torqCols = cell(1,3);
for j = 1:3
    idx = find(contains(colNames, ['TORQUE_A' num2str(j)]), 1);
    if isempty(idx)
        error(['TORQUE_A' num2str(j) ' bulunamadı!']);
    end
    torqCols{j} = colNames{idx};
end

% AXIS_ACT ve BRAKE_SIG kolonlarını bul
axisColIdx = find(contains(lower(colNames), 'axis'), 1);
if isempty(axisColIdx), error('AXIS_ACT kolonu bulunamadı!'); end
axisCol = colNames{axisColIdx};

brakeIdx = find(contains(lower(colNames), 'brake'), 1);
if isempty(brakeIdx), error('BRAKE kolonu bulunamadı!'); end
brakeCol = colNames{brakeIdx};

%% AXIS parsing
for i = 1:numRows
    tokens = regexp(data.(axisCol){i}, ...
        'A(\d)\s+([-]?[\d.]+(?:E[-+]?\d+)?)', 'tokens');
    
    for k = 1:min(6, length(tokens))
        axIdx = str2double(tokens{k}{1});
        if axIdx >= 1 && axIdx <= 6
            q(i, axIdx) = deg2rad(str2double(tokens{k}{2}));
        end
    end
end

%% Torklar
for j = 1:3
    tau_real(:,j) = str2double(data.(torqCols{j}));
end

%% 5. TÜREV
q_smooth = sgolayfilt(q, 2, 7);
q_dot  = gradient(q_smooth, dt);
q_ddot = gradient(q_dot, dt);

%% 6. VALID DATA (FIXED)
brake_vals = str2double(data.(brakeCol));
% 🔥 DÜZELTİLDİ: Hem eski (63) hem yeni (0) log dosyan için geçerli kılındı
valid_idx = find(brake_vals == 63 | brake_vals == 0); 
q_valid = q(valid_idx, :);
q_dot_valid = q_dot(valid_idx, :);
q_ddot_valid = q_ddot(valid_idx, :);
tau_real_valid = tau_real(valid_idx, :);

%% 7. INVERSE DYNAMICS
robot = importrobot('robot.urdf', 'DataFormat', 'column');
robot.Gravity = [0 0 -9.81];
tau_model_all = zeros(length(valid_idx), 6);
for i = 1:length(valid_idx)
    tau_model_all(i,:) = inverseDynamics(robot, ...
        q_valid(i,:)', q_dot_valid(i,:)', q_ddot_valid(i,:)')';
end
tau_model_valid = tau_model_all(:, 1:3);

%% 8. MODEL BAŞARIMI, ANOMALİ TESPİTİ VE GRAFİKLER
window_size = 5;
t_valid = t(valid_idx); % X ekseni için geçerli zamanlar

% Çeyrek zamanları (Görsel referans için)
total_time = t_valid(end) - t_valid(1);
q1_time = t_valid(1) + 0.25 * total_time; 
q3_time = t_valid(1) + 0.75 * total_time; 

for j = 1:3
    fprintf('\n========================================\n');
    fprintf('A%d EKSENİ TEST SONUÇLARI\n', j);
    
    X = [q_valid, q_dot_valid, tau_model_valid(:, j)];
    tau_pred = predict(models{j}, X);
    
    % --- 1. Başarı Metrikleri (Hata Analizi) ---
    mae_val = mean(abs(tau_real_valid(:, j) - tau_pred));
    rmse_val = sqrt(mean((tau_real_valid(:, j) - tau_pred).^2));
    
    fprintf('Ortalama Mutlak Hata (MAE) : %.4f Nm\n', mae_val);
    fprintf('Kök Ortalama Kare (RMSE)   : %.4f Nm\n', rmse_val);
    
    % --- 2. Anomali Hesaplama ---
    residual = tau_real_valid(:, j) - tau_pred;
    filtered = movmedian(residual, window_size);
    anomalies = abs(filtered) > thresholds(j);
    fprintf('Tespit Edilen Anomali      : %d adet\n', sum(anomalies));
    
    % --- 3. Gelişmiş Dashboard Çizimi ---
    figure('Name', sprintf('A%d Ekseni Analiz Paneli', j), 'Position', [100, 100, 1000, 800]);
    
    % ÜST GRAFİK: Gerçek Veri vs Model Tahmini
    subplot(2,1,1);
    plot(t_valid, tau_real_valid(:, j), 'b', 'LineWidth', 1.2); hold on;
    plot(t_valid, tau_pred, 'r--', 'LineWidth', 1.5);
    title(sprintf('A%d Ekseni: Gerçek Sensör Verisi vs. Model Tahmini', j));
    xlabel('Zaman (Saniye)');
    ylabel('Tork (Nm)');
    legend('Gerçek (Sensör)', 'Tahmin (Makine Öğrenmesi)', 'Location', 'best');
    grid on;
    
    % MAE ve RMSE değerlerini grafiğin sol üst köşesine ekle
    txt = sprintf('Model Başarısı:\nMAE: %.3f Nm\nRMSE: %.3f Nm', mae_val, rmse_val);
    y_limits = ylim; x_limits = xlim;
    text(x_limits(1) + 0.02*total_time, y_limits(2) - 0.1*(y_limits(2)-y_limits(1)), txt, ...
        'BackgroundColor', 'w', 'EdgeColor', 'k', 'FontWeight', 'bold');

    % ALT GRAFİK: Anomali Tespiti ve Kalıntı (Residual)
    subplot(2,1,2);
    plot(t_valid, filtered, 'g', 'LineWidth', 1.2); hold on;
    
    yline(thresholds(j), 'r--', 'Threshold (+)', 'LineWidth', 1.5);
    yline(-thresholds(j), 'r--', 'Threshold (-)', 'LineWidth', 1.5);
    
    xline(q1_time, 'k:', '1/4 Süre', 'LineWidth', 1.5, 'LabelOrientation', 'horizontal', 'LabelVerticalAlignment', 'bottom');
    xline(q3_time, 'k:', '3/4 Süre', 'LineWidth', 1.5, 'LabelOrientation', 'horizontal', 'LabelVerticalAlignment', 'bottom');
    
    plot(t_valid(anomalies), filtered(anomalies), 'r*', 'MarkerSize', 5);
    
    title(sprintf('A%d Ekseni: Tork Kalıntısı (Fark) ve Anomali Tespiti', j));
    xlabel('Zaman (Saniye)');
    ylabel('Kalıntı (Nm)');
    legend('Kalıntı Sinyali', 'Sınır Değer', 'Sınır Değer', '', '', 'Anomaliler', 'Location', 'best');
    grid on;
end
fprintf('\n========================================\n');
fprintf('Tüm testler tamamlandı.\n');