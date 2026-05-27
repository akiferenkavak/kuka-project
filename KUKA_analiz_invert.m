%% KUKA Dinamik Beyin V11 - GREY-BOX YAPAY ZEKA MODELİ (Random Forest)
clc; clear; close all;

%% 1. Veri Yükleme ve Zaman Hazırlığı
fprintf('Veri yükleniyor...\n');
opts = delimitedTextImportOptions("NumVariables", 32, "Delimiter", ";", ...
    "VariableNamesLine", 1, "DataLines", [2, Inf]);
opts.VariableTypes = repmat({'char'}, 1, 32);
data = readtable('kuka_log_900scnd_100hz(=5,8hz).csv', opts);
numRows = height(data);

ts = datetime(data.timestamp, 'InputFormat', 'yyyy-MM-dd HH:mm:ss.SSS');
t  = seconds(ts - ts(1));
dt = median(diff(t));

%% 2. Ham Pozisyonları, Hızları ve İvmeleri Hesapla (Kesintisiz Veride)
q = zeros(numRows, 6);
for i = 1:numRows
    tokens = regexp(data.AXIS_ACT{i}, 'A(\d)\s+([-]?[\d.]+(?:E[-+]?\d+)?)', 'tokens');
    for k = 1:min(6, length(tokens))
        axIdx = str2double(tokens{k}{1});
        if axIdx >= 1 && axIdx <= 6
            q(i, axIdx) = deg2rad(str2double(tokens{k}{2}));
        end
    end
end

q_smooth = sgolayfilt(q, 2, 7);
q_dot  = zeros(size(q));
q_ddot = zeros(size(q));
for j = 1:6
    q_dot(:,j)  = gradient(q_smooth(:,j), dt);
    q_ddot(:,j) = gradient(q_dot(:,j), dt); 
end

%% 3. Gerçek Torkları Çek
tau_real = zeros(numRows, 6);
torqCols = {'TORQUE_A1','TORQUE_A2','TORQUE_A3','TORQUE_A4','TORQUE_A5','TORQUE_A6'};
colNames = data.Properties.VariableNames;
for j = 1:6
    colIdx = find(strcmpi(colNames, torqCols{j}), 1);
    if ~isempty(colIdx)
        tau_real(:,j) = str2double(data.(colNames{colIdx}));
    end
end

%% 4. Altın Veriyi (BRAKE_SIG == 63) Filtrele
brake_vals = str2double(data.BRAKE_SIG);
valid_idx = find(brake_vals == 63);
fprintf('Altın Veri Seti (Frenler Açık): %d satır bulundu.\n', length(valid_idx));

q_valid      = q(valid_idx, :);
q_dot_valid  = q_dot(valid_idx, :);
q_ddot_valid = q_ddot(valid_idx, :);
tau_real_valid = tau_real(valid_idx, :);
t_valid      = t(valid_idx);

%% 5. URDF Hesaplaması (Sadece Altın Veri İçin)
fprintf('URDF Torkları Hesaplanıyor...\n');
robot = importrobot('robot.urdf', 'DataFormat', 'column');
robot.Gravity = [0 0 -9.81];
tau_model_valid = zeros(length(valid_idx), 6);
for idx = 1:length(valid_idx)
    tau_model_valid(idx,:) = inverseDynamics(robot, q_valid(idx,:)', q_dot_valid(idx,:)', q_ddot_valid(idx,:)')';
end

% ---> EKLENEN KISIM: Eksen Yönü (Sign Convention) Düzeltmesi <---
% KUKA'nın motor yönü ile URDF'nin koordinat yönünü hizalamak ve
% aradaki gerçek hata payını (Sim2Real Gap) görebilmek için -1 ile çarpıyoruz.
tau_model_valid = tau_model_valid * -1;
%% 6. YAPAY ZEKA (GREY-BOX) EĞİTİMİ (A2 EKSENİ İÇİN)
fprintf('\nA2 Ekseni İçin Random Forest Modeli Eğitiliyor...\n');

% ML Modelinin Girdileri (Özellikler / Features):
% 6 Eksenin Açısı, 6 Eksenin Hızı ve URDF'nin Tahmin Ettiği Tork
X_features = [q_valid, q_dot_valid, tau_model_valid(:, 2)]; 

% ML Modelinin Çıktısı (Hedef / Target): KUKA'nın Gerçek Torku
Y_target = tau_real_valid(:, 2);

% Veriyi Eğitim (%80) ve Test (%20) olarak bölelim
cv = cvpartition(size(X_features, 1), 'HoldOut', 0.2);
idx_train = training(cv);
idx_test  = test(cv);

X_train = X_features(idx_train, :);
Y_train = Y_target(idx_train, :);
X_test  = X_features(idx_test, :);
Y_test  = Y_target(idx_test, :);

% Eğitimi Başlat (Ağaç tabanlı Ensemble algoritması)
% (Statistics and Machine Learning Toolbox gerektirir)
mdl_A2 = fitrensemble(X_train, Y_train, 'Method', 'Bag', 'NumLearningCycles', 50);

%% 7. TAHMİN VE HATA KARŞILAŞTIRMASI
% Yapay Zekadan Test verisi için tahmin yapmasını isteyelim
tau_ML_test = predict(mdl_A2, X_test);

% URDF'nin aynı test verisindeki hatası
urdf_residual_test = Y_test - tau_model_valid(idx_test, 2);
urdf_rms_test = rms(urdf_residual_test);

% Yapay Zekanın hatası
ML_residual_test = Y_test - tau_ML_test;
ML_rms_test = rms(ML_residual_test);

fprintf('--- A2 EKSENİ SONUÇLARI (TEST VERİSİNDE) ---\n');
fprintf('Sadece URDF (Fiziksel) RMS Hatası: %.4f Nm\n', urdf_rms_test);
fprintf('Grey-Box (Yapay Zeka) RMS Hatası : %.4f Nm\n', ML_rms_test);

%% 8. GÖRSELLEŞTİRME
figure('Name','URDF vs Yapay Zeka Karşılaştırması','NumberTitle','off');
plot(Y_test, 'b-', 'LineWidth', 1.5); hold on;
plot(tau_ML_test, 'g--', 'LineWidth', 1.5);
plot(tau_model_valid(idx_test, 2), 'r:', 'LineWidth', 1.5);
title('A2 Ekseni: Gerçek Tork vs YZ Tahmini vs URDF');
legend('Gerçek (KUKA)', 'Yapay Zeka (Grey-Box)', 'Teorik (URDF)');
ylabel('Tork (Nm)'); xlabel('Test Verisi Örnekleri'); grid on;


%% 9. PRESENTATION TABLE (Performance Metrics) 
fprintf('Generating presentation table...\n');

% 1. MISSING CALCULATIONS (R-Squared and Improvement Ratio)
SStot = sum((Y_test - mean(Y_test)).^2);
SSres_ML = sum((Y_test - tau_ML_test).^2);
R_kare_ML = 1 - (SSres_ML / SStot);

SSres_URDF = sum((Y_test - tau_model_valid(idx_test, 2)).^2);
R_kare_URDF = 1 - (SSres_URDF / SStot);

iyilesme_orani = ((urdf_rms_test - ML_rms_test) / urdf_rms_test) * 100;

% 2. Create Figure Window (White Background)
fig_table_corrected = figure('Name', 'Model Performance Table', 'NumberTitle', 'off', ...
    'Position', [100, 100, 850, 150], 'Color', 'white');

% 3. Column Names (Plain text)
sutunIsimleri = {'Model Type', 'Approach', 'RMS Error', 'Performance', 'R-Squared (R²)'};

% 4. Table Data (Using previous RMS calculations)
tabloVerisi = {
    'Pure Physical Model', 'URDF Only (Frictionless)', sprintf('%.2f Nm', urdf_rms_test), ...
    'Baseline', sprintf('%.2f %%', R_kare_URDF * 100);
    
    'Grey-Box Model', 'URDF + Random Forest', sprintf('%.2f Nm', ML_rms_test), ...
    sprintf('%.1f%% Error Reduction', iyilesme_orani), sprintf('%.2f %%', R_kare_ML * 100)
};

% 5. UI Table Settings
t = uitable('Parent', fig_table_corrected, 'Data', tabloVerisi, ...
    'ColumnName', sutunIsimleri, 'RowName', [], ...
    'Units', 'normalized', 'Position', [0.02 0.05 0.96 0.90], ...
    'FontSize', 14, 'FontName', 'Calibri');

% FORCE TEXT COLOR TO BLACK FOR READABILITY
t.ForegroundColor = [0 0 0]; 

% Adjust Column Widths to fit English words perfectly
t.ColumnWidth = {160, 200, 110, 190, 140};

% Keep the elegant zebra-striped background colors
t.BackgroundColor = [1 1 1; 0.94 0.98 0.94];