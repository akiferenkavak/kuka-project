%% KUKA Dinamik Beyin V6 - BÜYÜK VERİ ML MODELİ (Tüm Eklemler + İvme)
clc; clear; close all;

%% 1. Dosyayı Yükle
opts = delimitedTextImportOptions("NumVariables", 31, "Delimiter", ";", ...
    "VariableNamesLine", 1, "DataLines", [2, Inf]);
opts.VariableTypes = repmat({'char'}, 1, 31);
data = readtable('kuka_log_900scnd_100hz(=5,8hz).csv', opts);

%% 2. Zaman Bilgisi
ts = datetime(data.timestamp, 'InputFormat', 'yyyy-MM-dd HH:mm:ss.SSS');
t  = seconds(ts - ts(1));
dt = median(diff(t));

%% 3. Pozisyonları (q) Parse Et
numRows = height(data);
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

%% 4. Savitzky-Golay ile Hız (q_dot) ve İvme (q_ddot) Hesaplama
% EKSİK OLAN KISIM EKLENDİ!
order = 2; frame = 7;
q_smooth = sgolayfilt(q, order, frame);
q_dot  = zeros(size(q));
q_ddot = zeros(size(q));
for j = 1:6
    q_dot(:,j)  = gradient(q_smooth(:,j), dt);
    q_ddot(:,j) = gradient(q_dot(:,j), dt); 
end

%% 5. Gerçek Torkları Çek (Hedef Değişken)
tau_real = zeros(numRows, 6);
torqCols = {'TORQUE_A1','TORQUE_A2','TORQUE_A3','TORQUE_A4','TORQUE_A5','TORQUE_A6'};
colNames = data.Properties.VariableNames;
for j = 1:6
    idx = find(strcmpi(colNames, torqCols{j}), 1);
    if ~isempty(idx)
        tau_real(:,j) = str2double(data.(colNames{idx}));
    end
end

%% 6. Makine Öğrenmesi Modeli Eğitimi (A2 için)
fprintf('\n--- Makine Öğrenmesi Modeli Eğitiliyor (A2) ---\n');

% BÜYÜK DEĞİŞİKLİK: 6 Eklem * 3 Parametre (q, q_dot, q_ddot) = 18 Özellik
X_features = [q, q_dot, q_ddot]; 
Y_target = tau_real(:,2); 

% Veriyi RASTGELE bölüyoruz (%70 Eğitim, %30 Test)
cv = cvpartition(numRows, 'HoldOut', 0.30);
idx_train = training(cv);
idx_test = test(cv);

X_train = X_features(idx_train, :);
Y_train = Y_target(idx_train, :);

X_test = X_features(idx_test, :);
Y_test = Y_target(idx_test, :);
t_test = t(idx_test); 

% Random Forest Eğitimi
tic;
ml_model_A2 = fitrensemble(X_train, Y_train, 'Method', 'Bag', 'NumLearningCycles', 50);
egitim_suresi = toc;
fprintf('Eğitim Tamamlandı! (Süre: %.2f saniye)\n', egitim_suresi);

%% 7. Test Verisinde Tahmin ve Anomali Analizi
tau_ml_predicted = predict(ml_model_A2, X_test);

residual_ml = Y_test - tau_ml_predicted;
rms_error_ml = rms(residual_ml);

fprintf('A2 ML Test RMS Hatası: %.4f Nm\n', rms_error_ml);

% 3-Sigma Anomali Eşiği
anomali_esigi = 3 * std(residual_ml);
fprintf('A2 Anomali Eşiği (+/-): %.4f Nm\n', anomali_esigi);

%% 8. Sonuçları Görselleştirme
% (Grafik spagettiye dönmesin diye x eksenini (zamanı) sıraya diziyoruz)
[t_test_sorted, sortIdx] = sort(t_test);
Y_test_sorted = Y_test(sortIdx);
tau_ml_predicted_sorted = tau_ml_predicted(sortIdx);
residual_ml_sorted = residual_ml(sortIdx);

figure('Name','ML Tork Tahmini vs Gerçek (Test Seti)','NumberTitle','off');
subplot(2,1,1);
plot(t_test_sorted, Y_test_sorted, 'b', 'LineWidth', 1.5); hold on;
plot(t_test_sorted, tau_ml_predicted_sorted, 'r--', 'LineWidth', 1.5);
title('Test Verisinde A2 Tork Tahmini (18 Özellikli AI Modeli)');
legend('Gerçek KUKA Torku', 'Yapay Zeka Tahmini');
ylabel('Tork (Nm)'); grid on;

subplot(2,1,2);
plot(t_test_sorted, residual_ml_sorted, 'k', 'LineWidth', 1.2); hold on;
yline(anomali_esigi, 'r--', 'LineWidth', 1.5, 'Label', '+3\sigma Eşiği');
yline(-anomali_esigi, 'r--', 'LineWidth', 1.5, 'Label', '-3\sigma Eşiği');
title(sprintf('Anomali Sinyali (RMS: %.2f Nm)', rms_error_ml));
ylabel('Hata (Nm)'); xlabel('Zaman (sn)'); grid on;