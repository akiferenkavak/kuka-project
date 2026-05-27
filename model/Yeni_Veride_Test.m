%% SENTETİK HATA ENJEKSİYONU İLE TEST (Synthetic Fault Injection)
clc; clear; close all;

% 1. Eğitilmiş Modelleri Yükle
fprintf('1. Eğitilmiş Modeller Yükleniyor...\n');
load('Kuka_AnaEksen_Modelleri.mat', 'modeller', 'esikler');

% 2. Orijinal (Sağlıklı) Eğitim Verisini Tekrar Yükle (dt sorununu aşmak için)
fprintf('2. Orijinal Veri Yükleniyor...\n');
opts = delimitedTextImportOptions("NumVariables", 32, "Delimiter", ";", "VariableNamesLine", 1, "DataLines", [2, Inf]);
opts.VariableTypes = repmat({'char'}, 1, 32);
data = readtable('kuka_log_900scnd_100hz(=5,8hz).csv', opts); % Orijinal dosyan
numRows = height(data);

ts = datetime(data.timestamp, 'InputFormat', 'yyyy-MM-dd HH:mm:ss.SSS');
t  = seconds(ts - ts(1)); dt = median(diff(t));

q = zeros(numRows, 6); tau_real = zeros(numRows, 6);
torqCols = {'TORQUE_A1','TORQUE_A2','TORQUE_A3'}; colNames = data.Properties.VariableNames;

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

fprintf('3. Kinematik ve Dinamik (URDF) Hesaplanıyor...\n');
robot = importrobot('robot.urdf', 'DataFormat', 'column'); robot.Gravity = [0 0 -9.81];
tau_model_valid = zeros(length(valid_idx), 6);
for idx = 1:length(valid_idx)
    tau_model_valid(idx,:) = inverseDynamics(robot, q_valid(idx,:)', q_dot_valid(idx,:)', q_ddot_valid(idx,:)')';
end

%% 4. HATA ENJEKSİYONU (FAULT INJECTION) - Sadece A2 Ekseni İçin
fprintf('4. A2 Eksenine Sentetik Arızalar Enjekte Ediliyor...\n');
N = length(valid_idx);
q2_start = floor(N * 0.25); % 2. Çeyrek Başı
q3_start = floor(N * 0.50); % 3. Çeyrek Başı
q3_end   = floor(N * 0.75); % 3. Çeyrek Sonu

% --- Senaryo 1: Anlık Çarpışma (Spike) - 2. Çeyrekte 10 örneklem boyunca +800 Nm ---
tau_real_valid(q2_start+50 : q2_start+60, 2) = tau_real_valid(q2_start+50 : q2_start+60, 2) + 800;

% --- Senaryo 2: Kalıcı Yük/Sürtünme - 3. Çeyrek boyunca sabit +600 Nm ---
tau_real_valid(q3_start : q3_end, 2) = tau_real_valid(q3_start : q3_end, 2) + 600;


%% 5. ANOMALİ KONTROLÜ VE GÖRSELLEŞTİRME
fprintf('\n--- SENTETİK TEST SONUÇLARI ---\n');
window_size = 5;

for j = 1:3
    mdl = modeller{j};
    threshold = esikler(j);
    
    % Test Özellikleri (YZ, q ve q_dot'a bakarak torku tahmin edecek)
    X_test = [q_valid, q_dot_valid, tau_model_valid(:, j)];
    Y_test = tau_real_valid(:, j); % Enjeksiyonlu (Bozulmuş) Gerçek Tork
    
    tau_ML_test = predict(mdl, X_test);
    
    residual = Y_test - tau_ML_test;
    filtered_residual = movmedian(residual, window_size);
    
    anomali_idx = find(abs(filtered_residual) > threshold);
    anomali_sayisi = length(anomali_idx);
    
    fprintf('A%d Ekseni -> Kayıtlı Eşik: %6.2f Nm | Bulunan Anomali: %d adet\n', j, threshold, anomali_sayisi);
    
    if j == 2
        figure('Name','Sentetik Hata Enjeksiyonu Testi (A2)','NumberTitle','off', 'Position', [100, 100, 1000, 500]);
        plot(residual, 'Color', [0.7 0.7 0.9], 'LineWidth', 1, 'DisplayName', 'Ham Hata (Enjeksiyonlu)'); hold on;
        plot(filtered_residual, 'Color', [0 0.6 0], 'LineWidth', 2, 'DisplayName', 'Filtreli Karar Mekanizması');
        
        yline(threshold, 'r--', 'LineWidth', 2, 'DisplayName', '+3 Sigma Eşiği');
        yline(-threshold, 'r--', 'LineWidth', 2, 'DisplayName', '-3 Sigma Eşiği');
        
        if anomali_sayisi > 0
            plot(anomali_idx, filtered_residual(anomali_idx), 'ro', 'MarkerSize', 5, 'MarkerFaceColor', 'r', 'DisplayName', 'YAKALANAN ANOMALİLER');
        end
        
        title('A2 Ekseni: Sentetik Hata Enjeksiyonu (Q2: Çarpışma, Q3: Kalıcı Yük)');
        xlabel('Örnekler (Zaman)'); ylabel('Hata [Nm]');
        legend('Location', 'Best'); grid on;
        ylim([-threshold*1.5, 1000]);
    end
end

