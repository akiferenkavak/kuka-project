%% KUKA Dinamik Beyin V12 - GREY-BOX AI MODEL (Random Forest)
%  Değişiklikler v11'e göre:
%  - Per-axis sign + scale düzeltmesi (global -1 kaldırıldı)
%  - KUKA'nın kendi VEL_AXIS_ACT sinyalleri kullanılıyor (gradient yerine)
%  - Gravity model hatası (tool kütlesi) cos(q2) fit ile düzeltiliyor
%  - 4 model karşılaştırması: URDF / +Gravity / +Friction / Grey-Box AI
clc; clear; close all;

%% ================================================================
%% 1. Veri Yükleme ve Zaman Hazırlığı
%% ================================================================
fprintf('Veri yukleniyor...\n');
opts = delimitedTextImportOptions("NumVariables", 32, "Delimiter", ";", ...
    "VariableNamesLine", 1, "DataLines", [2, Inf]);
opts.VariableTypes = repmat({'char'}, 1, 32);
data = readtable('kuka_log_900scnd_100hz(=5,8hz).csv', opts);
numRows  = height(data);
colNames = data.Properties.VariableNames;

ts = datetime(data.timestamp, 'InputFormat', 'yyyy-MM-dd HH:mm:ss.SSS');
t  = seconds(ts - ts(1));
dt = median(diff(t));
fprintf('  Toplam satir: %d  |  dt=%.4f s  |  Sure=%.1f s\n', ...
    numRows, dt, t(end));

%% ================================================================
%% 2. Pozisyon Parse (AXIS_ACT — derece → radyan)
%% ================================================================
fprintf('Pozisyonlar isleniyor...\n');
q = zeros(numRows, 6);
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

%% ================================================================
%% 2b. KUKA'nın Kendi Hız Sinyallerini Kullan (VEL_AXIS_ACT_Ax)
%%     Bu kolonlar deg/s cinsinden — gradient yerine bunları kullan
%% ================================================================
fprintf('KUKA hiz sinyalleri okunuyor (VEL_AXIS_ACT)...\n');
velCols = {'VEL_AXIS_ACT_A1','VEL_AXIS_ACT_A2','VEL_AXIS_ACT_A3', ...
           'VEL_AXIS_ACT_A4','VEL_AXIS_ACT_A5','VEL_AXIS_ACT_A6'};

q_dot = zeros(numRows, 6);
for j = 1:6
    colIdx = find(strcmpi(colNames, velCols{j}), 1);
    if ~isempty(colIdx)
        q_dot(:,j) = deg2rad(str2double(data.(colNames{colIdx})));
        fprintf('  A%d hiz kolonu bulundu: %s\n', j, colNames{colIdx});
    else
        % Fallback: gradient (kolonun olmadığı durumda)
        fprintf('  A%d VEL kolonu bulunamadi, gradient kullaniliyor.\n', j);
        q_smooth    = sgolayfilt(q(:,j), 2, 7);
        q_dot(:,j)  = gradient(q_smooth, dt);
    end
end

% ivme: KUKA hız sinyalinden sayısal türev (bir kez türev — çok daha temiz)
q_ddot = zeros(numRows, 6);
for j = 1:6
    q_ddot(:,j) = gradient(q_dot(:,j), dt);
end

fprintf('  A2 hiz ozeti: max=%.4f rad/s, p95=%.4f rad/s\n', ...
    max(abs(q_dot(:,2))), prctile(abs(q_dot(:,2)), 95));

%% ================================================================
%% 3. Gerçek Torkları Çek (TORQUE_Ax)
%% ================================================================
fprintf('Gercek torklar okunuyor...\n');
tau_real = zeros(numRows, 6);
torqCols = {'TORQUE_A1','TORQUE_A2','TORQUE_A3', ...
            'TORQUE_A4','TORQUE_A5','TORQUE_A6'};
for j = 1:6
    colIdx = find(strcmpi(colNames, torqCols{j}), 1);
    if ~isempty(colIdx)
        tau_real(:,j) = str2double(data.(colNames{colIdx}));
    end
end

%% ================================================================
%% 4. Altın Veri Filtresi (BRAKE_SIG == 63 → tüm frenler açık)
%% ================================================================
brake_vals = str2double(data.BRAKE_SIG);
valid_idx  = find(brake_vals == 63);
fprintf('Altin Veri Seti (BRAKE_SIG=63): %d satir\n', length(valid_idx));

q_valid      = q(valid_idx, :);
q_dot_valid  = q_dot(valid_idx, :);
q_ddot_valid = q_ddot(valid_idx, :);
tau_real_valid = tau_real(valid_idx, :);
t_valid      = t(valid_idx);

%% ================================================================
%% 5. URDF Ters Dinamik (Sadece Altın Veri)
%% ================================================================
fprintf('URDF torklari hesaplaniyor...\n');
robot = importrobot('robot.urdf', 'DataFormat', 'column');
robot.Gravity = [0 0 -9.81];

tau_model_valid = zeros(length(valid_idx), 6);
for idx = 1:length(valid_idx)
    tau_model_valid(idx,:) = inverseDynamics(robot, ...
        q_valid(idx,:)', ...
        q_dot_valid(idx,:)', ...    % KUKA'nın kendi hızı
        q_ddot_valid(idx,:)')';     % KUKA hızından tek türev
end

%% ================================================================
%% 5a. Per-Axis İşaret + Ölçek Düzeltmesi
%%     (Ampirik oranlardan belirlendi — scatter analizine bakın)
%% ================================================================
% A1: +1.05  işaret doğru, ölçek ~1
% A2: -0.86  ters işaret, hafif underestimate
% A3: +3.11  işaret doğru (global -1 sonrası), 3x ölçek farkı
% A4: +9.25  işaret doğru (global -1 sonrası), 9x ölçek farkı (gearbox)
% A5: -3.69  ters işaret, 3.7x ölçek farkı
% A6:  0     URDF anlamsız (ratio=197), AI veriyle öğrenir

per_axis_factor = [-1*1.05, -1*0.86, +1*3.11, +1*9.25, -1*3.69, 0];
tau_model_valid = tau_model_valid .* per_axis_factor;

fprintf('\nPer-axis duzeltme uygulandi:\n');
for j = 1:6
    if per_axis_factor(j) == 0
        fprintf('  A%d: devre disi (ratio anlamsiz)\n', j);
    else
        fprintf('  A%d: x%.3f\n', j, per_axis_factor(j));
    end
end


% VEL_AXIS_ACT işaret konvansiyonu per-axis factor ile tutarsız
% b_viscous negatif çıktıysa o eksen için hız işaretini ters çevir
vel_sign_correction = [-1, -1, +1, -1, -1, +1];
%  A1:-1  A2:-1  A3:+1  A4:-1  A5:-1  A6:+1
%  (b_viscous sonuçlarından belirlendi: negatif → o eksen ters)

q_dot_valid = q_dot_valid .* vel_sign_correction;
% (q_ddot_valid de aynı şekilde)
q_ddot_valid = q_ddot_valid .* vel_sign_correction;

%% ================================================================
%% 5b. Gravity Model Hatası — Tool/Payload Kütlesi Tahmini
%%     Robot quasi-statik çalışıyor (max vel A2 = 0.069 rad/s)
%%     Asıl hata kaynağı URDF'de eksik tool/flange kütlesi
%%     delta_tau ≈ k1*cos(q2) + k2  (lineer fit)
%% ================================================================
fprintf('\nGravity model hatasi analiz ediliyor...\n');

residual_raw = tau_real_valid - tau_model_valid;  % tüm eksenler için artık

% A2 için cos(q2) bazlı gravity fit
cos_q2   = cos(q_valid(:,2));
A_grav   = [cos_q2, ones(size(cos_q2))];   % [cos(q2), 1]
params_gravity_A2 = A_grav \ residual_raw(:,2);

tau_gravity_correction_A2 = A_grav * params_gravity_A2;

% Tahmini fiziksel parametreler (A2 eksenine göre)
g      = 9.81;
L_eff  = 1.5;   % A2 ekseninden flansa yaklaşık uzaklık [m]
m_tool_est = params_gravity_A2(1) / (g * L_eff);

fprintf('  cos(q2) katsayisi : %8.2f Nm\n', params_gravity_A2(1));
fprintf('  Sabit offset      : %8.2f Nm\n', params_gravity_A2(2));
fprintf('  Tahmini tool mass : %8.2f kg  (L_eff=%.1f m varsayimiyla)\n', ...
    m_tool_est, L_eff);

% Gravity-düzeltilmiş URDF modeli (tüm eksenler için)
% Şimdilik sadece A2 için uyguluyoruz (en büyük etki orada)
tau_model_gravity = tau_model_valid;
tau_model_gravity(:,2) = tau_model_valid(:,2) + tau_gravity_correction_A2;

rms_urdf_raw     = rms(residual_raw(:,2));
rms_after_grav   = rms(tau_real_valid(:,2) - tau_model_gravity(:,2));
fprintf('  A2 artik RMS: %.2f → %.2f Nm  (gravity duzeltmesi: %.1f%%)\n', ...
    rms_urdf_raw, rms_after_grav, ...
    (rms_urdf_raw - rms_after_grav)/rms_urdf_raw*100);

%% ================================================================
%% 5c. Sürtünme Parametrelerini Veriden Tahmin Et
%%     tau_f = b*q_dot + c*sign(q_dot)
%%     Gravity-düzeltilmiş artık üzerine fit yap
%% ================================================================
fprintf('\nSurtunme katsayilari tahmin ediliyor...\n');

b_viscous  = zeros(1, 6);
c_coulomb  = zeros(1, 6);
tau_friction_valid = zeros(size(tau_real_valid));

for j = 1:6
    % Gravity-düzeltilmiş artık
    if j == 2
        residual_j = tau_real_valid(:,j) - tau_model_gravity(:,j);
    else
        residual_j = tau_real_valid(:,j) - tau_model_valid(:,j);
    end

    qdot_j = q_dot_valid(:,j);

    % Alt %10 hızı at (durağan bölgede Coulomb belirsizleşir)
    speed_threshold = prctile(abs(qdot_j), 10);
    mask = abs(qdot_j) > speed_threshold;

    if sum(mask) < 50
        fprintf('  A%d: Yeterli hiz verisi yok, atlaniyor.\n', j);
        continue;
    end

    A_reg  = [qdot_j(mask), sign(qdot_j(mask))];
    params = A_reg \ residual_j(mask);
    b_viscous(j) = params(1);
    c_coulomb(j) = params(2);

    tau_friction_valid(:,j) = b_viscous(j)  * qdot_j ...
                            + c_coulomb(j)  * sign(qdot_j);

    rms_before = rms(residual_j);
    rms_after  = rms(residual_j - tau_friction_valid(:,j));
    fprintf('  A%d: b=%8.2f Nm·s/rad  c=%7.2f Nm  |  RMS: %.2f → %.2f Nm\n', ...
        j, b_viscous(j), c_coulomb(j), rms_before, rms_after);
end

%% ================================================================
%% 5d. Nihai Fiziksel Model (URDF + Gravity + Friction)
%% ================================================================
tau_model_full = tau_model_gravity + tau_friction_valid;

fprintf('\nSurtunme katsayilari ozeti:\n');
fprintf('  Eksen |  Viskoz b [Nm·s/rad]  |  Coulomb c [Nm]\n');
fprintf('  ------|-----------------------|----------------\n');
for j = 1:6
    fprintf('   A%d   |       %10.4f      |    %8.2f\n', ...
        j, b_viscous(j), c_coulomb(j));
end

%% ================================================================
%% 6. Grey-Box AI Eğitimi (A2 Ekseni)
%%    Features: q, q_dot (KUKA), tau_URDF_gravity_A2, tau_friction_A2
%% ================================================================
fprintf('\nA2 Ekseni icin Random Forest egitiliyor...\n');

X_features = [q_valid, ...                      % 6 eksen açısı
              q_dot_valid, ...                   % 6 eksen hızı (KUKA)
              tau_model_gravity(:,2), ...        % gravity-düz. URDF A2
              tau_friction_valid(:,2)];          % A2 sürtünme tahmini
% Toplam: 14 feature

Y_target = tau_real_valid(:,2);

% Train/Test split — %80/%20
cv       = cvpartition(size(X_features,1), 'HoldOut', 0.2);
idx_train = training(cv);
idx_test  = test(cv);

X_train = X_features(idx_train, :);
Y_train = Y_target(idx_train);
X_test  = X_features(idx_test,  :);
Y_test  = Y_target(idx_test);

mdl_A2 = fitrensemble(X_train, Y_train, 'Method', 'Bag', ...
    'NumLearningCycles', 50);

%% ================================================================
%% 7. Tahmin ve 4-Model Karşılaştırması
%% ================================================================
tau_ML_test = predict(mdl_A2, X_test);

% Test seti için tüm model çıktıları
tau_urdf_test    = tau_model_valid(idx_test,   2);
tau_grav_test    = tau_model_gravity(idx_test, 2);
tau_full_test    = tau_model_full(idx_test,    2);

% RMS hesapla
rms_urdf  = rms(Y_test - tau_urdf_test);
rms_grav  = rms(Y_test - tau_grav_test);
rms_full  = rms(Y_test - tau_full_test);
rms_ai    = rms(Y_test - tau_ML_test);

% İyileşme yüzdeleri (baseline = URDF only)
imp_grav  = (rms_urdf - rms_grav) / rms_urdf * 100;
imp_full  = (rms_urdf - rms_full) / rms_urdf * 100;
imp_ai    = (rms_urdf - rms_ai)   / rms_urdf * 100;
imp_ai_over_full = (rms_full - rms_ai) / rms_full * 100;

% R² hesapla
SStot       = sum((Y_test - mean(Y_test)).^2);
R2_urdf = 1 - sum((Y_test - tau_urdf_test).^2) / SStot;
R2_grav = 1 - sum((Y_test - tau_grav_test).^2) / SStot;
R2_full = 1 - sum((Y_test - tau_full_test).^2) / SStot;
R2_ai   = 1 - sum((Y_test - tau_ML_test  ).^2) / SStot;

fprintf('\n');
fprintf('===========================================================\n');
fprintf('   A2 EKSENI — 4 MODEL KARSILASTIRMASI (TEST SETI)\n');
fprintf('===========================================================\n');
fprintf('  Model                    |   RMS (Nm)  | Iyilesme |  R²\n');
fprintf('  -------------------------|-------------|----------|---------\n');
fprintf('  1) URDF only             | %9.2f   | baseline | %6.3f\n', rms_urdf, R2_urdf);
fprintf('  2) URDF + Gravity fix    | %9.2f   | %+6.1f%%  | %6.3f\n', rms_grav, imp_grav, R2_grav);
fprintf('  3) URDF + Grav + Friction| %9.2f   | %+6.1f%%  | %6.3f\n', rms_full, imp_full, R2_full);
fprintf('  4) Grey-Box AI           | %9.2f   | %+6.1f%%  | %6.3f\n', rms_ai,   imp_ai,   R2_ai);
fprintf('  ----------------------------------------------------------\n');
fprintf('  AI vs Fiziksel model     |             | %+6.1f%%  |\n', imp_ai_over_full);
fprintf('===========================================================\n');

%% ================================================================
%% 8. Görselleştirme
%% ================================================================

% --- Fig 1: 4-Model zaman serisi karşılaştırması ---
figure('Name','A2 Axis: 4-Model Comparison','NumberTitle','off', ...
    'Position',[50 50 1400 500]);
plot(Y_test,          'b-',  'LineWidth',1.5,  'DisplayName','Real (KUKA)');    hold on;
plot(tau_urdf_test,   'r:',  'LineWidth',1.5,  'DisplayName','URDF only');
plot(tau_grav_test,   'c--', 'LineWidth',1.2,  'DisplayName','URDF + Gravity');
plot(tau_full_test,   'm--', 'LineWidth',1.2,  'DisplayName','URDF + Grav + Fric');
plot(tau_ML_test,     'g--', 'LineWidth',1.8,  'DisplayName','Grey-Box AI');
legend('Location','best');
ylabel('Torque (Nm)'); xlabel('Test Samples');
title('A2 Axis: Real Torque vs Model Predictions');
grid on;

% --- Fig 2: Artık dağılımları (histogram) ---
figure('Name','Residual Distributions','NumberTitle','off', ...
    'Position',[50 600 1200 400]);
edges = linspace(-2000, 2000, 80);
subplot(1,4,1); histogram(Y_test - tau_urdf_test, edges,'FaceColor','r');
    title(sprintf('URDF only\nRMS=%.0f Nm', rms_urdf)); xlabel('Error (Nm)'); grid on;
subplot(1,4,2); histogram(Y_test - tau_grav_test, edges,'FaceColor','c');
    title(sprintf('+ Gravity fix\nRMS=%.0f Nm', rms_grav)); xlabel('Error (Nm)'); grid on;
subplot(1,4,3); histogram(Y_test - tau_full_test, edges,'FaceColor','m');
    title(sprintf('+ Friction\nRMS=%.0f Nm', rms_full)); xlabel('Error (Nm)'); grid on;
subplot(1,4,4); histogram(Y_test - tau_ML_test,   edges,'FaceColor','g');
    title(sprintf('Grey-Box AI\nRMS=%.0f Nm', rms_ai)); xlabel('Error (Nm)'); grid on;
sgtitle('A2 Residual Distributions — Test Set');

% --- Fig 3: Scatter (Predicted vs Real) ---
figure('Name','Predicted vs Real','NumberTitle','off', ...
    'Position',[1500 50 900 800]);
lims = [min(Y_test)-100, max(Y_test)+100];
models   = {tau_urdf_test, tau_grav_test, tau_full_test, tau_ML_test};
names    = {'URDF only','+ Gravity','+ Grav+Fric','Grey-Box AI'};
colors   = {'r','c','m','g'};
R2_vals  = [R2_urdf, R2_grav, R2_full, R2_ai];
for k = 1:4
    subplot(2,2,k);
    scatter(Y_test, models{k}, 3, colors{k}, 'filled', 'MarkerFaceAlpha',0.3);
    hold on; plot(lims, lims, 'k--', 'LineWidth',1);
    xlim(lims); ylim(lims);
    xlabel('Real (Nm)'); ylabel('Predicted (Nm)');
    title(sprintf('%s  R²=%.3f', names{k}, R2_vals(k)));
    grid on;
end
sgtitle('A2: Predicted vs Real Torque');

% --- Fig 4: Sign & Scale diagnostics (düzeltme sonrası) ---
figure('Name','Sign & Scale Diagnostics (After Correction)','NumberTitle','off');
for j = 1:6
    subplot(2,3,j);
    scatter(tau_model_valid(:,j), tau_real_valid(:,j), ...
        2, 'filled', 'MarkerFaceAlpha',0.1);
    xlabel('URDF Torque (Nm)'); ylabel('Real Torque (Nm)');
    title(sprintf('A%d', j));
    refline(1,0); grid on;
end
sgtitle('Per-axis: URDF vs Real (after correction)');

%% ================================================================
%% 9. Sunum Tablosu (4 Satır)
%% ================================================================
fprintf('\nSunum tablosu olusturuluyor...\n');

fig_tbl = figure('Name','Model Performance Table','NumberTitle','off', ...
    'Position',[100 100 1000 200],'Color','white');

cols = {'Model','Approach','RMS Error','Improvement vs URDF','R²'};
data_tbl = {
    'Physical (baseline)',  'URDF only (frictionless)', ...
        sprintf('%.0f Nm', rms_urdf),  '—',  sprintf('%.3f', R2_urdf);
    'Physical + Gravity',   'URDF + tool mass fix', ...
        sprintf('%.0f Nm', rms_grav),  sprintf('%+.1f%%', imp_grav), sprintf('%.3f', R2_grav);
    'Physical + Grav+Fric', 'URDF + gravity + friction', ...
        sprintf('%.0f Nm', rms_full),  sprintf('%+.1f%%', imp_full), sprintf('%.3f', R2_full);
    'Grey-Box AI',          'URDF + Random Forest (14 features)', ...
        sprintf('%.0f Nm', rms_ai),    sprintf('%+.1f%%', imp_ai),   sprintf('%.3f', R2_ai);
};

tbl = uitable('Parent', fig_tbl, 'Data', data_tbl, ...
    'ColumnName', cols, 'RowName', [], ...
    'Units','normalized','Position',[0.01 0.02 0.98 0.96], ...
    'FontSize', 13, 'FontName', 'Calibri');
tbl.ForegroundColor = [0 0 0];
tbl.ColumnWidth     = {170, 250, 100, 180, 70};
tbl.BackgroundColor = [1 1 1; 0.97 0.97 1; 0.97 1 0.97; 0.94 0.98 0.94];

fprintf('Tamamlandi.\n');


%% 10. ANOMALİ TESPİT EŞİĞİ
residual_test = Y_test - tau_ML_test;
mu    = mean(residual_test);
sigma = std(residual_test);

fprintf('\n--- ANOMALİ EŞİKLERİ (A2) ---\n');
fprintf('  Normal aralik (mu ± 2σ): [%.1f, %.1f] Nm\n', mu-2*sigma, mu+2*sigma);
fprintf('  Uyari esigi  (mu + 2σ) : %.1f Nm\n', mu + 2*sigma);
fprintf('  Alarm esigi  (mu + 3σ) : %.1f Nm\n', mu + 3*sigma);

% Zaman serisi üzerinde eşiği göster
figure('Name','Anomaly Threshold Visualization');
plot(residual_test, 'b-', 'LineWidth', 1); hold on;
yline(mu + 2*sigma, 'y--', '2σ warning', 'LineWidth', 1.5);
yline(mu + 3*sigma, 'r-',  '3σ alarm',   'LineWidth', 2);
yline(mu - 2*sigma, 'y--', 'LineWidth', 1.5);
yline(mu - 3*sigma, 'r-',  'LineWidth', 2);
yline(mu, 'g:', 'mean', 'LineWidth', 1);
xlabel('Test Samples'); ylabel('Residual (Nm)');
title('A2: AI Residuals with Anomaly Thresholds');
legend('Residual','±2σ warning','±3σ alarm'); grid on;