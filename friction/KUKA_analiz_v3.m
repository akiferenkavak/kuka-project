%% KUKA Dynamic Brain V14 — Residual Learning Edition (Fixed)
clc; clear; close all;

%% =========================================================
%% 1. LOAD DATA
%% =========================================================
opts = delimitedTextImportOptions("NumVariables", 32, "Delimiter", ";", ...
    "VariableNamesLine", 1, "DataLines", [2, Inf]);
opts.VariableTypes = repmat({'char'}, 1, 32);

data = readtable('kuka_log_900scnd_100hz(=5,8hz).csv', opts);
numRows = height(data);
colNames = data.Properties.VariableNames;

ts = datetime(data.timestamp, 'InputFormat','yyyy-MM-dd HH:mm:ss.SSS');
t  = seconds(ts - ts(1));
dt = median(diff(t));

%% =========================================================
%% 2. POSITION
%% =========================================================
q = zeros(numRows,6);

for i=1:numRows
    tokens = regexp(data.AXIS_ACT{i}, ...
        'A(\d)\s+([-]?[\d.]+(?:E[-+]?\d+)?)','tokens');
    for k=1:length(tokens)
        idx = str2double(tokens{k}{1});
        q(i,idx) = deg2rad(str2double(tokens{k}{2}));
    end
end

%% =========================================================
%% 3. VELOCITY (REAL)
%% =========================================================
velCols = {'VEL_AXIS_ACT_A1','VEL_AXIS_ACT_A2','VEL_AXIS_ACT_A3', ...
           'VEL_AXIS_ACT_A4','VEL_AXIS_ACT_A5','VEL_AXIS_ACT_A6'};

q_dot = zeros(numRows,6);

for j=1:6
    idx = find(strcmpi(colNames, velCols{j}),1);
    q_dot(:,j) = deg2rad(str2double(data.(colNames{idx})));
end

%% Acceleration
q_ddot = zeros(numRows,6);
for j=1:6
    q_ddot(:,j) = gradient(q_dot(:,j), dt);
end

%% =========================================================
%% 4. TORQUE
%% =========================================================
tau_real = zeros(numRows,6);
torqCols = {'TORQUE_A1','TORQUE_A2','TORQUE_A3','TORQUE_A4','TORQUE_A5','TORQUE_A6'};

for j=1:6
    idx = find(strcmpi(colNames, torqCols{j}),1);
    tau_real(:,j) = str2double(data.(colNames{idx}));
end

%% =========================================================
%% 5. FILTER
%% =========================================================
valid_idx = find(str2double(data.BRAKE_SIG)==63);

q_valid = q(valid_idx,:);
q_dot_valid = q_dot(valid_idx,:);
q_ddot_valid = q_ddot(valid_idx,:);
tau_real_valid = tau_real(valid_idx,:);

%% =========================================================
%% 6. URDF MODEL
%% =========================================================
robot = importrobot('robot.urdf','DataFormat','column');
robot.Gravity = [0 0 -9.81];

% Home config artık doğrudan inverseDynamics'te kullanılacak, dot indexing problemi çözülmüş oldu
config = homeConfiguration(robot);  % Sadece referans, değiştirmeye gerek yok

tau_model = zeros(length(valid_idx),6);
for i=1:length(valid_idx)
    tau_model(i,:) = inverseDynamics(robot, ...
        q_valid(i,:)', q_dot_valid(i,:)', q_ddot_valid(i,:)')';
end

%% =========================================================
%% 7. GRAVITY CORRECTION (cos + sin)
%% =========================================================
residual_raw = tau_real_valid - tau_model;

q2 = q_valid(:,2);
A_grav = [cos(q2), sin(q2), ones(size(q2))];
params_grav = A_grav \ residual_raw(:,2);
tau_grav_corr = A_grav * params_grav;

tau_model(:,2) = tau_model(:,2) + tau_grav_corr;

%% =========================================================
%% 8. FRICTION MODEL (STABLE)
%% =========================================================
b = zeros(1,6); c = zeros(1,6); d = zeros(1,6);
tau_fric = zeros(size(tau_model));

for j=1:6
    res = tau_real_valid(:,j) - tau_model(:,j);
    v = q_dot_valid(:,j);
    
    mask = abs(v) > prctile(abs(v),15);
    A = [v(mask), sign(v(mask)), v(mask).^2];
    
    params = A \ res(mask);
    
    % CLAMP (çok önemli)
    b(j) = max(min(params(1), 300), -300);
    c(j) = params(2);
    d(j) = params(3);
    
    tau_fric(:,j) = b(j)*v + c(j)*sign(v) + d(j)*(v.^2);
end

tau_model_full = tau_model + tau_fric;

%% =========================================================
%% 9. RESIDUAL LEARNING
%% =========================================================
residual_target = tau_real_valid(:,2) - tau_model_full(:,2);

%% =========================================================
%% 10. FEATURE ENGINEERING
%% =========================================================
X = [q_valid, q_dot_valid, q_ddot_valid, tau_model(:,2), tau_fric(:,2), q_dot_valid(:,2).^2];
Y = residual_target;

%% =========================================================
%% 11. TRAIN
%% =========================================================
cv = cvpartition(size(X,1),'HoldOut',0.2);
X_train = X(training(cv),:);
Y_train = Y(training(cv));
X_test  = X(test(cv),:);
Y_test  = tau_real_valid(test(cv),2);

mdl = fitrensemble(X_train,Y_train, ...
    'Method','Bag', 'NumLearningCycles',120, 'Learners','tree');

%% =========================================================
%% 12. PREDICTION (RESIDUAL + PHYSICS)
%% =========================================================
residual_pred = predict(mdl, X_test);
tau_phys_test = tau_model_full(test(cv),2);
tau_final = tau_phys_test + residual_pred;

%% =========================================================
%% 13. METRICS
%% =========================================================
rms_phys  = rms(Y_test - tau_phys_test);
rms_final = rms(Y_test - tau_final);
R2 = 1 - sum((Y_test - tau_final).^2) / sum((Y_test - mean(Y_test)).^2);

fprintf('\n--- RESULTS V14 FIXED ---\n');
fprintf('Physics RMS : %.2f Nm\n', rms_phys);
fprintf('Final RMS   : %.2f Nm\n', rms_final);
fprintf('R2          : %.3f\n', R2);

%% =========================================================
%% 14. DIAGNOSTICS
%% =========================================================
figure;
scatter(q_dot_valid(:,2), residual_raw(:,2),5,'filled');
title('Raw residual vs velocity');
xlabel('Velocity'); ylabel('Residual'); grid on;

figure;
scatter(q_dot_valid(:,2), residual_target,5,'filled');
title('Residual after physics');
xlabel('Velocity'); ylabel('Residual'); grid on;

%% =========================================================
%% 15. VISUALIZATION
%% =========================================================
figure;
plot(Y_test,'b'); hold on;
plot(tau_phys_test,'r');
plot(tau_final,'g');
legend('Real','Physics','Final (Physics + AI)');
title('Final Comparison');

figure;
scatter(Y_test, tau_final,5,'filled');
hold on; plot([min(Y_test) max(Y_test)], [min(Y_test) max(Y_test)],'k--');
title('Final Prediction vs Real'); grid on;