%% KUKA Fren (BRAKE_SIG) Analizörü
clc; clear;

% Dosyayı Yükle
fprintf('Veri yükleniyor, lütfen bekleyin...\n');
opts = delimitedTextImportOptions("NumVariables", 32, "Delimiter", ";", ...
    "VariableNamesLine", 1, "DataLines", [2, Inf]);
opts.VariableTypes = repmat({'char'}, 1, 32);
data = readtable('kuka_log_900scnd_100hz(=5,8hz).csv', opts);

% BRAKE_SIG Sütununu Çek ve Sayısala Çevir
brake_vals = str2double(data.BRAKE_SIG);
total_rows = length(brake_vals);

% Benzersiz değerleri ve kaç satır tekrar ettiklerini bul
[unique_vals, ~, idx] = unique(brake_vals);
counts = accumarray(idx, 1);

% Sonuçları Ekrana Yazdır
fprintf('\n=== KUKA ROBOTU 900 SANİYELİK FREN ANALİZİ ===\n');
fprintf('Toplam Satır: %d\n\n', total_rows);
fprintf('%-10s | %-15s | %-10s | %s\n', 'SİNYAL', 'SATIR SAYISI', 'ORAN (%)', 'AÇIK FRENLER (MOTOR AKTİF)');
fprintf(repmat('-', 1, 85));
fprintf('\n');

for i = 1:length(unique_vals)
    val = unique_vals(i);
    count = counts(i);
    oran = (count / total_rows) * 100;
    
    % Bitmask çözücü
    acik_eksenler = '';
    for bit = 0:5
        if bitand(val, 2^bit)
            acik_eksenler = [acik_eksenler, sprintf('A%d ', bit+1)];
        end
    end
    
    if isempty(acik_eksenler)
        acik_eksenler = 'HİÇBİRİ (Tamamen Kilitli)';
    end
    if val == 63
        acik_eksenler = 'HEPSİ (1-2-3-4-5-6)';
    end
    
    fprintf('%-10d | %-15d | %-10.2f | %s\n', val, count, oran, acik_eksenler);
end
fprintf(repmat('-', 1, 85));
fprintf('\n');