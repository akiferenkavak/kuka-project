% 1. URDF dosyasını MATLAB ortamına aktar. 
% 'DataFormat', 'column' parametresi ilerideki tork hesaplamaları (inverseDynamics) için zorunludur!
kuka_robot = importrobot('robot.urdf', 'DataFormat', 'column');

% 2. Dinamik hesaplamalar için yerçekimi ivmesini tanımla (Z ekseninde aşağı doğru)
kuka_robot.Gravity = [0 0 -9.80665];

% 3. Robotun detaylı ağaç yapısını ekrana yazdır (kütleleri okuduğunu doğrulamak için)
showdetails(kuka_robot)

% 4. Robotun 3 Boyutlu görselini çizdir
figure;
show(kuka_robot, 'Visuals', 'on', 'Collision', 'off');
title('KUKA KR210 R2700-2 Dijital İkiz Modeli');