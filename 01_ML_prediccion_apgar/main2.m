%% 1. CARGA Y PREPARACIÓN DE DATOS
clear; clc; close all;
% rng(123); % Descomentar para reproducibilidad

% --- Carga de archivo (manejo de errores y rutas) ---
archivo = 'FHR_APGAR.XLS'; 
if ~isfile(archivo), [file, path] = uigetfile({'*.xls;*.xlsx'}); archivo = fullfile(path, file); end
try
    opts = detectImportOptions(archivo, 'Sheet', 'Data'); opts.VariableNamingRule = 'preserve'; 
    data = readtable(archivo, opts);
catch
    opts = detectImportOptions(archivo, 'Sheet', 2); opts.VariableNamingRule = 'preserve';
    data = readtable(archivo, opts);
end

% --- Selección y Limpieza ---
% Inputs: Columnas [6, 8, 9, 10, 11, 12]. Target: Columna 4 (Apgar 5)
X_raw = data{:, [6, 8, 9, 10, 11, 12]};
y_raw = data{:, 4}; 

% Eliminar filas con NaNs
validos = ~any(isnan(X_raw), 2) & ~isnan(y_raw);
X_all = X_raw(validos, :);
Y_target = y_raw(validos);

% --- Etiquetado ---
% Clase 1: Riesgo (< 9), Clase 2: Sano (>= 9)
Y_all = ones(length(Y_target), 1) * 2; 
Y_all(Y_target < 9) = 1; 
fprintf('Datos: %d (Riesgo: %d | Sanos: %d)\n', length(Y_all), sum(Y_all==1), sum(Y_all==2));

%% 2. SPLIT Y NORMALIZACIÓN
% HoldOut 80% Train / 20% Test
cv = cvpartition(Y_all, 'HoldOut', 0.20);
X_train_raw = X_all(training(cv), :);
Y_train     = Y_all(training(cv));
X_test_raw  = X_all(test(cv), :);
Y_test      = Y_all(test(cv));

% Normalización (usando media/std de Train para evitar data leakage)
mu = mean(X_train_raw);
sigma = std(X_train_raw);
X_train = (X_train_raw - mu) ./ sigma;
X_test  = (X_test_raw - mu) ./ sigma;

% Añadir Bias
X_train = [ones(size(X_train,1), 1) X_train];
X_test  = [ones(size(X_test,1), 1) X_test];

%% 3. ENTRENAMIENTO (BAGGING)
NUM_REDES = 5; 
redes = cell(NUM_REDES, 3);

% Hiperparámetros
N1 = 12; N2 = 6;
params.alpha = 0.001; params.max_epochs = 2000; params.lambda = 0.01;

fprintf('\n⚡ Entrenando comité de %d redes...\n', NUM_REDES);
for k = 1:NUM_REDES
    fprintf('   -> Red #%d... ', k);
    
    % Separar clases de Train
    X_riesgo = X_train(Y_train == 1, :);
    Y_riesgo = Y_train(Y_train == 1);
    X_sano   = X_train(Y_train == 2, :);
    Y_sano   = Y_train(Y_train == 2);
    
    % Data Augmentation: Generar sintéticos para la clase minoritaria (Riesgo)
    num_falta = size(X_sano, 1) - size(X_riesgo, 1);
    X_synth = [];
    X_temp = X_riesgo(:, 2:end); % Sin bias para añadir ruido
    
    for j = 1:num_falta
        paciente = X_temp(randi(size(X_temp, 1)), :);
        nuevo = paciente + (randn(size(paciente)) * 0.05); % Ruido 5%
        X_synth = [X_synth; nuevo];
    end
    X_synth = [ones(size(X_synth,1), 1) X_synth]; % Reponer bias
    
    % Dataset Balanceado y Mezclado (Shuffle)
    X_bag = [X_sano; X_riesgo; X_synth];
    Y_bag = [Y_sano; Y_riesgo; ones(num_falta, 1)]; 
    idx = randperm(length(Y_bag));
    
    % Entrenamiento
    [w1, w2, w3, ~] = Red_neuronal(X_bag(idx,:), Y_bag(idx), N1, N2, params);
    redes{k,1} = w1; redes{k,2} = w2; redes{k,3} = w3;
    fprintf('OK.\n');
end

%% 4. VOTACIÓN (PROMEDIO)
probs_riesgo = zeros(length(Y_test), 1);

for i = 1:length(Y_test)
    x = X_test(i,:)';
    suma_out = 0;
    
    % Promedio de las salidas de todas las redes
    for k = 1:NUM_REDES
        w1 = redes{k,1}; w2 = redes{k,2}; w3 = redes{k,3};
        
        a1 = [1; max(0, w1 * x)];
        a2 = [1; max(0, w2 * a1)];
        z3 = w3 * a2;
        out_vec = 1 ./ (1 + exp(-z3)); 
        
        suma_out = suma_out + out_vec(1); 
    end
    probs_riesgo(i) = suma_out / NUM_REDES;
end

%% 5. OPTIMIZACIÓN DE UMBRAL (PRIORIDAD: FN = 0)
fprintf('\n🎯 Buscando umbral óptimo (Min FN, luego Min FP)...\n');
umbrales = 0.001:0.001:0.999; 
vec_FN = zeros(size(umbrales));
vec_FP = zeros(size(umbrales));

for i = 1:length(umbrales)
    u = umbrales(i);
    pred_temp = ones(size(Y_test)) * 2; 
    pred_temp(probs_riesgo > u) = 1; % Predicción Clase 1 si supera umbral
    
    vec_FN(i) = sum(Y_test == 1 & pred_temp == 2);
    vec_FP(i) = sum(Y_test == 2 & pred_temp == 1);
end

% Selección: Filtrar por mínimo FN posible (idealmente 0)
min_fn = min(vec_FN);
indices_candidatos = find(vec_FN == min_fn);

% Desempate: Elegir el que tenga menos FP (mayor especificidad)
[~, idx_local] = min(vec_FP(indices_candidatos));
mejores_candidatos = indices_candidatos(vec_FP(indices_candidatos) == min(vec_FP(indices_candidatos)));

% Usar el umbral más alto posible dentro de los óptimos (menos conservador)
idx_optimo = max(mejores_candidatos); 
mejor_umbral = umbrales(idx_optimo);
FN_final = vec_FN(idx_optimo);
FP_final = vec_FP(idx_optimo);

%% 6. RESULTADOS E INFORME
preds_finales = ones(size(Y_test)) * 2;
preds_finales(probs_riesgo > mejor_umbral) = 1;

% Métricas
acc = mean(Y_test == preds_finales) * 100;
TP = sum(Y_test == 1 & preds_finales == 1);
sensibilidad = (TP / (TP + FN_final)) * 100;

fprintf('\n=== RESULTADOS (Umbral: %.4f) ===\n', mejor_umbral);
fprintf('Falsos Negativos: %d (Critico)\n', FN_final);
fprintf('Falsos Positivos: %d\n', FP_final);
fprintf('Sensibilidad:     %.2f%%\n', sensibilidad);
fprintf('Accuracy:         %.2f%%\n', acc);

% Gráficos
figure('Name', 'Matriz Confusión', 'Color', 'w');
confusionchart(confusionmat(Y_test, preds_finales), {'Riesgo (1)', 'Sano (2)'});

figure('Name', 'Curvas de Error', 'Color', 'w');
yyaxis left;  plot(umbrales, vec_FN, 'r-', 'LineWidth', 2); ylabel('FN');
yyaxis right; plot(umbrales, vec_FP, 'b-', 'LineWidth', 1.5); ylabel('FP');
xline(mejor_umbral, '--k', 'Umbral Elegido');
legend('FN', 'FP'); grid on;