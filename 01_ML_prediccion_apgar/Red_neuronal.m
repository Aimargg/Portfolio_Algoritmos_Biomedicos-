function [W1, W2, W3, historia] = Red_neuronal(X, Y, N1, N2, params)
    % 1. CONFIGURACIÓN E INICIALIZACIÓN
    [L, input_size] = size(X);
    
    % Ajuste de etiquetas (0,1 -> 1,2) si es necesario
    if min(Y) == 0, Y = Y + 1; end
    N_out = length(unique(Y)); 
    
    % One-hot encoding
    Y_target = zeros(L, N_out);
    for i = 1:L, Y_target(i, Y(i)) = 1; end

    % Inicialización de Pesos (He Initialization)
    W1 = randn(N1, input_size) * sqrt(2/input_size);
    W2 = randn(N2, N1+1) * sqrt(2/N1);
    W3 = randn(N_out, N2+1) * sqrt(2/N2);
    
    % Variables para Adam
    m1 = 0; v1 = 0; m2 = 0; v2 = 0; m3 = 0; v3 = 0;
    
    historia.loss = zeros(params.max_epochs, 1);
    historia.acc  = zeros(params.max_epochs, 1);

    % --- FACTOR DE PONDERACIÓN (Cost Sensitive Learning) ---
    % Se penaliza más el error en clase RIESGO (1) para evitar Falsos Negativos
    PESO_RIESGO = 3.5; 

    % 2. BUCLE DE ENTRENAMIENTO
    for epoch = 1:params.max_epochs
        idx = randperm(L);
        X_sh = X(idx, :); Y_tgt_sh = Y_target(idx, :); Y_ep = Y(idx);
        
        total_error = 0; correctos = 0;
        
        for i = 1:L
            % --- A. FORWARD PASS ---
            x_in = X_sh(i, :)';
            a1 = [1; max(0, W1 * x_in)]; % ReLU
            a2 = [1; max(0, W2 * a1)];   % ReLU
            z3 = W3 * a2;
            y_pred = 1 ./ (1 + exp(-z3)); % Sigmoid

            % --- B. BACKPROPAGATION PONDERADO ---
            err_base = Y_tgt_sh(i, :)' - y_pred;
            
            % Aplicar factor de importancia: Si es Riesgo (1), amplificamos error
            factor = 1.0;
            if Y_ep(i) == 1, factor = PESO_RIESGO; end
            err = err_base * factor;
            
            % Derivadas
            delta3 = err .* y_pred .* (1 - y_pred);
            delta2 = (W3(:, 2:end)' * delta3) .* (a2(2:end) > 0);
            delta1 = (W2(:, 2:end)' * delta2) .* (a1(2:end) > 0);
            
            % Gradientes con Regularización L2
            grad_W3 = (delta3 * a2') - (params.lambda * W3);
            grad_W2 = (delta2 * a1') - (params.lambda * W2);
            grad_W1 = (delta1 * x_in') - (params.lambda * W1);

            % --- C. ACTUALIZACIÓN (ADAM) ---
            [W1, m1, v1] = adam_step(W1, grad_W1, m1, v1, params, epoch);
            [W2, m2, v2] = adam_step(W2, grad_W2, m2, v2, params, epoch);
            [W3, m3, v3] = adam_step(W3, grad_W3, m3, v3, params, epoch);
            
            % --- D. MÉTRICAS ---
            [~, pred] = max(y_pred);
            if pred == Y_ep(i), correctos = correctos + 1; end
            total_error = total_error - sum(Y_tgt_sh(i,:)'.*log(y_pred+1e-10)); 
        end
        
        historia.loss(epoch) = total_error / L;
        historia.acc(epoch) = correctos / L;
        
        if mod(epoch, 500) == 0
            fprintf('Epoch %d | Loss: %.4f | Acc: %.2f%%\n', epoch, historia.loss(epoch), historia.acc(epoch)*100);
        end
    end
end 

% Función auxiliar para optimizador Adam
function [W, m, v] = adam_step(W, grad, m, v, p, t)
    beta1 = 0.9; beta2 = 0.999; eps = 1e-8;
    m = beta1 * m + (1 - beta1) * grad;
    v = beta2 * v + (1 - beta2) * (grad.^2);
    m_hat = m / (1 - beta1^t);
    v_hat = v / (1 - beta2^t);
    W = W + p.alpha * m_hat ./ (sqrt(v_hat) + eps);
end