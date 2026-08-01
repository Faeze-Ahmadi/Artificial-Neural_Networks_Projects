clc;
clear;
close all;

% Parameters
eta = 0.01;
maxEpoch = 100;
threshold = 0.5;

% Dataset (2x10)
X = [0.1 0.3 0.2 0.4 0.35  0.7 0.8 0.9 0.85 0.75;
     0.2 0.1 0.4 0.3 0.25  0.6 0.7 0.8 0.65 0.9];

T = [1 1 1 1 1  0 0 0 0 0];

% Initailize weights
w = randn(2,1);
b = randn;

figure('Name','Delta Learning Rule');

% Training
for epoch = 1:maxEpoch
    idx = randperm(size(X,2));
    Xs = X(:,idx);
    Ts = T(idx);

    mse = 0;

    for i = 1:size(X,2)
        x = Xs(:,i);

        y = w' * x + b;        % linear output
        e = Ts(i) - y;

        w = w + eta * e * x;
        b = b + eta * e;

        mse = mse + e^2;

        fprintf('Epoch %d | Input: [%.2f %.2f]  Target: %.1f  Output: %.3f\n', ...
                epoch, x(1), x(2), Ts(i), y);
    end

    mse = mse / size(X,2);

    % Plot
    clf; hold on; grid on;

    for i = 1:size(X,2)
        if T(i) == 1
            plot(X(1,i), X(2,i), 'ro', 'MarkerSize',10,'LineWidth',2);
        else
            plot(X(1,i), X(2,i), 'bx', 'MarkerSize',10,'LineWidth',2);
        end
    end

    % Correct decision boundary (y = 0.5)
    x1 = linspace(0,1,100);
    x2 = (threshold - w(1)*x1 - b) / w(2);
    plot(x1, x2, 'k-', 'LineWidth',2);

    title(sprintf('Delta Rule - Epoch %d | MSE = %.4f', epoch, mse));
    xlabel('x1'); ylabel('x2');
    axis([0 1 0 1]);

    drawnow;

    if mse < 1e-4
        break;
    end
end

