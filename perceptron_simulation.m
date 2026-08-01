clc;
clear;
close all;

% PARAMETERS
eta = 0.1;          % Learning rate
maxEpoch = 50;      % Maximum epochs

% PART (A)
disp('PART (A), NOR GATE');

X = [0 0 1 1;
     0 1 0 1];
T = [1 0 0 0];

w = randn(2,1);
b = randn;

figure('Name','NOR Gate Training');

for epoch = 1:maxEpoch
    disp(['Epoch ', num2str(epoch)]);
    errorCount = 0;

    % Shuffle data
    idx = randperm(size(X,2));
    Xs = X(:,idx);
    Ts = T(idx);

    for i = 1:size(X,2)
        x = Xs(:,i);
        y = (w' * x + b) >= 0;
        e = Ts(i) - y;

        if e ~= 0
            w = w + eta * e * x;
            b = b + eta * e;
            errorCount = errorCount + 1;
        end
    end

    % Plot
    clf; hold on; grid on;
    h1 = []; h0 = [];

    for i = 1:size(X,2)
        if T(i) == 1
            h1 = plot(X(1,i), X(2,i), 'ro', ...
                'MarkerSize',10,'LineWidth',2);
        else
            h0 = plot(X(1,i), X(2,i), 'bx', ...
                'MarkerSize',10,'LineWidth',2);
        end
    end

    x1 = linspace(-0.5,1.5,100);
    x2 = -(w(1)*x1 + b)/w(2);
    hdb = plot(x1,x2,'k-','LineWidth',2);

    title(['NOR Gate - Epoch ',num2str(epoch)]);
    xlabel('x1'); ylabel('x2');
    axis([-0.5 1.5 -0.5 1.5]);
    legend([h1 h0 hdb],{'Class 1','Class 0','Decision Boundary'}, ...
           'Location','best');

    drawnow;

    if errorCount == 0
        disp('Training converged!');
        break;
    end
end


% PART (B)
disp('PART (B), 2x10 DATASET');

X = [0.1 0.3 0.2 0.4 0.35  0.7 0.8 0.9 0.85 0.75;
     0.2 0.1 0.4 0.3 0.25  0.6 0.7 0.8 0.65 0.9];
T = [1 1 1 1 1  0 0 0 0 0];

w = randn(2,1);
b = randn;

figure('Name','2x10 Dataset Training');

for epoch = 1:maxEpoch
    disp(['Epoch ', num2str(epoch)]);
    errorCount = 0;

    % Shuffle data
    idx = randperm(size(X,2));
    Xs = X(:,idx);
    Ts = T(idx);

    for i = 1:size(X,2)
        x = Xs(:,i);
        y = (w' * x + b) >= 0;
        e = Ts(i) - y;

        if e ~= 0
            w = w + eta * e * x;
            b = b + eta * e;
            errorCount = errorCount + 1;
        end
    end

    % Plot
    clf; hold on; grid on;
    h1 = []; h0 = [];

    for i = 1:size(X,2)
        if T(i) == 1
            h1 = plot(X(1,i), X(2,i), 'ro', ...
                'MarkerSize',10,'LineWidth',2);
        else
            h0 = plot(X(1,i), X(2,i), 'bx', ...
                'MarkerSize',10,'LineWidth',2);
        end
    end

    x1 = linspace(0,1,100);
    x2 = -(w(1)*x1 + b)/w(2);
    hdb = plot(x1,x2,'k-','LineWidth',2);

    title(['2x10 Dataset - Epoch ',num2str(epoch)]);
    xlabel('x1'); ylabel('x2');
    axis([0 1 0 1]);
    legend([h1 h0 hdb],{'Class 1','Class 0','Decision Boundary'}, ...
           'Location','best');

    drawnow;

    if errorCount == 0
        disp('Training converged!');
        break;
    end
end
