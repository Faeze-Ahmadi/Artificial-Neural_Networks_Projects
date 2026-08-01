clc;
clear;
close all;

% load dataset
data = readtable('C:\Users\faeze\Desktop\Project_1_Faeze_Ahmadi_14044141\iris dataset\iris.data', ...
    'FileType', 'text', 'Delimiter', ',');

% separate features and numeric labels
X = data{:,1:4};
y = grp2idx(data{:,5});   % convert class names to numeric values

% train-test split (70/30)
rng(1);
cv = cvpartition(y,'HoldOut',0.3);
X_train = X(training(cv),:);
y_train = y(training(cv));
X_test  = X(test(cv),:);
y_test  = y(test(cv),:);

% range of number of centers (k)
k_values = 2:15;
accuracies = zeros(length(k_values),1);

% best model placeholders
best_accuracy = 0;
best_centers = [];
best_sigma = 0;
best_W = [];
best_k = 0;

% loop over different k values
for idx = 1:length(k_values)
    k = k_values(idx);

    % K-means clustering
    [~, centers] = kmeans(X_train, k);

    % Sigma computation
    distances = pdist(centers);
    sigma = max(distances) / sqrt(2*k);

    % build phi (train)
    n_train = size(X_train,1);
    Phi = zeros(n_train, k);
    for i = 1:n_train
        for j = 1:k
            diff = X_train(i,:) - centers(j,:);
            Phi(i,j) = exp(-(diff*diff')/(2*sigma^2));
        end
    end

    % train output weights
    W = pinv(Phi) * y_train;

    % build phi (test)
    n_test = size(X_test,1);
    Phi_test = zeros(n_test, k);
    for i = 1:n_test
        for j = 1:k
            diff = X_test(i,:) - centers(j,:);
            Phi_test(i,j) = exp(-(diff*diff')/(2*sigma^2));
        end
    end

    % predictions
    y_pred = Phi_test * W;
    y_pred_class = round(y_pred);
    y_pred_class = max(min(y_pred_class,3),1);

    % accuracy
    accuracies(idx) = sum(y_pred_class == y_test) / length(y_test) * 100;

    % save best model
    if accuracies(idx) > best_accuracy
        best_accuracy = accuracies(idx);
        best_centers = centers;
        best_sigma = sigma;
        best_W = W;
        best_k = k;
    end
end

% display best results
fprintf('\nBest k: %d\n', best_k);
fprintf('Best Accuracy: %.2f%%\n', best_accuracy);

% use best model
centers = best_centers;
sigma = best_sigma;
W = best_W;
k = best_k;

% final evaluation with best model
n_test = size(X_test,1);
Phi_test = zeros(n_test, k);
for i = 1:n_test
    for j = 1:k
        diff = X_test(i,:) - centers(j,:);
        Phi_test(i,j) = exp(-(diff*diff')/(2*sigma^2));
    end
end
y_pred = Phi_test * W;
y_pred_class = round(y_pred);
y_pred_class = max(min(y_pred_class,3),1);
final_accuracy = sum(y_pred_class == y_test) / length(y_test) * 100;

fprintf('Final Model Accuracy (using best k): %.2f%%\n', final_accuracy);

% confusion matrix
C = confusionmat(y_test, y_pred_class);
disp('Confusion Matrix:');
disp(C);

% plot of matrix
figure;
confusionchart(y_test, y_pred_class);
title('Confusion Matrix for RBF Network');

% plot accuracy vs number of centers
figure;
plot(k_values, accuracies,'-o','LineWidth',2)
xlabel('Number of RBF Centers (k)')
ylabel('Accuracy (%)')
title('Effect of k on RBF Network Accuracy')
grid on
