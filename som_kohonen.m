clc;
clear;
close all;

% iris dataset
load fisheriris
iris_data = meas(:,1:2);

figure;
scatter(iris_data(:,1), iris_data(:,2),30,[1 0.2 0.6],'filled')
title('iris Dataset (first two features)')
xlabel('feature 1')
ylabel('feature 2')

data1 = randn(50,2) + [2 2];
data2 = randn(50,2) + [-2 -2];
data3 = randn(50,2) + [2 -2];

synthetic_data = [data1; data2; data3];

figure;
scatter(synthetic_data(:,1), synthetic_data(:,2),30,[1 0.2 0.6],'filled')
title('synthetic data')
xlabel('X')
ylabel('Y')

% som
while true
    n = input('enter number of rows (n) for SOM grid (2-10): ');
    
    if isnumeric(n) && isscalar(n) && n>=2 && n<=10 && floor(n)==n
        break
    else
        disp('invalid input! n must be an integer between 2 and 10.')
    end
end


while true
    m = input('enter number of columns (m) for SOM grid (2-10): ');
    
    if isnumeric(m) && isscalar(m) && m>=2 && m<=10 && floor(m)==m
        break
    else
        disp('invalid input! m must be an integer between 2 and 10.')
    end
end

num_neurons = n * m;

% choose dataset
dataset_choice = input('1 = iris , 2 = synthetic : ');

if dataset_choice == 1
    data = iris_data;
else
    data = synthetic_data;
end

data_dim = size(data,2);

min_vals = min(data);
max_vals = max(data);

weights = rand(num_neurons, data_dim) .* (max_vals - min_vals) + min_vals;

[row, col] = ind2sub([n m], 1:num_neurons);
neuron_pos = [row' col'];

sample = data(1,:);

bmu = find_bmu(sample, weights);

disp(['BMU index: ', num2str(bmu)]);

%% training parameters
epochs = 500;
alpha0 = input('enter initial learning rate (0-1): ');

%% som training
num_samples = size(data,1);

for epoch = 1:epochs
    data = data(randperm(size(data,1)),:);
    alpha = alpha0 * (1 - epoch/epochs);  % learning rate
    sigma = max((max(n,m)/2) * (1 - epoch/epochs), 0.1);  % neighborhood radius
    
    for s = 1:num_samples
        sample = data(s,:);
        % find bmu
        bmu = find_bmu(sample, weights);
        bmu_pos = neuron_pos(bmu,:);
        
        % update all neurons
        for i = 1:num_neurons
            neuron_distance = norm(neuron_pos(i,:) - bmu_pos);
            % gaussian neighborhood
            h = exp(-(neuron_distance^2)/(2*sigma^2));
            % weight update
            weights(i,:) = weights(i,:) + alpha * h * (sample - weights(i,:));
            
        end
        
    end
    
end

figure
% data (pink)
scatter(data(:,1), data(:,2),30,[1 0.2 0.6],'filled')
hold on

% som neurons (yellow)
scatter(weights(:,1), weights(:,2),300,[1 0.9 0],'filled','MarkerEdgeColor','k')
axis equal
legend('data points','som neurons')
title('self-organizing map (som) result')
xlabel('feature 1')
ylabel('feature 2')
grid on

figure
axis equal
scatter(data(:,1), data(:,2),30,[1 0.2 0.6],'filled')
hold on
scatter(weights(:,1), weights(:,2),150,[1 0.9 0],'filled','MarkerEdgeColor','k')


% draw SOM grid connections
for i = 1:num_neurons
    r = neuron_pos(i,1);
    c = neuron_pos(i,2);
    
    % connect to right neighbor
    if c < m
        neighbor = sub2ind([n m], r, c+1);
        plot([weights(i,1) weights(neighbor,1)], ...
             [weights(i,2) weights(neighbor,2)], 'k-')
    end
    
    % connect to bottom neighbor
    if r < n
        neighbor = sub2ind([n m], r+1, c);
        plot([weights(i,1) weights(neighbor,1)], ...
             [weights(i,2) weights(neighbor,2)], 'k-')
    end
    
end
grid on

%% function
function bmu_index = find_bmu(sample, weights)

num_neurons = size(weights,1);

distances = zeros(num_neurons,1);

for i = 1:num_neurons
    distances(i) = norm(sample - weights(i,:));
end

[~, bmu_index] = min(distances);
end

