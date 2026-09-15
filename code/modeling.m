%% modeling.m
% Framework for surrogate-model construction in the manuscript:
% "Knowledge-Constrained Multi-Objective Design of Directionally Solidified Ni-Based Superalloys"
%
% NOTE:
% This script is provided as an illustrative framework for the modeling workflow.
% It is not intended to reproduce every numerical result reported in the manuscript.

clear; clc;
rng(1);  % fixed seed for a stable example workflow

%% 1. User settings
% Update the file name and column indices to match the released dataset.
data_file = '../data/JMatPro calculation data.xlsx';

% Example structure:
% X = composition + optional microstructural descriptors
% Y = constraint parameters + target properties
input_columns  = 1:15;
output_columns = 16:24;

% BPNN settings used to illustrate the manuscript workflow
hidden_layers     = [64, 64];
initial_learn_rate = 1e-3;
max_epochs         = 500;
train_fraction     = 0.80;
test_fraction      = 0.20;

%% 2. Load and clean data
data = readmatrix(data_file);
valid_rows = ~any(isnan(data(:, [input_columns, output_columns])), 2);
data = data(valid_rows, :);

X = data(:, input_columns);
Y = data(:, output_columns);

%% 3. Split dataset
n = size(X, 1);
idx = randperm(n);
n_train = round(train_fraction * n);

idx_train = idx(1:n_train);
idx_test  = idx(n_train+1:end);

X_train = X(idx_train, :);
Y_train = Y(idx_train, :);
X_test  = X(idx_test, :);
Y_test  = Y(idx_test, :);

%% 4. Normalize using training data only
[X_train_n, x_ps] = mapminmax(X_train', 0, 1);
[Y_train_n, y_ps] = mapminmax(Y_train', 0, 1);
X_test_n = mapminmax('apply', X_test', x_ps);

X_train_n = X_train_n';
Y_train_n = Y_train_n';
X_test_n  = X_test_n';

%% 5. Define BPNN surrogate model
layers = [
    featureInputLayer(size(X_train_n, 2), 'Name', 'input')
    fullyConnectedLayer(hidden_layers(1), 'Name', 'fc1')
    reluLayer('Name', 'relu1')
    fullyConnectedLayer(hidden_layers(2), 'Name', 'fc2')
    reluLayer('Name', 'relu2')
    fullyConnectedLayer(size(Y_train_n, 2), 'Name', 'output')
];

options = trainingOptions('adam', ...
    'MaxEpochs', max_epochs, ...
    'InitialLearnRate', initial_learn_rate, ...
    'Shuffle', 'every-epoch', ...
    'Verbose', false, ...
    'Plots', 'none');

%% 6. Train model
% Depending on MATLAB version, trainnet or trainNetwork may be used.
net = trainnet(X_train_n, Y_train_n, layers, 'mse', options);

%% 7. Predict and reverse normalization
Y_pred_n = predict(net, X_test_n);
Y_pred = mapminmax('reverse', Y_pred_n', y_ps)';

%% 8. Evaluate surrogate-model performance
R2   = calculate_r2(Y_test, Y_pred);
MAE  = mean(abs(Y_pred - Y_test), 1);
RMSE = sqrt(mean((Y_pred - Y_test).^2, 1));

fprintf('Framework model evaluation completed.\n');
disp(table((1:size(Y,2))', R2', MAE', RMSE', ...
    'VariableNames', {'Output','R2','MAE','RMSE'}));

%% 9. Save model and preprocessing information
if ~exist('../result', 'dir')
    mkdir('../result');
end

model_package.net = net;
model_package.x_ps = x_ps;
model_package.y_ps = y_ps;
model_package.input_columns = input_columns;
model_package.output_columns = output_columns;
model_package.hidden_layers = hidden_layers;
model_package.max_epochs = max_epochs;
model_package.initial_learn_rate = initial_learn_rate;

save('../result/surrogate_model_framework.mat', 'model_package');

%% Local function
function r2 = calculate_r2(y_true, y_pred)
    ss_res = sum((y_true - y_pred).^2, 1);
    ss_tot = sum((y_true - mean(y_true,1)).^2, 1);
    r2 = 1 - ss_res ./ ss_tot;
end
