%% version of model_generation_v1
% 2024-12-30
% 训练模型的基本框架
clear;clc;dbstop if error
cd(fileparts(mfilename('fullpath')));addpath(genpath(cd));

% 数据相关参数
file_path = './data/DATA';
x_column = 1:15; % 第2-4列为模型输入
y_column = 16:24; % 第5-6列为模型输出
flag_norm = 1; % flag_norm为1执行归一化，为0不执行归一化

%% 模型超参（很重要）
num_base_models = 1; % 使用集成模型，指定集成模型的基模型数量
hidden_layers = [32,32]; % 隐含层节点数量: [5,2]的意思是两个隐含层，每个隐含层节点分别为5，2
% hidden_layers = [8]; % 隐含层节点数量: [5,2]的意思是两个隐含层，每个隐含层节点分别为5，2

% 模型超参
[rate_train, rate_val, rate_test] = deal(0.8, 0.2, 0); % 训练，验证，测试比例
MaxEpochs = 32; % 训练的最大epoch
InitialLearnRate = 0.001; % 初始学习率
Verbose = true; % 是否显示学习进度 (不显示：Verbose = false)
Plots = 'none'; % 是否显示训练进度图（显示：Plots = 'training-progress'）

% 是否有测试集（根据设定的训练集和验证集的比例确认）
if rate_test == 0,    flag_test = 0;    else,    flag_test = 1;    end

%% 数据加载
data = readmatrix(file_path);
data(any(isnan(data(:, [x_column, y_column])), 2), :) = [];

num_data = size(data, 1);
num_train = round(rate_train*num_data);
num_val = round(rate_val*num_data);
num_test = num_data - num_train - num_val;

% 指定模型的输入输出数据
x = data(:, x_column);
y = data(:, y_column);

% 数据归一化
[x_norm, x_pt] = mapminmax(x', 0, 1);
[y_norm, y_pt] = mapminmax(y', 0, 1);
if flag_norm == 1
    x_norm = dlarray(x_norm, 'CB');
    y_norm = dlarray(y_norm, 'CB');
else
    x_norm = dlarray(x', 'CB');
    y_norm = dlarray(y', 'CB');
end

% 训练集、验证集和测试集
idx1 = randperm(size(data, 1));

% 测试集获取
idx_test = idx1(1: num_test);
x_test = x_norm(:, idx_test);
y_test = y_norm(:, idx_test);

% 训练集和验证集获取
idx_train_val = idx1(num_test + 1: end);
x_train_val = x_norm(:, idx_train_val);
y_train_val = y_norm(:, idx_train_val);

%% 模型训练
for num_base_model = 1: num_base_models
    % 训练集、验证集
    idx2 = randperm(num_train + num_val);

    idx_train = idx2(1: num_train);
    x_train = x_train_val(:, idx_train);
    y_train = y_train_val(:, idx_train);

    idx_val = idx2(num_train + 1: end);
    x_val = x_train_val(:, idx_val);
    y_val = y_train_val(:, idx_val);

    % 模型训练
    layers = [];
    layers = [layers
        featureInputLayer(size(x, 2))];          % 输入特征维度
    for i = 1: numel(hidden_layers)
        hiddern_layer = hidden_layers(i);
        layers = [layers
            fullyConnectedLayer(hiddern_layer)   % 隐藏层
            reluLayer];                          % ReLU激活函数  
    end
    layers = [layers
        fullyConnectedLayer(size(y, 2))];        % 输出层，回归任务

    options = trainingOptions('adam', ...
        'MaxEpochs', MaxEpochs, ...        % 训练次数
        'InitialLearnRate', InitialLearnRate, ...% 学习率
        'ValidationData', {x_val, y_val},...
        'ValidationFrequency', 1, ...
        'Verbose', Verbose, ...        % 不显示训练进度
        'Plots', Plots);% 显示训练进度图

    % 创建dlnetwork对象
    net = dlnetwork(layers);

    % 模型训练
    net = trainnet(x_train, y_train, layers, 'mse', options);

    % 模型存储
    nett{num_base_model} = net;
end

%% 模型性能验证
if flag_test == 1
    x_true = x_test;
    y_true = y_test;
else
    x_true = x_train_val;
    y_true = y_train_val;
end

y_pre = model_predict(nett, x_true, size(y_true, 1));

if flag_norm == 1
    y_pre_norm = y_pre;
    y_true_norm = extractdata(y_true)';
else
    y_pre_norm = mapminmax('apply', y_pre', y_pt)';
    y_true_norm = mapminmax('apply', extractdata(y_true), y_pt)';
end
mse = get_mse(y_pre_norm, y_true_norm);
r2 = get_r2(y_pre_norm, y_true_norm);
mae = get_mae(y_pre_norm, y_true_norm);
rmse = get_rmse(y_pre_norm, y_true_norm);

%% 数据存储
result.x_pt = x_pt;
result.y_pt = y_pt;
result.flag_norm = flag_norm;
result.net_structure = layers;

result.model = nett;
result.mse = mse;
result.r2 = r2;
result.mae = mae;
result.rmse = rmse;

if ~exist('./result', 'dir')   mkdir('./result');   end
save('./result/result.mat', 'result');

%% get_mse
function mse = get_mse(y_pred, y)
    mse = mean((y_pred - y).^2, 1);
end

%% get_r2
function r2 = get_r2(y_pred, y)
    % 计算输出变量的残差平方和
    SS_res_total = sum((y_pred - y).^2);
    
    % 计算输出变量的总体平方和
    y_mean_total = mean(y, 1);  % 对每个输出变量计算平均值（按行平均）
    SS_tot_total = sum((y - y_mean_total).^2);
    
    % 计算总体的R²值
    r2 = 1 - (SS_res_total ./ SS_tot_total);
end

%% get_mae
function mae = get_mae(y_pred, y)
    mae = mean(abs(y_pred - y), 1);
end

%% get_rmse
function rmse = get_rmse(y_pred, y)
    rmse = sqrt(mean((y_pred - y).^2, 1));
end

%% model_predict
function y_pre = model_predict(nett, x, D)

n = size(x, 2);
nett = nett';

output = cellfun(@calNet, nett, repmat({x}, size(nett)), 'UniformOutput', 0);
output = mat2cell(cell2mat(output'), ones(1, n), size(nett, 1)*D); % 一个cell中存储的是同一个输入的所有输出
outputs1 = cellfun(@transpose, output, 'UniformOutput', 0);
outputs2 = cellfun(@reshape, outputs1, repmat({D}, size(outputs1)), repmat({[]}, size(outputs1)), 'UniformOutput', 0);
outputs3 = cellfun(@transpose, outputs2, 'UniformOutput', 0); % data.n个cell， 每个cell中有size(nett, 1)个解……对应每个输入在所有net上的输出 [], data.y_D
y_pre = cell2mat(cellfun(@mean, outputs3, repmat({1}, size(outputs3)), 'UniformOutput', 0)); % data.test..n个输入 -> data.test.n个输出
end

% of calNet
function output = calNet(net, x)
% 计算每个网络的输出
    output = extractdata(predict(net, x))'; % data.n, data.D
end