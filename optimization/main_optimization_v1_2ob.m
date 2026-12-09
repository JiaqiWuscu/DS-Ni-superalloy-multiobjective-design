%% version of optimization_v1
% 2024-12-30
% 优化的基础框架
clear;clc;dbstop if error
cd(fileparts(mfilename('fullpath')));addpath(genpath(cd));
% 同时需要将platemo添加到路径

% 加载代理模型jingdu 
load('./result/result6464.mat');

%% 参数
% 决策变量参数
lower_bound = [4,1,0,0,1,0,4,0,0,2,0,0.005,0.02,300,400]; % 决策变量下界
upper_bound = [7,7,2,1,9,5,15,6,0,6,2,0.025,0.1,300,400]; % 决策变量上界
precision.value = [0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.001,0.01,10,10]; % 决策变量精度
precision.idx = [1,2,3,4,5,6,7,8,9,10,11,12,13,14,15]; % 指定是哪个决策变量

% 寻优参数
N = 100; % 种群大小
M = 2; % 目标数量
maxFE = 1000*N; % 最大迭代次数
epsilon = [5,5]; % epsilon占优的参数
D = numel(lower_bound); % 决策变量维度

% 绘图参数
epsilon_fig = [5, 5];

% 优化
inpar = {result};
evalFcn = @(x, inpar) caly(x, inpar);

[Dec, Obj, Con] = platemo('evalFcn', evalFcn, 'data', inpar,...
    'lower', lower_bound, 'upper', upper_bound, 'algorithm', {@NSGAII_v3, precision, epsilon},...
    'D', D, 'M', M, 'N', N, 'maxFE', maxFE);
cd(fileparts(mfilename('fullpath')))

%% 数据处理
% 获取最终dec对应的真实目标值和约束值
[dec, y, FrontNo] = get_optimization_results(Dec, result, epsilon_fig);
optimization_results.x = dec;
optimization_results.y = y;
optimization_results.FrontNo = FrontNo;

% 获取进化过程中所有dec对应的真实目标值和约束值
load('./result/all_alloys.mat');
[dec_all, y_all, FrontNo_all] = get_optimization_results(dec_all, result, epsilon_fig);
optimization_results.x_all = dec_all;
optimization_results.y_all = y_all;
optimization_results.FrontNo_all = FrontNo_all;

% 数据存储
if ~exist('./result', 'dir')   mkdir('./result');   end
save('./result/optimization_results.mat', 'optimization_results');
datetime('now');

%% 对obj, con进行操作和计算
function [x, f, g] = caly(x, para)
    result = para{1};
    model = result.model;
    flag_norm = result.flag_norm;
    x_pt = result.x_pt;
    y_pt = result.y_pt;
    model_output_D = y_pt.xrows;

    % 调用模型计算各个性能
    x_true = get_model_input(x, flag_norm, x_pt);
    y_pre = model_predict(model, x_true, model_output_D);
    if flag_norm == 1
        y = mapminmax('reverse', y_pre', y_pt)';
    else
        y = y_pre;
    end
    
    %% 目标: 假设有两个目标，模型有两个输出
    f(:, 1) = -y(:, 7); % 越大越好
    f(:, 2) = -y(:, 8); % 越大越好

    % f(:, 1) = y(:, 1);           % 越小越好
    % f(:, 1) = abs(y(:, 1) - 10); % 逼近10

    %% 约束
    % g(:, 1) = x(:, 1) + x(:, 2) - 10; % x1+x2小于10
    g(:, 1) = 0 - y(:, 1);
    g(:, 2) = 58 - y(:, 2);
    % g(:, 2) = 30 - y(:, 3);
    % g(:, 3) = y(:, 4) - 1;
    % g(:, 4) =  - y(:, 5) -0.5;
    % g(:, 5) =  y(:, 5) - 0;
    % g(:, 6) =  40 - y(:, 6);
    % g(:, 7) =  y(:, 6) - 70;
    % g(:, 8) =  800 - y(:, 9);
    % g(:, 1) = repmat(-1, size(x(:, 1), 1), 1); % 无约束
end

%% get_FrontNo
function [dec, y, FrontNo] = get_optimization_results(dec, result, epsilon)
    x_true = get_model_input(dec, result.flag_norm, result.x_pt);   % 获取模型输入
    y_pre = model_predict(result.model, x_true, result.y_pt.xrows); % 获取模型输出
    if result.flag_norm == 1
        y = mapminmax('reverse', y_pre', result.y_pt)';
    else
        y = y_pre;
    end

    % 计算目标值并进行Pareto排序
    [~, obj, ~] = caly(dec, {result});
    GridObj = floor(obj./epsilon);
    [~, idx] = unique(GridObj, 'rows');
    dec = dec(idx, :);
    obj = obj(idx, :);
    y = y(idx, :);
    FrontNo = NDSort(obj, inf)';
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