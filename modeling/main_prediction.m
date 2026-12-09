%% version of main_prediction
% 2025-01-06
% 模型预测
% 可以控制变量是否变化
clear;clc;dbstop if error
cd(fileparts(mfilename('fullpath')));addpath(genpath(cd));

% 输入数据参数
% 示例：x1 x3具有上下界，x2固定不变
x{1} = 6.8;
x{2} = 3;
x{3} = 2;
x{4} = 0.8;
x{5} = 5.3;
x{6} = 3.5;
x{7} = 4.2;
x{8} = 0;
x{9} = 0.6;
x{10} = 4.6;
x{11} = 0.3;
x{12} = 0.01;
x{13} = 0.3;
x{14} = 300;
x{15} = 400;
% 模型及相关参数加载
load('./result/result_64_64.mat');
model = result.model;
x_pt = result.x_pt;
y_pt = result.y_pt;
flag_norm = result.flag_norm;

%% 数据处理
% 获取观测变量数据点
x_observe_grid = cell(1, numel(x));
[x_observe_grid{:}] = ndgrid(x{:});

% 构建完整输入
x_observe_grid = cellfun(@reshape, x_observe_grid, repmat({[]}, size(x_observe_grid)), repmat({1}, size(x_observe_grid)), 'UniformOutput', false);
x_true = cell2mat(x_observe_grid);

% 归一化处理
if flag_norm
    x_input = mapminmax('apply', x_true', x_pt)';
end
x_input = dlarray(x_input', 'CB');

% 模型预测
y_pre = model_predict(model, x_input, y_pt.xrows);
if flag_norm
    y_pre = mapminmax('reverse', y_pre', y_pt)';
end

% 数据存储
prediction_result.x = x_true;
prediction_result.y_pre = y_pre;

if ~exist('./result', 'dir')   mkdir('./result');   end
save('./result/prediction_result.mat', 'prediction_result');


%% model_predict
function y_pre = model_predict(nett, x, D)
% D: 模型输出维度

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