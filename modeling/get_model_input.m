function x = get_model_input(dec, flag_normalize, x_pt)
% 将决策变量转变为模型的输入
% 根据实际情况，构建模型输入变量（这里x就是模型输入）
    %   假设x是成分，计算成分余量，且余量是第一个输入：x = [100 - sum(x, 2), x];
    %   假设第二个输入是一个定值0.5：x = [x(:, 1), repmat(0.5, size(dec, 1), 1), x(:, end)];

    if flag_normalize == 1
        % x = [100 - sum(x, 2), dec];
        x = mapminmax('apply', dec', x_pt)';
    else
        x = dec;
        % x = [100 - sum(dec, 2), x];
    end
    x = dlarray(x', 'CB');
end