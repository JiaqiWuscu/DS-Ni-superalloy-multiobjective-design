%% 10-fold CV for multi-output BPNN: metrics for EVERY output at EVERY epoch
% Based on main_modeling_v1.m. Does not modify the original script.
% Inputs: columns 1:15. Outputs: columns 16:24 (9 properties).
% Training minimizes the overall NORMALIZED MSE averaged over all outputs.
% Monitoring: per-output Training/Validation R2, MSE_norm, MSE_original.
% Predictions and out-of-fold (OOF) metrics are in ORIGINAL units.
% Uses a custom training loop to record each output after every epoch.
% Needs MATLAB Deep Learning Toolbox (dlnetwork, dlfeval, adamupdate).
%
% Output workbook: result/CV10_PerOutput/CV10_PerOutput_Metrics.xlsx
% Each Yxx sheet: per-epoch 10-fold means and SDs, for easy plotting in Origin.
% Each Yxx_Folds sheet: raw curves for 10 folds.
% OOF_Summary: true OOF R2 and MSE for each output.
% OOF_Predictions.csv: raw target and OOF predictions for reproducibility.

clear; clc;
cd(fileparts(mfilename('fullpath')));
rng(2026,'twister');

%% 1. SETTINGS -- keep consistent with your manuscript
file_path = './data/DATA';
x_column = 1:15;
y_column = 16:24;
K = 10;
hidden_layers = [64,64];
MaxEpochs = 200;            % Use 32 for comparison with the ORIGINAL script.
MiniBatchSize = 256;
EvaluationBatchSize = 4096; % Prevent large prediction arrays / memory overload.
InitialLearnRate = 0.001;
resultDir = './result/CV10_PerOutput';
if ~exist(resultDir,'dir'), mkdir(resultDir); end

%% 2. LOAD DATA AND ASSIGN FOLDS (BEFORE normalization)
D = readmatrix(file_path);
used = [x_column, y_column];
D = D(all(isfinite(D(:,used)),2),:);
X = double(D(:,x_column));
Y = double(D(:,y_column));
N = size(X,1);
Q = size(Y,2);
if N < K, error('Number of samples must be >= K.'); end

perm = randperm(N);
foldID = zeros(N,1);
foldID(perm) = mod(0:N-1,K) + 1;

% Shape: epoch x fold x output
TrainR2 = nan(MaxEpochs,K,Q);
ValR2   = nan(MaxEpochs,K,Q);
TrainMSE_Norm = nan(MaxEpochs,K,Q);
ValMSE_Norm   = nan(MaxEpochs,K,Q);
TrainMSE_Original = nan(MaxEpochs,K,Q);
ValMSE_Original   = nan(MaxEpochs,K,Q);

% Every row is evaluated exactly once as a validation sample (OOF).
OOF_Pred = nan(N,Q);
OOF_SquaredError_Norm = nan(N,Q);

%% 3. TEN FOLDS
for k = 1:K
    fprintf('\nFold %d/%d, %s\n',k,K,datestr(now,'HH:MM:SS'));
    isVal = foldID == k;
    isTrain = ~isVal;
    Xtr = X(isTrain,:); Xva = X(isVal,:);
    Ytr = Y(isTrain,:); Yva = Y(isVal,:);

    % Fit normalization parameters on THIS TRAINING FOLD ONLY.
    xmin = min(Xtr,[],1);
    xmax = max(Xtr,[],1);
    ymin = min(Ytr,[],1);
    ymax = max(Ytr,[],1);
    dx = xmax - xmin;
    dy = ymax - ymin;
    dx(dx==0) = 1;
    dy(dy==0) = 1;
    xtr = single((Xtr-xmin)./dx);
    xva = single((Xva-xmin)./dx);
    ytr = single((Ytr-ymin)./dy);
    yva = single((Yva-ymin)./dy);

    % Same BPNN topology as the original model.
    layers = [featureInputLayer(size(X,2),'Normalization','none')];
    for m = 1:numel(hidden_layers)
        layers = [layers
            fullyConnectedLayer(hidden_layers(m))
            reluLayer];
    end
    layers = [layers
        fullyConnectedLayer(Q)];
    net = dlnetwork(layers);

    avgGrad = [];
    avgSqGrad = [];
    step = 0;

    for ep = 1:MaxEpochs
        ix = randperm(size(xtr,1));
        for startRow = 1:MiniBatchSize:numel(ix)
            mb = ix(startRow:min(startRow+MiniBatchSize-1,numel(ix)));
            dlX = dlarray(xtr(mb,:)','CB');
            dlY = dlarray(ytr(mb,:)','CB');
            [loss,gradients] = dlfeval(@modelGradients,net,dlX,dlY);
            step = step+1;
            [net,avgGrad,avgSqGrad] = adamupdate( ...
                net,gradients,avgGrad,avgSqGrad,step,InitialLearnRate);
        end

        % Predictions for each output on ALL samples, once per epoch.
        pTr = predictBatchwise(net,xtr,EvaluationBatchSize);
        pVa = predictBatchwise(net,xva,EvaluationBatchSize);

        % Normalized MSE (loss-scale, independently for each target).
        TrainMSE_Norm(ep,k,:) = reshape(mean((double(pTr)-double(ytr)).^2,1),1,1,Q);
        ValMSE_Norm(ep,k,:) = reshape(mean((double(pVa)-double(yva)).^2,1),1,1,Q);

        % Inverse transform for physical-unit MSE and R2.
        pTrRaw = double(pTr).*dy + ymin;
        pVaRaw = double(pVa).*dy + ymin;
        TrainMSE_Original(ep,k,:) = reshape(mean((pTrRaw-Ytr).^2,1),1,1,Q);
        ValMSE_Original(ep,k,:) = reshape(mean((pVaRaw-Yva).^2,1),1,1,Q);
        TrainR2(ep,k,:) = reshape(r2Each(Ytr,pTrRaw),1,1,Q);
        ValR2(ep,k,:) = reshape(r2Each(Yva,pVaRaw),1,1,Q);

        if ep==1 || mod(ep,20)==0 || ep==MaxEpochs
            fprintf('  Epoch %d/%d | val mean MSE(norm)=%.5g | val mean R2=%.4f\n', ...
                ep,MaxEpochs,mean(reshape(ValMSE_Norm(ep,k,:),1,Q),'omitnan'), ...
                mean(reshape(ValR2(ep,k,:),1,Q),'omitnan'));
        end
    end

    % Save final-epoch OOF predictions; each sample appears in exactly 1 fold.
    OOF_Pred(isVal,:) = pVaRaw;
    OOF_SquaredError_Norm(isVal,:) = (double(pVa)-double(yva)).^2;
end

%% 4. EXPORT: one Origin-ready pair of sheets per OUTPUT
outputFile = fullfile(resultDir,'CV10_PerOutput_Metrics.xlsx');
if exist(outputFile,'file'), delete(outputFile); end
Epoch = (1:MaxEpochs)';
seriesNames = {'Train_R2','Val_R2','Train_MSE_Norm', ...
               'Val_MSE_Norm','Train_MSE_Original','Val_MSE_Original'};
seriesData = {TrainR2,ValR2,TrainMSE_Norm, ...
              ValMSE_Norm,TrainMSE_Original,ValMSE_Original};

for j = 1:Q
    sumTable = table(Epoch);
    foldTable = table(Epoch);
    for t = 1:numel(seriesNames)
        values = seriesData{t}(:,:,j); % epochs x 10 folds
        sn = seriesNames{t};
        sumTable.([sn '_Mean']) = mean(values,2,'omitnan');
        sumTable.([sn '_SD']) = std(values,0,2,'omitnan');
        for k = 1:K
            foldTable.(sprintf('%s_F%02d',sn,k)) = values(:,k);
        end
    end
    sheetName = sprintf('Y%d',y_column(j));
    writetable(sumTable,outputFile,'Sheet',sheetName);
    writetable(foldTable,outputFile,'Sheet',[sheetName '_Folds']);
end

%% 5. OOF SCORES: final unbiased 10-fold metrics in original units
sse = sum((Y-OOF_Pred).^2,1);
sst = sum((Y-mean(Y,1)).^2,1);
R2_OOF = 1-sse./sst;
R2_OOF(sst<=eps) = NaN;
MSE_OOF_Original = mean((Y-OOF_Pred).^2,1);
RMSE_OOF_Original = sqrt(MSE_OOF_Original);
% Note: for OOF the normalized error used each fold's OWN training scaler.
MSE_OOF_Norm = mean(OOF_SquaredError_Norm,1);

Summary = table(y_column(:),R2_OOF(:),MSE_OOF_Original(:), ...
    RMSE_OOF_Original(:),MSE_OOF_Norm(:), ...
    'VariableNames',{'TargetColumn','OOF_R2','OOF_MSE_Original', ...
    'OOF_RMSE_Original','OOF_MSE_Normalized'});
writetable(Summary,outputFile,'Sheet','OOF_Summary');

% Per-fold final validation scores for assessing variability among folds.
Fold = repelem((1:K)',Q);
TargetColumn = repmat(y_column(:),K,1);
Final_R2 = nan(K*Q,1);
Final_MSE_Original = nan(K*Q,1);
Final_MSE_Normalized = nan(K*Q,1);
for k = 1:K
    for j = 1:Q
        p = (k-1)*Q+j;
        Final_R2(p) = ValR2(end,k,j);
        Final_MSE_Original(p) = ValMSE_Original(end,k,j);
        Final_MSE_Normalized(p) = ValMSE_Norm(end,k,j);
    end
end
FoldScores = table(Fold,TargetColumn,Final_R2, ...
    Final_MSE_Original,Final_MSE_Normalized);
writetable(FoldScores,outputFile,'Sheet','Fold_Final_Scores');

% Aggregate loss across outputs for comparison with training loss.
% True optimizer loss: normalized MSE averaged over all 9 outputs.
Overall = table(Epoch);
for t = [3,4]
    s = mean(seriesData{t},3,'omitnan'); % epochs x folds
    Overall.([seriesNames{t} '_Mean']) = mean(s,2,'omitnan');
    Overall.([seriesNames{t} '_SD']) = std(s,0,2,'omitnan');
end
writetable(Overall,outputFile,'Sheet','Overall_Loss');

% Export physical-unit OOF predictions to CSV (better for large datasets).
OOF = table((1:N)',foldID,'VariableNames',{'Sample','Fold'});
for j = 1:Q
    OOF.(sprintf('True_Y%d',y_column(j))) = Y(:,j);
    OOF.(sprintf('Pred_Y%d',y_column(j))) = OOF_Pred(:,j);
end
writetable(OOF,fullfile(resultDir,'OOF_Predictions.csv'));
save(fullfile(resultDir,'CV10_PerOutput.mat'), ...
     'TrainR2','ValR2','TrainMSE_Norm','ValMSE_Norm', ...
     'TrainMSE_Original','ValMSE_Original','OOF_Pred', ...
     'foldID','R2_OOF','MSE_OOF_Original','MSE_OOF_Norm','-v7.3');

fprintf('\nDONE. Files in: %s\n',resultDir);
fprintf('Workbook: %s\n',outputFile);
disp(Summary);

%% Local functions
function [loss,gradients] = modelGradients(net,dlX,dlY)
    yPred = forward(net,dlX);
    % Mean over both samples and target channels, as in multi-output MSE.
    loss = mean((yPred-dlY).^2,'all');
    gradients = dlgradient(loss,net.Learnables);
end

function yPred = predictBatchwise(net,x,batchSize)
    n = size(x,1);
    yPred = [];
    for i = 1:batchSize:n
        idx = i:min(i+batchSize-1,n);
        pred = extractdata(predict(net,dlarray(x(idx,:)','CB')))';
        if isempty(yPred)
            yPred = zeros(n,size(pred,2),'like',pred);
        end
        yPred(idx,:) = pred;
    end
end

function r2 = r2Each(y,pred)
    sse = sum((y-pred).^2,1);
    sst = sum((y-mean(y,1)).^2,1);
    r2 = 1-sse./sst;
    r2(sst<=eps) = NaN;
end
