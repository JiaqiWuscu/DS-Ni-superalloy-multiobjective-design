function [Population,FrontNo,CrowdDis] = EnvironmentalSelection_v3(Population,N, epsilon)
% The environmental selection of NSGA-II

%------------------------------- Copyright --------------------------------
% Copyright (c) 2022 BIMK Group. You are free to use the PlatEMO for
% research purposes. All publications which use this platform or any code
% in the platform should acknowledge the use of "PlatEMO" and reference "Ye
% Tian, Ran Cheng, Xingyi Zhang, and Yaochu Jin, PlatEMO: A MATLAB platform
% for evolutionary multi-objective optimization [educational forum], IEEE
% Computational Intelligence Magazine, 2017, 12(4): 73-87".
%--------------------------------------------------------------------------

    %% 唯一化值
    GridObj = floor(Population.objs./epsilon);
    [~, idx] = unique(GridObj, 'rows');

    if numel(idx) < N
        if numel(idx) < N - numel(idx)
            idx = [idx; (randi(numel(idx), [1, N - numel(idx)]))'];
        else
            idx = [idx; (randperm(numel(idx), N - numel(idx)))'];
        end
    end

    Population =  Population(idx);
    GridObj = GridObj(idx, :);

    %% Non-dominated sorting
    [FrontNo,MaxFNo] = NDSort(GridObj,Population.cons,N);
    Next = FrontNo < MaxFNo;
    
    %% Calculate the crowding distance of each solution
    CrowdDis = CrowdingDistance(GridObj,FrontNo);
    
    %% Select the solutions in the last front based on their crowding distances
    Last     = find(FrontNo==MaxFNo);
    [~,Rank] = sort(CrowdDis(Last),'descend');
    Next(Last(Rank(1:N-sum(Next)))) = true;
    
    %% Population for next generation
    Population = Population(Next);
    FrontNo    = FrontNo(Next);
    CrowdDis   = CrowdDis(Next);
end

