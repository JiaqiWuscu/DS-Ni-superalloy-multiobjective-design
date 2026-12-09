function Population = EnvironmentalSelection_v2(Population, N, epsilon)
    % The environmental selection of NSGA-II
    % 使用ε占优
    % Non-dominated sorting
    [FrontNo, MaxFNo] = NDSort(Population.objs, N);
    Next = FrontNo < MaxFNo;
    
    % Calculate the crowding distance of each solution
    CrowdDis = CrowdingDistance(Population.objs, FrontNo);
    
    % Select the solutions in the last front based on epsilon-dominance
    Last = find(FrontNo == MaxFNo);
    if length(Last) > N - sum(Next)
        % Apply epsilon-dominance sorting to select remaining solutions
        Selected = EpsilonDominanceSorting(Population(Last), N - sum(Next), epsilon);
        if sum(Selected) > N - sum(Next)
            Last_temp = Last(Selected);
            Selected(Selected == 0) = [];
            Next(Last_temp(Selected(1: N - sum(Next)))) = true;
        else
            Next(Last(Selected)) = true;
        end
    else
        Next(Last) = true;
    end
    
    % Population for next generation
    Population = Population(Next);
    end
    
function Selected = EpsilonDominanceSorting(Population, K, epsilon)
    % Epsilon-dominance sorting
    N = length(Population);
    Selected = false(1, N);
    Count = 0;

    while Count < K
        % Randomly pick a solution
        i = find(~Selected, 1);
        if isempty(i)
            break;
        end
        Selected(i) = true;
        Count = Count + 1;
    
        % Remove all solutions epsilon-dominated by the picked solution
        for j = find(~Selected)
            if epsilon_dominance(Population(i).objs, Population(j).objs, epsilon)
                Selected(j) = true;
                Count = Count + 1;
            end
        end
    end
end

function dominated = epsilon_dominance(p1, p2, epsilon)
    dominated = all(abs(p2 - p1) > epsilon);
end

