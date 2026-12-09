function MatingPool = TournamentSelection_v2(Population, tournamentSize, epsilon)
    % Perform tournament selection
    N = length(Population);
    MatingPool = Population;
    
    % Calculate the crowding distance of each solution
    CrowdDis = CrowdingDistance(Population.objs, ones(1, N));
    
    for i = 1:N
        candidates = randperm(N, tournamentSize);
        best = candidates(1);
        for j = 2:tournamentSize
            if epsilon_dominance(Population(candidates(j)).objs, Population(best).objs, epsilon)
                best = candidates(j);
            elseif epsilon_dominance(Population(best).objs, Population(candidates(j)).objs, epsilon)
                continue;
            elseif CrowdDis(candidates(j)) > CrowdDis(best)
                best = candidates(j);
            end
        end
        MatingPool(i) = Population(best);
    end
end

function dominated = epsilon_dominance(p1, p2, epsilon)
    dominated = all(p1 <= p2 + epsilon) && any(p1 < p2 + epsilon);
end
