classdef NSGAII_v1 < ALGORITHM
% <multi> <real/integer/label/binary/permutation> <constrained/none>
% Nondominated sorting genetic algorithm II
% 使用距离占优

    methods
        function main(Algorithm,Problem)
            %% Parameter setting
            precision = Algorithm.ParameterSet(0);

            %% Generate random population
            Population = Problem.Initialization();
            [~,FrontNo,CrowdDis] = EnvironmentalSelection_v1(Population,Problem.N);

            %% Optimization
            a = {};
            while Algorithm.NotTerminated(Population)
                MatingPool = TournamentSelection_v1(2,Problem.N,FrontNo,-CrowdDis);
                Offspring  = OperatorGA_v1(Problem,Population(MatingPool));
                a = [a,{[Population.objs,Offspring.objs]}];
                [Population,FrontNo,CrowdDis] = EnvironmentalSelection_v1([Population,Offspring],Problem.N);
            end
        end
    end
end