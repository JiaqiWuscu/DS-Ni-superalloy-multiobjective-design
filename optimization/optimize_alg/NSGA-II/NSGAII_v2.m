classdef NSGAII_v2 < ALGORITHM
% <multi> <real/integer/label/binary/permutation> <constrained/none>
% Nondominated sorting genetic algorithm II
% 使用epsilon占优

    methods
        function main(Algorithm,Problem)
            %% Parameter setting
            [precision, epsilon] = Algorithm.ParameterSet(0, 0);

            %% Generate random population
            Population = Problem.Initialization();
            Population = EnvironmentalSelection_v2(Population,Problem.N, epsilon);

            %% Optimization
            a = {};
            while Algorithm.NotTerminated(Population)
                MatingPool = TournamentSelection_v2(Population, Problem.N, epsilon);
                Offspring  = OperatorGA_v1(Problem,MatingPool,precision);
                a = [a,{[Population.objs,Offspring.objs]}];
                Population_temp = EnvironmentalSelection_v2([Population,Offspring],Problem.N, epsilon);
                Population = Population_temp;
            end
        end
    end
end