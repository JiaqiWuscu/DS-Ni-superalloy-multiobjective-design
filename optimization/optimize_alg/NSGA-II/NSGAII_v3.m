classdef NSGAII_v3 < ALGORITHM
% <multi> <real/integer/label/binary/permutation> <constrained/none>
% Nondominated sorting genetic algorithm II
% 使用epsilon占优

    methods
        function main(Algorithm,Problem)
            %% Parameter setting
            [precision, epsilon] = Algorithm.ParameterSet(0, 0);

            %% Generate random population
            Population = Problem.Initialization();
            [Population,FrontNo,CrowdDis] = EnvironmentalSelection_v3(Population,Problem.N, epsilon);

            %% Optimization
            dec_all = Population.decs;
            while Algorithm.NotTerminated(Population)
                MatingPool = TournamentSelection_v1(2,Problem.N,FrontNo,-CrowdDis);
                Offspring  = OperatorGA_v1(Problem,Population(MatingPool),precision);
                [Population,FrontNo,CrowdDis] = EnvironmentalSelection_v3([Population,Offspring],Problem.N, epsilon);
                
                dec_all = [dec_all; Offspring.decs];
            end
            dec_all = unique(dec_all, 'rows');
            cd(fileparts(mfilename('fullpath')))
            save('../../result/all_alloys.mat', 'dec_all');
        end
    end
end