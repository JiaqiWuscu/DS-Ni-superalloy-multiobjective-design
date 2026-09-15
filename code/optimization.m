%% optimization.m
% Framework for data- and knowledge-driven multi-objective optimization.
%
% The workflow combines surrogate-model predictions with metallurgical
% constraints and NSGA-II. This code is an illustrative framework and is
% not intended to reproduce every numerical result in the manuscript.

clear; clc;
rng(1);

%% 1. Load trained surrogate model
load('../result/surrogate_model_framework.mat', 'model_package');

%% 2. Define design variables
% Example order:
% [Al, Ta, Ti, Nb, W, Mo, Co, Re, Cr, Hf, B, C, Ni-related term,
%  grain size, gamma-prime size]
%
% Adjust these bounds to the exact variable definitions in the released data.
lower_bound = [4, 1, 0, 0, 1, 0, 4, 0, 2, 0, 0.01, 0, 0, 300, 400];
upper_bound = [7, 7, 2, 1, 9, 5, 15, 6, 6, 2, 0.02, 0.1, 0, 300, 400];

%% 3. NSGA-II settings
population_size = 200;
max_generations = 100;
crossover_probability = 0.90;
mutation_probability  = 0.10;

% In the manuscript, the two objectives are maximized:
%   (1) yield strength at 900 degC
%   (2) creep rupture life at 900 degC / 200 MPa
%
% NSGA-II implementations usually minimize objectives, so the predicted
% values can be multiplied by -1 before optimization.

%% 4. Metallurgical constraints used in the knowledge-constrained search
constraints.Vgamma_prime_min = 40;   % vol.%
constraints.Vgamma_prime_max = 70;   % vol.%
constraints.VTCP_max         = 1;    % vol.%
constraints.HTW_min          = 30;   % degC
constraints.G_min            = 58;   % GPa
constraints.delta_min        = -0.5; % %
constraints.delta_max        = 0.0;  % %

%% 5. Objective/constraint evaluator
% The evaluator should:
%   a) normalize candidate compositions;
%   b) call the surrogate model;
%   c) extract target properties and metallurgical descriptors;
%   d) construct two objective functions;
%   e) return constraint violations for the knowledge-constrained search.
%
% Example output mapping (replace with the actual mapping used in your data):
% prediction = [VTCP, ..., HTW, G, delta, Vgamma_prime, YS900, creep900_200, ...]

objectiveFcn = @(x) evaluate_candidates(x, model_package, constraints);

%% 6. Run two optimization schemes
% Scheme A: unconstrained multi-objective optimization
%   Optimize only YS900 and creep900_200.
%
% Scheme B: knowledge-constrained multi-objective optimization
%   Optimize the same two objectives while imposing the five metallurgical
%   constraints defined above.
%
% The exact NSGA-II call depends on the optimization package used by the
% researcher (e.g., PlatEMO or another MATLAB implementation). A generic
% PlatEMO-style call is shown below as a template only.

fprintf('NSGA-II framework prepared.\n');
fprintf('Population size: %d\n', population_size);
fprintf('Generations: %d\n', max_generations);
fprintf('Crossover probability: %.2f\n', crossover_probability);
fprintf('Mutation probability: %.2f\n', mutation_probability);

% Example template:
% [Dec_u, Obj_u] = run_nsga2_unconstrained(objectiveFcn, lower_bound, upper_bound, ...
%     population_size, max_generations, crossover_probability, mutation_probability);
%
% [Dec_c, Obj_c, Con_c] = run_nsga2_constrained(objectiveFcn, lower_bound, upper_bound, ...
%     population_size, max_generations, crossover_probability, mutation_probability);
%
% save('../result/optimization_framework.mat', ...
%     'Dec_u','Obj_u','Dec_c','Obj_c','Con_c');

%% Local evaluator
function [f, g, y] = evaluate_candidates(x, model_package, c)
    % Normalize candidate inputs using training-set preprocessing
    x_n = mapminmax('apply', x', model_package.x_ps)';

    % Surrogate prediction
    y_n = predict(model_package.net, x_n);
    y = mapminmax('reverse', y_n', model_package.y_ps)';

    % ------------------------------------------------------------------
    % IMPORTANT: Replace these column indices with the actual output order
    % used in the released dataset/model.
    % ------------------------------------------------------------------
    idx.VTCP         = 1;
    idx.HTW          = 3;
    idx.G            = 4;
    idx.delta        = 5;
    idx.Vgamma_prime = 6;
    idx.YS900        = 7;
    idx.creep900_200 = 8;

    % Two objectives: maximize -> minimize negative values
    f(:,1) = -y(:, idx.YS900);
    f(:,2) = -y(:, idx.creep900_200);

    % PlatEMO-style constraints: g <= 0 is feasible
    g(:,1) = c.Vgamma_prime_min - y(:, idx.Vgamma_prime);
    g(:,2) = y(:, idx.Vgamma_prime) - c.Vgamma_prime_max;
    g(:,3) = y(:, idx.VTCP) - c.VTCP_max;
    g(:,4) = c.HTW_min - y(:, idx.HTW);
    g(:,5) = c.G_min - y(:, idx.G);
    g(:,6) = c.delta_min - y(:, idx.delta);
    g(:,7) = y(:, idx.delta) - c.delta_max;
end
