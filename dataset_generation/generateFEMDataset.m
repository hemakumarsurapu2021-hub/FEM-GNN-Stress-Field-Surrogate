%% ============================================================
%  generateFEMDataset.m
%
%  Automated FEM dataset generation for the GNN surrogate models.
%
%  For every case:
%    random parameters -> .geo -> Gmsh mesh -> Q4 FEM solve
%    -> nodal fields + graph CSV files in <outputRoot>/fields/case_XXXXXX
%
%  Run from this folder (dataset_generation/), so the .geo template
%  and all helper functions are found.
% ============================================================

clc;
clear;
close all;

%% ------------------------------------------------------------
% CONFIGURATION
% ------------------------------------------------------------

cfg.numCases = 50000;     % No of Simulations

% Same seed -> same random parameters every run.
% Keep the SAME seed for the fine / medium / coarse datasets (only change the
% lc range in sampleDatasetParameters.m) to get the same geometries and loads
% at different mesh resolutions.
cfg.seed = 42;

% Path to the Gmsh executable (tested with Gmsh 4.15.2)
%   Windows : 'C:\path\to\gmsh.exe'
%   Linux   : 'gmsh'  (if on PATH)
cfg.gmshPath = "path/to/gmsh.exe";

cfg.geoTemplate = 'Elliptical_Hole_quad.geo';     % Which geometry template to use

% Where to store data. Case folders are written to <outputRoot>/fields/,
% which is the folder DATASET_ROOT in config.py points to.
% Use data/fine_mesh, data/medium_mesh or data/coarse_mesh to match the lc range.
cfg.outputRoot = fullfile('..', 'data', 'coarse_mesh');   % matches the lc range set in sampleDatasetParameters.m

% Not used by the current version (kept for later options)
cfg.savePlots = false;
cfg.saveGraphData = true;
cfg.datasetVersion = 'GNN_v1';

rng(cfg.seed);

%% ------------------------------------------------------------
% CREATE DIRECTORIES
% ------------------------------------------------------------

ensureDir(cfg.outputRoot);

cfg.fieldRoot = fullfile(cfg.outputRoot, 'fields');

ensureDir(cfg.fieldRoot);

cfg.scalarCSV = fullfile( ...
    cfg.outputRoot, ...
    'fem_dataset.csv');

%% ------------------------------------------------------------
% DATASET GENERATION
% ------------------------------------------------------------

fprintf('\n');
fprintf('=============================================\n');
fprintf('      FEM DATASET GENERATION\n');
fprintf('=============================================\n');

for caseID = 1:cfg.numCases

    fprintf('\n');
    fprintf('---------------------------------------------\n');
    fprintf('CASE %d / %d\n', caseID, cfg.numCases);
    fprintf('---------------------------------------------\n');

    %% Generate parameters

    params = sampleDatasetParameters();

    fprintf('a         = %.4f mm\n', params.a);
    fprintf('b         = %.4f mm\n', params.b);
    fprintf('W         = %.4f mm\n', params.W);
    fprintf('H         = %.4f mm\n', params.H);
    
    fprintf('E         = %.4f MPa\n', params.E);
    fprintf('nu        = %.4f\n', params.nu);
    fprintf('t         = %.4f mm\n', params.t);
    
    fprintf('tx        = %.4f MPa\n', params.tx);
    fprintf('ty        = %.4f MPa\n', params.ty);
    
    fprintf('lc        = %.4f mm\n', params.lc);

    %% Case name

    caseName = sprintf('case_%06d', caseID);

    caseDir = fullfile( ...
        cfg.fieldRoot, ...
        caseName);

    ensureDir(caseDir);

    %% Run FEM

    try

        res = runDatasetCase( ...
            caseID, ...
            caseName, ...
            caseDir, ...
            params, ...
            cfg);

        %% Save scalar result

        appendDatasetRow( ...
            cfg.scalarCSV, ...
            res);

        fprintf('\nCASE SUCCESSFUL\n');

    catch ME

        fprintf('\nCASE FAILED\n');
        fprintf('%s\n', ME.message);

    end

end

fprintf('\n=============================================\n');
fprintf('DATASET GENERATION COMPLETE\n');
fprintf('=============================================\n');