function params = sampleDatasetParameters()

% =========================================================
% Generate parameters for ONE generalized FEM case
% =========================================================

%% ---------------- GEOMETRY ----------------

params.a = 20 + rand()*(35-20);       % ellipse semi-axis x
params.b = 35 + rand()*(60-35);       % ellipse semi-axis y

params.W = 200 + rand()*(300-200);    % plate width
params.H = 200 + rand()*(300-200);    % plate height

% Make sure geometry remains valid
while params.a >= params.W || params.b >= params.H
    params.W = 200 + rand()*(300-200);
    params.H = 200 + rand()*(300-200);
end


%% ---------------- MATERIAL ----------------

params.E = 50e3 + rand()*(210e3-50e3);   % MPa
params.nu = 0.25 + rand()*(0.40-0.25);

params.t = 3 + rand()*(8-3);              % mm


%% ---------------- LOADING ----------------

% Traction applied on the right boundary (x = W)
% tx : normal traction,  ty : tangential (shear) traction
params.tx = 5 + rand()*(20-5);
params.ty = 0 + rand()*(15-0);


%% ---------------- BOUNDARY CONDITIONS ----------------

% For the first generalized version:
% keep quarter-plate symmetry BCs

params.BC_type = 1;

% x = 0  -> ux = 0
params.BCx = 1;

% y = 0  -> uy = 0
params.BCy = 1;


%% ---------------- MESH ----------------

% Far-field element size. Gmsh refines to lc/5 near the hole.
% Only this range was changed between the three datasets:
%   fine   : 2 + rand()*(6-2)
%   medium : 6 + rand()*(12-6)
%   coarse : 12 + rand()*(20-12)
params.lc = 12 + rand()*(20-12);


end