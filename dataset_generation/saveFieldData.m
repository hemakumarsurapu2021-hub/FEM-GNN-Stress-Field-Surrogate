
function saveFieldData(caseDir, coordinates, elements, U, stressNode, ...
                       strainNode, params)

%% Coordinates
writematrix(coordinates, fullfile(caseDir,'coordinates.csv'));

%% Elements
writematrix(elements, fullfile(caseDir,'elements.csv'));

%% Displacement
Ux = U(1:2:end);
Uy = U(2:2:end);

writematrix(Ux, fullfile(caseDir,'Ux.csv'));
writematrix(Uy, fullfile(caseDir,'Uy.csv'));

%% Stress
writematrix(stressNode(:,1), fullfile(caseDir,'sigma_xx.csv'));
writematrix(stressNode(:,2), fullfile(caseDir,'sigma_yy.csv'));
writematrix(stressNode(:,3), fullfile(caseDir,'tau_xy.csv'));

%% Strain
writematrix(strainNode(:,1), fullfile(caseDir,'epsilon_xx.csv'));
writematrix(strainNode(:,2), fullfile(caseDir,'epsilon_yy.csv'));
writematrix(strainNode(:,3), fullfile(caseDir,'epsilon_xy.csv'));

%% Von Mises
vonMises = sqrt( ...
    stressNode(:,1).^2 ...
    - stressNode(:,1).*stressNode(:,2) ...
    + stressNode(:,2).^2 ...
    + 3*stressNode(:,3).^2);

writematrix(vonMises, fullfile(caseDir,'von_mises.csv'));

%% Node features
nNodes = size(coordinates,1);

tol = 1e-8;

BCx = double(abs(coordinates(:,1)) < tol);
BCy = double(abs(coordinates(:,2)) < tol);

node_features = [ ...
    coordinates, ...
    repmat(params.E,nNodes,1), ...
    repmat(params.nu,nNodes,1), ...
    repmat(params.t,nNodes,1), ...
    repmat(params.tx,nNodes,1), ...
    repmat(params.ty,nNodes,1), ...
    BCx, ...
    BCy];

writematrix(node_features, fullfile(caseDir,'node_features.csv'));

%% Graph edges
% Every Q4 element side becomes an edge in both directions (n1->n2, n2->n1).
% Node numbers are 1-based (MATLAB); dataset.py converts them to 0-based.
edges = [];

for e = 1:size(elements,1)

    n1 = elements(e,1);
    n2 = elements(e,2);
    n3 = elements(e,3);
    n4 = elements(e,4);

    edges = [edges;
        n1 n2;
        n2 n1;
        n2 n3;
        n3 n2;
        n3 n4;
        n4 n3;
        n4 n1;
        n1 n4];
end

edges = unique(edges,'rows');

%% Edge features
src = edges(:,1);
dst = edges(:,2);

dx = coordinates(dst,1) - coordinates(src,1);
dy = coordinates(dst,2) - coordinates(src,2);

distance = sqrt(dx.^2 + dy.^2);

edge_features = [dx dy distance];

writematrix(edges, fullfile(caseDir,'edge_index.csv'));
writematrix(edge_features, fullfile(caseDir,'edge_features.csv'));

end