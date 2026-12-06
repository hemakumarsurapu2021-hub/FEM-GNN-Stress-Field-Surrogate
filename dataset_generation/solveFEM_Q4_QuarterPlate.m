function [U, F, K_global, fixedDOF, freeDOF] = ...
solveFEM_Q4_QuarterPlate(coordinates, elements, params)
% -----------------------------------------------------
% FEM SOLVER FOR Q4 ELEMENT (QUARTER PLATE WITH HOLE)
% -----------------------------------------------------
% This function performs:
% 1. Global stiffness matrix assembly
% 2. Force vector construction using CONSISTENT TRACTION LOAD
% 3. Application of boundary conditions (symmetry)
% 4. Solution of reduced system KU = F
%
% NOTE:
% Consistent traction replaces lumped nodal force approach
% to eliminate artificial stress concentration at corners.
%
% INPUT:
%   coordinates : [nNodes x 2] nodal coordinates
%   elements    : [nElem x 4] connectivity matrix
%   params      : struct with E, nu, t, tx, ty, BC_type
%                 (tx, ty = traction on the right edge, MPa)
%
% OUTPUT:
%   U           : displacement vector [nDof x 1]
%   F           : global force vector (sparse)
%   K_global    : global stiffness matrix (sparse)
%   fixedDOF    : constrained DOFs
%   freeDOF     : unconstrained DOFs
% -----------------------------------------------------

    E = params.E;
    nu = params.nu;
    t = params.t;

    % ------------------ DOF SETUP ------------------
    nNodes = size(coordinates,1);       
    nDof   = 2 * nNodes;                

    % ------------------ GLOBAL STIFFNESS MATRIX ------------------
    % Already assumed to be assembled using sparse triplet method
    K_global = assembleGlobalStiffnessQ4(coordinates, elements, E, nu, t);

    % -----------------------------------------------------
    % FORCE VECTOR (CONSISTENT TRACTION IMPLEMENTATION)
    % -----------------------------------------------------
    % Instead of lumped nodal forces, we integrate traction
    % using shape functions → avoids artificial stress spikes

    F = sparse(nDof,1);   % Sparse vector improves efficiency

    tol = 1e-6;

    % Identify right boundary nodes (where traction is applied)
    rightNodes = find(abs(coordinates(:,1) - max(coordinates(:,1))) < tol);

    % Sort nodes in Y-direction to ensure correct edge connectivity
    [~, idx] = sort(coordinates(rightNodes,2));
    rightNodes = rightNodes(idx);

    % 2-point Gauss integration for line element
    gp = [-1/sqrt(3), 1/sqrt(3)];
    w  = [1, 1];

    % Loop over boundary edges
    for i = 1:length(rightNodes)-1

        % Edge nodes
        n1 = rightNodes(i);
        n2 = rightNodes(i+1);

        % Coordinates of edge nodes
        x1 = coordinates(n1,:);
        x2 = coordinates(n2,:);

        % Edge length
        L = norm(x2 - x1);

        % Loop over Gauss points
        for g = 1:2

            xi = gp(g);

            % Linear shape functions for edge (2-node element)
            N1 = (1 - xi)/2;
            N2 = (1 + xi)/2;

            % Jacobian for 1D mapping
            J_edge = L/2;

            % Traction vector: tx normal, ty tangential (shear)
            traction = [params.tx; params.ty];
            
            % Consistent nodal force contribution
            f_local = [N1; N2] * t * J_edge * w(g);
            
            % x-direction contribution
            F(2*n1 - 1) = F(2*n1 - 1) + f_local(1) * traction(1);
            F(2*n2 - 1) = F(2*n2 - 1) + f_local(2) * traction(1);
            
            % y-direction contribution
            F(2*n1) = F(2*n1) + f_local(1) * traction(2);
            F(2*n2) = F(2*n2) + f_local(2) * traction(2);

        end
    end

    % -----------------------------------------------------
    % BOUNDARY CONDITIONS (SYMMETRY CONDITIONS)
    % -----------------------------------------------------

    fixedDOF = [];

    switch params.BC_type
    
        case 1
            % Quarter symmetry
    
            leftNodes = find(abs(coordinates(:,1)) < tol);
            bottomNodes = find(abs(coordinates(:,2)) < tol);
    
            % ux = 0 on left
            fixedDOF = [fixedDOF; 2*leftNodes - 1];
    
            % uy = 0 on bottom
            fixedDOF = [fixedDOF; 2*bottomNodes];
    
        otherwise
            error('Unsupported BC_type');
    
    end
    
    fixedDOF = unique(fixedDOF);

    % -----------------------------------------------------
    % FREE DOFs
    % -----------------------------------------------------
    allDOF  = 1:nDof;
    freeDOF = setdiff(allDOF, fixedDOF);

    % -----------------------------------------------------
    % SOLVE SYSTEM KU = F
    % -----------------------------------------------------
    U = zeros(nDof,1);

    % Solve reduced system (sparse solver automatically used)
    U(freeDOF) = K_global(freeDOF, freeDOF) \ F(freeDOF);

end