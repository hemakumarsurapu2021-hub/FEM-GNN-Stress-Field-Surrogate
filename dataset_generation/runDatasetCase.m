function res = runDatasetCase( ...
    caseID, caseName, caseDir, params, cfg)

    %% ---------------------------------------------------------
    % Start timer
    % ----------------------------------------------------------

    totalTimer = tic;

    %% ---------------------------------------------------------
    % 1. Create geometry
    % ----------------------------------------------------------

    geoOut = fullfile( ...
        caseDir, ...
        [caseName '.geo']);

    modifyGeoParameters( ...
        cfg.geoTemplate, ...
        geoOut, ...
        params);

    %% ---------------------------------------------------------
    % 2. Generate mesh
    % ----------------------------------------------------------

    mshFile = fullfile( ...
        caseDir, ...
        [caseName '.msh']);

    meshTimer = tic;

    runGmsh( ...
        cfg.gmshPath, ...
        geoOut, ...
        mshFile);

    mesh_runtime = toc(meshTimer);

    %% ---------------------------------------------------------
    % 3. Parse mesh
    % ----------------------------------------------------------

    [coordinates, elements] = ...
        meshParserQ4(mshFile);

    nNodes = size(coordinates,1);
    nElements = size(elements,1);

    %% ---------------------------------------------------------
    % 4. FEM solve
    % ----------------------------------------------------------

    solveTimer = tic;

    [U, F, K_global, fixedDOF, freeDOF] = ...
        solveFEM_Q4_QuarterPlate( ...
            coordinates, ...
            elements, ...
            params);

    solve_runtime = toc(solveTimer);

    %% ---------------------------------------------------------
    % 5. Stress calculation
    % ----------------------------------------------------------

    postTimer = tic;

    [stress, stressNode, strain, strainNode] = ...
        computeStressQ4( ...
            coordinates, ...
            elements, ...
            U, ...
            params.E, ...
            params.nu);


    %% ---------------------------------------------------------
    % 6. Hoop stress
    % ----------------------------------------------------------

    [theta, sigma_theta, ...
        theta_sorted, sigma_theta_sorted] = computeHoopStressEllipseQ4( ...
            coordinates, ...
            elements, ...
            stress, ...
            params.a, ...
            params.b);

    sigma_max = max(sigma_theta_sorted);

    %% ---------------------------------------------------------
    % 7. Additional outputs
    % ----------------------------------------------------------

    maxDisplacement = max(abs(U));

    %% Von Mises stress

    sigma_xx = stressNode(:,1);
    sigma_yy = stressNode(:,2);
    tau_xy   = stressNode(:,3);

    vonMises = sqrt(sigma_xx.^2 - sigma_xx .* sigma_yy + sigma_yy.^2 + 3*tau_xy.^2);

    maxVonMises = max(vonMises);

    %% Number of elements around hole


    nElemsOnHole = ...
        countElemsOnEllipse( ...
        coordinates, ...
        elements, ...
        params.a, ...
        params.b);

    postprocess_runtime = toc(postTimer);

    total_runtime = mesh_runtime + solve_runtime + postprocess_runtime;

    fprintf('\n');
    fprintf('Timing summary for %s:\n', caseName);
    fprintf('  Mesh generation : %.4f s\n', mesh_runtime);
    fprintf('  FEM solve       : %.4f s\n', solve_runtime);
    fprintf('  Post-processing : %.4f s\n', postprocess_runtime);
    fprintf('  TOTAL           : %.4f s\n', total_runtime);

    %% SCF / Analytical validation
    
    if abs(params.ty) < 1e-12
    
        % Analytical solution is valid for the original
        % uniaxial loading case
        analytical_sigma = ...
            params.tx * ...
            (1 + 2*params.b/params.a);
    
        SCF = sigma_max / params.tx;
    
    else
    
        % No simple analytical reference used for
        % generalized biaxial loading
        analytical_sigma = NaN;
        SCF = NaN;
    
    end

%%
    %fprintf('\nDEBUG saveFieldData:\n');
    %whos U stressNode strainNode vonMises params
    %% ---------------------------------------------------------
    % 8. Save field data
    % ----------------------------------------------------------

    saveFieldData( ...
        caseDir, ...
        coordinates, ...
        elements, ...
        U, ...
        stressNode, ...
        strainNode, ...
        params);

    %% ---------------------------------------------------------
    % 9. Save raw FEM result
    % ----------------------------------------------------------

    save( ...
        fullfile(caseDir,'results.mat'), ...
        'coordinates', ...
        'elements', ...
        'U', ...
        'F', ...
        'K_global', ...
        'fixedDOF', ...
        'freeDOF', ...
        'stress', ...
        'stressNode', ...
        'strain', ...
        'strainNode', ...
        'vonMises', ...
        'theta', ...
        'sigma_theta', ...
        'theta_sorted', ...
        'sigma_theta_sorted', ...
        'params',...
        'mesh_runtime', ...
        'solve_runtime', ...
        'postprocess_runtime', ...
        'total_runtime');

    %% ---------------------------------------------------------
    % 10. Return scalar dataset row
    % ----------------------------------------------------------

    res.caseID = caseID;

    res.a = params.a;
    res.b = params.b;

    res.W = params.W;
    res.H = params.H;

    res.BC_type = params.BC_type;

    res.tx = params.tx;
    res.ty = params.ty;

    res.E = params.E;
    res.nu = params.nu;
    res.t = params.t;

    res.lc = params.lc;

    res.nNodes = nNodes;
    res.nElements = nElements;
    res.nElemsOnHole = nElemsOnHole;

    res.maxHoopStress = sigma_max;

    res.analyticalHoopStress = analytical_sigma;

    res.SCF = SCF;

    res.maxVonMises = maxVonMises;

    res.maxDisplacement = maxDisplacement;

    res.mesh_runtime_sec = mesh_runtime;

    res.solve_runtime_sec = solve_runtime;

    res.postprocess_runtime_sec = postprocess_runtime;

    res.total_runtime_sec = toc(totalTimer);

    %% ---------------------------------------------------------
    % Save timing information for this individual case
    % ---------------------------------------------------------

    runtimeFile = fullfile(caseDir, 'runtime.txt');

    fid = fopen(runtimeFile, 'w');

    if fid ~= -1

        fprintf(fid, 'FEM SIMULATION RUNTIME\n');
        fprintf(fid, '======================\n\n');

        fprintf(fid, 'Case ID: %d\n', caseID);
        fprintf(fid, 'Case Name: %s\n\n', caseName);

        fprintf(fid, 'Mesh generation time      : %.6f sec\n', ...
            mesh_runtime);

        fprintf(fid, 'FEM solve time            : %.6f sec\n', ...
            solve_runtime);

        fprintf(fid, 'Post-processing time      : %.6f sec\n', ...
            postprocess_runtime);

        fprintf(fid, 'Total FEM simulation time : %.6f sec\n', ...
            total_runtime);

        fclose(fid);

    else

        warning('Could not create runtime file for %s', caseName);

    end

end