function appendDatasetRow(csvFile, res)

% Convert result structure into a table
T = struct2table(res);

% If file does not exist, create it with headers
if ~isfile(csvFile)

    writetable(T, csvFile);

else

    % Append without writing headers again
    writetable(T, csvFile, ...
        'WriteMode', 'append', ...
        'WriteVariableNames', false);

end

end