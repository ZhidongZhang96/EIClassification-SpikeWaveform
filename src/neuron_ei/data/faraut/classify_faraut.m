function results = classify_faraut(inputMat, outputCsv)
%CLASSIFY_FARAUT Classify prepared Faraut unit means and write one CSV row per phase.
%   results = classify_faraut(inputMat, outputCsv)
% Retained for external/reproduction; Python analysis uses the completed CSV.
% Prepare input with Python data.faraut.prepare().
% Reference code remains
% unchanged; rows requiring review are retained with an empty cell_type.
arguments
    inputMat (1, :) char
    outputCsv (1, :) char
end
inputMat = char(java.io.File(inputMat).getCanonicalPath());
outputCsv = char(java.io.File(outputCsv).getCanonicalPath());
scriptFolder = fileparts(mfilename('fullpath'));
root = scriptFolder;
while ~isfile(fullfile(root, 'pyproject.toml'))
    parent = fileparts(root);
    if strcmp(parent, root)
        error('faraut:MissingRepository', 'Cannot locate repository root containing pyproject.toml');
    end
    root = parent;
end
helpers = fullfile(root, 'reference', 'cellclassifier', 'helpers');
modelFile = fullfile(helpers, 'eap_svm_classifiers.mat');
if ~isfile(inputMat)
    error('faraut:MissingInput', 'Prepared input does not exist: %s', inputMat);
end
if strcmp(inputMat, outputCsv)
    error('faraut:OutputIsInput', 'Output CSV must differ from the prepared MAT file');
end
if isempty(which('findpeaks')) || isempty(which('fitcsvm')) || ...
        ~license('test', 'Signal_Toolbox') || ~license('test', 'Statistics_Toolbox')
    error('faraut:MissingToolboxes', ...
        'Install and license Signal Processing Toolbox and Statistics and Machine Learning Toolbox');
end
if ~isfile(modelFile)
    error('faraut:MissingModel', 'Missing bundled helper-local model: %s', modelFile);
end
oldPwd = pwd;
oldPath = path;
cleanup = onCleanup(@() restoreEnvironment(oldPwd, oldPath)); %#ok<NASGU>
addpath(scriptFolder, '-begin');
addpath(helpers, '-begin');
% The original classifier uses load('eap_svm_classifiers.mat'). Running from
% its own directory guarantees this exact bundle, without editing that code.
cd(helpers);
model = load(modelFile, 'expClass_NS_BS', 'scale_NS_BS');
if ~isfield(model, 'expClass_NS_BS') || numel(model.expClass_NS_BS) ~= 1000 || ...
        ~isfield(model.expClass_NS_BS, 'svmModel') || ...
        ~all(arrayfun(@(item) isobject(item.svmModel) && ~isempty(item.svmModel), model.expClass_NS_BS)) || ...
        ~isfield(model, 'scale_NS_BS') || size(model.scale_NS_BS, 1) ~= 4 || size(model.scale_NS_BS, 2) < 4
    error('faraut:InvalidModel', 'The 1000 trained SVM objects and scaling matrix must load successfully');
end
clear model
input = load(inputMat, 'units', 'metadata');
if ~isfield(input, 'units') || ~isfield(input, 'metadata') || ...
        ~isstruct(input.units) || isempty(input.units) || ...
        ~any(string(input.metadata.schema_version) == ["1.0" "1.1"]) || ...
        input.metadata.waveform_sampling_rate_hz ~= 100000 || ...
        string(input.metadata.waveform_amplitude_unit) ~= "uV" || ...
        string(input.metadata.spike_timestamp_unit) ~= "us"
    error('faraut:InvalidPreparedData', 'Expected nonempty Faraut schema 1.0/1.1 with 100 kHz/uV waveforms and us spike timestamps');
end
units = input.units;
if numel(unique(string({units.unit_id}))) ~= numel(units)
    error('faraut:DuplicateUnits', 'Prepared data must contain unique unit IDs');
end
modelHash = sha256File(modelFile);
classifierHash = sha256File(fullfile(helpers, 'classifyEAP.m'));
metricHash = sha256File(fullfile(helpers, 'eapWaveformMetrics.m'));
preparedHash = sha256File(inputMat);
runTime = string(datetime('now', 'TimeZone', 'UTC', 'Format', 'yyyy-MM-dd''T''HH:mm:ss''Z'''));
template = struct('unit_id', "", 'session', "", 'task', "", 'channel', NaN, ...
    'released_unit_id', NaN, 'original_cluster_id', NaN, 'brain_area_code', NaN, ...
    'brain_area', "", 'phase', "", 'n_spikes_total', NaN, 'snr', "", ...
    'isolation_distance', "", 'data_warnings', "", 'source_file', "", ...
    'source_file_sha256', "", 'model_file', repositoryRelative(modelFile, root), 'model_sha256', modelHash, ...
    'classifier_sha256', classifierHash, 'metric_helper_sha256', metricHash, ...
    'prepared_mat_file', repositoryRelative(inputMat, root), ...
    'prepared_mat_sha256', preparedHash, 'classification_input_sha256', preparedHash, ...
    'run_timestamp_utc', runTime, ...
    'status', "", 'status_reason', "", 'cell_type', "", ...
    'ns_vote_fraction', NaN, 'bs_vote_fraction', NaN, 'amplitude_uv', NaN, ...
    'half_width_ms', NaN, 'trough_to_peak_ms', NaN, 'repolarization_ms', NaN);
rows = repmat(template, 2*numel(units), 1);
phases = ["learn" "recog"];
started = tic;
for index = 1:numel(units)
    unit = units(index);
    for phaseIndex = 1:2
        row = template;
        for name = ["unit_id" "session" "task" "brain_area" "source_file" "source_file_sha256"]
            row.(name) = string(unit.(name));
        end
        row.source_file = repositoryRelative(unit.source_file, root);
        for name = ["channel" "released_unit_id" "original_cluster_id" "brain_area_code"]
            row.(name) = double(unit.(name));
        end
        row.phase = phases(phaseIndex);
        row.n_spikes_total = numel(unit.spike_times_us);
        row.snr = finiteNumberText(unit.snr);
        row.isolation_distance = finiteNumberText(unit.isolation_distance);
        if ~isempty(unit.data_warnings)
            row.data_warnings = join(string(unit.data_warnings(:)), '|');
        end
        if ~isfinite(unit.original_cluster_id)
            classification = faraut_classify_waveform([]);
            classification.status = "ambiguous_unit_identity";
            classification.status_reason = "Released unit maps to multiple original cluster IDs";
        else
            classification = faraut_classify_waveform(unit.("mean_waveform_" + row.phase));
        end
        names = fieldnames(classification);
        for fieldIndex = 1:numel(names)
            row.(names{fieldIndex}) = classification.(names{fieldIndex});
        end
        rows(2*(index-1)+phaseIndex) = row;
    end
    if mod(index, 25) == 0 || index == numel(units)
        fprintf('Processed %d/%d units (%d phase rows), %.1f s\n', ...
            index, numel(units), 2*index, toc(started));
    end
end
results = struct2table(rows);
outputFolder = fileparts(outputCsv);
if ~isfolder(outputFolder)
    mkdir(outputFolder);
end
temporaryCsv = [tempname(outputFolder) '.csv'];
fileCleanup = onCleanup(@() removeTemporary(temporaryCsv)); %#ok<NASGU>
writetable(results, temporaryCsv, 'QuoteStrings', true, 'Encoding', 'UTF-8');
movefile(temporaryCsv, outputCsv, 'f');
fprintf('Wrote %d rows to %s\n', height(results), outputCsv);
statuses = unique(results.status);
for status = statuses.'
    fprintf('  %s: %d\n', status, sum(results.status == status));
end
end

function text = finiteNumberText(value)
text = "";
if isscalar(value) && isfinite(value)
    text = string(sprintf('%.17g', value));
end
end

function value = repositoryRelative(filename, root)
filename = char(filename);
target = java.io.File(filename);
if target.isAbsolute()
    base = java.io.File(root).toPath();
    filename = char(base.relativize(target.toPath()).toString());
end
value = string(strrep(filename, '\', '/'));
end

function hash = sha256File(filename)
file = fopen(filename, 'rb');
if file < 0
    error('faraut:UnreadableFile', 'Cannot read %s', filename);
end
cleanup = onCleanup(@() fclose(file)); %#ok<NASGU>
digest = javaMethod('getInstance', 'java.security.MessageDigest', 'SHA-256');
while ~feof(file)
    bytes = fread(file, 1024*1024, '*uint8');
    digest.update(bytes);
end
hash = string(lower(reshape(dec2hex(typecast(digest.digest(), 'uint8'), 2).', 1, [])));
end

function restoreEnvironment(oldPwd, oldPath)
cd(oldPwd);
path(oldPath);
end

function removeTemporary(filename)
if isfile(filename)
    delete(filename);
end
end
