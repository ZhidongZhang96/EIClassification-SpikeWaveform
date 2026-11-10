function result = faraut_classify_waveform(wave, predictClass)
%FARAUT_CLASSIFY_WAVEFORM Apply the agreed eligibility policy to one mean EAP.
% Retained for external/reproduction. Helpers must be on the path.
% The optional prediction function consumes the
% original four features and returns classifyEAP's statistics; batch use calls
% the unchanged classifyEAP. This also permits controlled tie/error tests.
if nargin < 2
    predictClass = @(features) classifyEAP(features, 0);
end
result = struct('status', "", 'status_reason', "", 'cell_type', "", ...
    'ns_vote_fraction', NaN, 'bs_vote_fraction', NaN, 'amplitude_uv', NaN, ...
    'half_width_ms', NaN, 'trough_to_peak_ms', NaN, 'repolarization_ms', NaN);
if ~isnumeric(wave) || ~isreal(wave) || ~isvector(wave) || numel(wave) ~= 256
    result.status = "invalid_shape";
    result.status_reason = "Expected a real numeric vector of 256 samples";
    return
end
wave = double(wave(:).');
if any(~isfinite(wave))
    result.status = "nonfinite_waveform";
    result.status_reason = "Waveform contains nonfinite samples";
    return
end
[~, extremum] = max(abs(wave));
if wave(extremum) >= 0 || max(wave) >= abs(min(wave))
    result.status = "polarity_review";
    result.status_reason = "Dominant extremum is not uniquely negative; original waveform preserved";
    return
end
if extremum < 92 || extremum > 98
    result.status = "alignment_review";
    result.status_reason = "Dominant trough is outside samples 92-98; original alignment preserved";
    return
end
try
    metrics = eapWaveformMetrics(wave, 95, 100);
catch exception
    result.status = "feature_error";
    result.status_reason = string(exception.identifier) + ": " + string(exception.message);
    return
end
values = {metrics.extremAmp, metrics.widthHW, metrics.widthTP, metrics.repolTime};
fields = {'amplitude_uv', 'half_width_ms', 'trough_to_peak_ms', 'repolarization_ms'};
scalarValues = cellfun(@(value) isnumeric(value) && isreal(value) && isscalar(value), values);
for index = 1:4
    if scalarValues(index)
        result.(fields{index}) = values{index};
    end
end
if ~all(scalarValues)
    result.status = "invalid_features";
    result.status_reason = "Reference helper returned nonscalar or nonreal features";
    return
end
features = [values{:}];
if any(~isfinite(features)) || any(features <= 0)
    result.status = "invalid_features";
    result.status_reason = "Amplitude and all three durations must be finite and positive";
    return
end
% The reference helper substitutes sample 256 when no half-repolarization
% crossing exists. It returns that marker relative to sample 95, in ms.
repolarizationEnd = metrics.timeLines(4) * 100 + 95;
if repolarizationEnd >= 256 - 1e-9
    result.status = "incomplete_repolarization";
    result.status_reason = "Reference helper substituted the waveform endpoint for repolarization";
    return
end
try
    % Request only statistics: on an exact tie the reference implementation
    % leaves its SECOND output undefined, but returns median label 1.5 here.
    stats = predictClass(features);
    if ~isnumeric(stats) || numel(stats) ~= 3 || any(~isfinite(stats)) || ...
            any(stats(2:3) < 0) || any(stats(2:3) > 1) || abs(sum(stats(2:3)) - 1) > 1e-10
        error('faraut:InvalidVotes', 'Classifier returned invalid ensemble statistics');
    end
    result.ns_vote_fraction = stats(2);
    result.bs_vote_fraction = stats(3);
    if stats(1) == 1
        result.cell_type = "NS";
    elseif stats(1) == 2
        result.cell_type = "BS";
    elseif stats(1) == 1.5 && stats(2) == .5 && stats(3) == .5
        result.status = "vote_tie";
        result.status_reason = "Exactly 500 NS and 500 BS ensemble votes";
        return
    else
        error('faraut:InvalidLabel', 'Classifier returned an unknown label');
    end
    result.status = "classified";
catch exception
    result.status = "classification_error";
    result.status_reason = string(exception.identifier) + ": " + string(exception.message);
end
end
