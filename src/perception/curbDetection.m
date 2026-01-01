function curbResult = curbDetection(frame, cfg)
% ---------------------------------------------------------------------
% curbDetection: Detect road curbs in an organized LiDAR frame by scanning
% outward from a center column using smoothness, rise, and angle cues.
%
% Input:
%   frame: struct with organized point cloud fields sized [H x W]
%       x, y, z: [H x W] numeric (meters)
%       range: [H x W] numeric (meters)
%       (additional fields are ignored)
%   cfg: struct from curbDetectionConfig with fields:
%       S_size [scalar], rise_from_min_thresh [scalar],
%       smoothness_diff_thresh [scalar], slope_angle_thresh [scalar],
%       start_row [scalar], ransac_dist [scalar], min_pts_fit [scalar],
%       max_search_points [scalar]
%
% Output:
%   curbResult: struct with fields:
%       left.indices: [N x 2] double 1-based [row, col] indices
%       left.coeffs: [1 x 3] double coefficients for y = ax^2 + bx + c
%       right.indices: [N x 2] double 1-based [row, col] indices
%       right.coeffs: [1 x 3] double coefficients for y = ax^2 + bx + c
% ---------------------------------------------------------------------
    [numRows, numCols] = size(frame.range);

    halfS = floor(double(cfg.S_size) / 2);
    if halfS < 1
        curbResult.left.indices = zeros(0, 2);
        curbResult.left.coeffs = [nan nan nan];
        curbResult.right.indices = zeros(0, 2);
        curbResult.right.coeffs = [nan nan nan];
        return;
    end

    anchorCol = min(max(1, 512), numCols);
    maxNumCols = min(numCols, 200);
    startRow = max(1, min(numRows, floor(double(cfg.start_row))));
    leftCandidates = zeros(numRows, 2);
    rightCandidates = zeros(numRows, 2);
    leftCount = 0;
    rightCount = 0;

    k = 3;
    centerOffset = ceil(halfS / 2) - 1;

    xAll = double(frame.x);
    yAll = double(frame.y);
    zAll = double(frame.z);
    rangeAll = double(frame.range);

    centXFwdAll = movmean(xAll, [0, k - 1], 2);
    centYFwdAll = movmean(yAll, [0, k - 1], 2);
    centZFwdAll = movmean(zAll, [0, k - 1], 2);
    centXBwdAll = movmean(xAll, [k - 1, 0], 2);
    centYBwdAll = movmean(yAll, [k - 1, 0], 2);
    centZBwdAll = movmean(zAll, [k - 1, 0], 2);

    sumXAll = movsum(xAll, [0, halfS - 1], 2);
    sumYAll = movsum(yAll, [0, halfS - 1], 2);
    sumZAll = movsum(zAll, [0, halfS - 1], 2);

    validStart = 1:(numCols - halfS + 1);
    centerIdx = validStart + centerOffset;
    centerX = xAll(:, centerIdx);
    centerY = yAll(:, centerIdx);
    centerZ = zAll(:, centerIdx);
    rangeCenter = rangeAll(:, centerIdx);

    diffX = double(halfS) * centerX - sumXAll(:, validStart);
    diffY = double(halfS) * centerY - sumYAll(:, validStart);
    diffZ = double(halfS) * centerZ - sumZAll(:, validStart);
    vecNorm = sqrt(diffX.^2 + diffY.^2 + diffZ.^2);
    denom = double(halfS) * rangeCenter;

    smoothAll = zeros(numRows, numCols);
    validDenom = denom > eps & isfinite(denom);
    smoothVals = zeros(size(vecNorm));
    smoothVals(validDenom) = vecNorm(validDenom) ./ denom(validDenom);
    smoothAll(:, validStart) = smoothVals;

    minZAll = movmin(zAll, [0, halfS - 1], 2);

    for r = startRow:numRows
        rowCentXFwd = centXFwdAll(r, :);
        rowCentYFwd = centYFwdAll(r, :);
        rowCentZFwd = centZFwdAll(r, :);
        rowCentXBwd = centXBwdAll(r, :);
        rowCentYBwd = centYBwdAll(r, :);
        rowCentZBwd = centZBwdAll(r, :);
        rowSmoothness = smoothAll(r, :);
        rowMinZ = minZAll(r, :);

        maxRightStart = min(numCols - (2 * halfS) + 1, anchorCol + maxNumCols);
        if anchorCol <= maxRightStart
            for col = anchorCol:maxRightStart
                outerStart = col + halfS;
                smIn = rowSmoothness(col);
                smOut = rowSmoothness(outerStart);
                diffSmooth = smOut - smIn;
                if diffSmooth <= cfg.smoothness_diff_thresh
                    continue;
                end

                endIdx = col + (2 * halfS) - k;
                zMin = rowMinZ(outerStart);
                zEnd = rowCentZFwd(endIdx);
                riseVal = zEnd - zMin;
                if riseVal <= cfg.rise_from_min_thresh
                    continue;
                end

                pStart = [rowCentXFwd(col), rowCentYFwd(col), rowCentZFwd(col)];
                pJoint = [rowCentXFwd(outerStart), rowCentYFwd(outerStart), rowCentZFwd(outerStart)];
                pEnd = [rowCentXFwd(endIdx), rowCentYFwd(endIdx), rowCentZFwd(endIdx)];

                vIn = pJoint - pStart;
                vOut = pEnd - pJoint;
                normIn = norm(vIn);
                normOut = norm(vOut);
                if normIn <= eps || normOut <= eps || any(~isfinite([vIn vOut]))
                    continue;
                end
                crossNorm = norm(cross(vIn, vOut));
                dotVal = dot(vIn, vOut);
                angleDiff = atan2(crossNorm, dotVal);
                if ~isfinite(angleDiff) || angleDiff <= cfg.slope_angle_thresh
                    continue;
                end

                if angleDiff > cfg.slope_angle_thresh
                    rightCount = rightCount + 1;
                    rightCandidates(rightCount, :) = [r, outerStart + centerOffset];
                    break;
                end
            end
        end

        minLeftStart = max(2 * halfS, anchorCol - maxNumCols);
        if anchorCol >= minLeftStart
            for col = anchorCol:-1:minLeftStart
                innerStart = col - halfS + 1;
                outerStart = col - (2 * halfS) + 1;
                smIn = rowSmoothness(innerStart);
                smOut = rowSmoothness(outerStart);
                diffSmooth = smOut - smIn;
                if diffSmooth <= cfg.smoothness_diff_thresh
                    continue;
                end

                zMin = rowMinZ(outerStart);
                zEnd = rowCentZFwd(outerStart);
                riseVal = zEnd - zMin;
                if riseVal <= cfg.rise_from_min_thresh
                    continue;
                end

                pStart = [rowCentXBwd(col), rowCentYBwd(col), rowCentZBwd(col)];
                jointIdx = col - halfS;
                pJoint = [rowCentXBwd(jointIdx), rowCentYBwd(jointIdx), rowCentZBwd(jointIdx)];
                pEnd = [rowCentXFwd(outerStart), rowCentYFwd(outerStart), rowCentZFwd(outerStart)];

                vIn = pJoint - pStart;
                vOut = pEnd - pJoint;
                normIn = norm(vIn);
                normOut = norm(vOut);
                if normIn <= eps || normOut <= eps || any(~isfinite([vIn vOut]))
                    continue;
                end
                crossNorm = norm(cross(vIn, vOut));
                dotVal = dot(vIn, vOut);
                angleDiff = atan2(crossNorm, dotVal);
                if ~isfinite(angleDiff) || angleDiff <= cfg.slope_angle_thresh
                    continue;
                end

                if angleDiff > cfg.slope_angle_thresh
                    leftCount = leftCount + 1;
                    leftCandidates(leftCount, :) = [r, outerStart + centerOffset];
                    break;
                end
            end
        end
    end

    leftIdx = leftCandidates(1:leftCount, :);
    rightIdx = rightCandidates(1:rightCount, :);
    leftCoeffs = localRansacQuadratic(frame, leftIdx, cfg);
    rightCoeffs = localRansacQuadratic(frame, rightIdx, cfg);

    curbResult.left.indices = leftIdx;
    curbResult.left.coeffs = leftCoeffs;
    curbResult.right.indices = rightIdx;
    curbResult.right.coeffs = rightCoeffs;
end

function coeffs = localRansacQuadratic(frame, indices, cfg)
% ---------------------------------------------------------------------
% localRansacQuadratic: Fit a quadratic curb model with RANSAC from indexed
% points in the organized grid and return coefficients or NaNs on failure.
%
% Input:
%   frame: struct with fields x, y sized [H x W] (numeric)
%   indices: [N x 2] double 1-based [row, col] indices into frame fields
%   cfg: struct with fields ransac_dist [scalar], min_pts_fit [scalar]
%
% Output:
%   coeffs: [1 x 3] double coefficients for y = ax^2 + bx + c,
%       or [nan nan nan] when a fit is not available
% ---------------------------------------------------------------------
    if isempty(indices)
        coeffs = [nan nan nan];
        return;
    end

    [numRows, numCols] = size(frame.x);
    linIdx = sub2ind([numRows, numCols], indices(:, 1), indices(:, 2));
    xVals = double(frame.x(linIdx));
    yVals = double(frame.y(linIdx));
    validMask = isfinite(xVals) & isfinite(yVals);
    xVals = xVals(validMask);
    yVals = yVals(validMask);

    if numel(xVals) < double(cfg.min_pts_fit)
        coeffs = [nan nan nan];
        return;
    end

    numPts = numel(xVals);
    if numPts < 3
        coeffs = [nan nan nan];
        return;
    end
    points = [xVals(:), yVals(:)];
    if exist("ransac", "file") ~= 2
        coeffs = [nan nan nan];
        return;
    end
    fitFcn = @(pts) localFitQuadratic(pts);
    distFcn = @(model, pts) abs(pts(:, 2) - (model(1) * pts(:, 1).^2 + model(2) * pts(:, 1) + model(3)));
    [model, inlierIdx] = ransac(points, fitFcn, distFcn, 3, double(cfg.ransac_dist));
    if isempty(model) || isempty(inlierIdx)
        coeffs = [nan nan nan];
        return;
    end
    if islogical(inlierIdx)
        inlierCount = sum(inlierIdx);
    else
        inlierCount = numel(inlierIdx);
    end
    if inlierCount < double(cfg.min_pts_fit)
        coeffs = [nan nan nan];
        return;
    end
    coeffs = model;
end

function coeffs = localFitQuadratic(pts)
% ---------------------------------------------------------------------
% localFitQuadratic: Solve a least-squares quadratic fit for y = ax^2 + bx + c
% from [x, y] point pairs.
%
% Input:
%   pts: [N x 2] numeric array with columns [x, y]
%
% Output:
%   coeffs: [3 x 1] double coefficients for y = ax^2 + bx + c
% ---------------------------------------------------------------------
    x = pts(:, 1);
    y = pts(:, 2);
    A = [x.^2, x, ones(size(x))];
    coeffs = A \ y;
end
