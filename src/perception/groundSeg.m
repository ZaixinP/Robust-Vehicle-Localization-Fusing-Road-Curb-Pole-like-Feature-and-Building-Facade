function onGroundIdx = groundSeg(frame, cfg)
    % ---------------------------------------------------------------------
    % groundSeg: Segment ground points in an organized LiDAR frame using
    % GP-INSAC with per-sector Gaussian Process fitting and inlier growth.
    %
    % Input:
    %   frame: struct with organized point cloud fields sized [H x W]
    %       x, y, z: [H x W] single (meters)
    %       range: [H x W] single (meters)
    %       (additional fields are ignored)
    %   cfg: struct from groundSegConfig with fields:
    %       rMax [single], colsPerSector [scalar], binSize [single],
    %       minRange [single], gpL [single], gpSigmaFSq [single],
    %       gpSigmaNSq [single], tModelThresh [single], tDataThresh [single],
    %       seedHeightThresholdBs [single], maxInsacIters [scalar],
    %       tgHeightThresh [single]
    %
    % Output:
    %   onGroundIdx: [N x 2] double matrix of 1-based [row, col] indices
    %       into the organized grid for points classified as ground
    % ---------------------------------------------------------------------
    rMax = cfg.rMax;
    minRange = cfg.minRange;

    gpL = cfg.gpL;
    gpSigmaFSq = cfg.gpSigmaFSq;
    gpSigmaNSq = cfg.gpSigmaNSq;

    tModelThresh = cfg.tModelThresh;
    tDataThresh = cfg.tDataThresh;
    seedHeightThresholdBs = cfg.seedHeightThresholdBs;
    maxInsacIters = cfg.maxInsacIters;

    tgHeightThresh = cfg.tgHeightThresh;

    hypGp = single([log(gpL); 0.5 * log(gpSigmaFSq)]);
    z = frame.z;
    rangeM = frame.range;

    [numRows, numCols] = size(rangeM);
    colsPerSector = cfg.colsPerSector;
    binSize = cfg.binSize;

    mSectors = floor(numCols / colsPerSector);
    if mSectors < 1
        onGroundIdx = zeros(0, 2);
        return;
    end

    colStart = (0:mSectors-1) * colsPerSector + 1;
    colEnd = colStart + colsPerSector - 1;

    nBins = ceil(rMax / binSize);
    maxBinId = single(nBins);

    onGroundMask = false(numRows, numCols);

    for sIdx1Based = 1:mSectors
        cols = colStart(sIdx1Based):colEnd(sIdx1Based);
        sectorRange = rangeM(:, cols);
        sectorZ = z(:, cols);

        validMask = (sectorRange > minRange) & (sectorRange < rMax);
        if ~any(validMask(:))
            continue;
        end

        rangeVals = sectorRange(validMask);
        zVals = sectorZ(validMask);

        binId = floor(rangeVals / binSize) + 1;
        binId = min(max(binId, single(1)), maxBinId);

        seedCandidates = [binId, zVals, rangeVals];
        seedCandidates = sortrows(seedCandidates, [1 2]);
        [~, firstIdx] = unique(seedCandidates(:, 1), "stable");
        seedCandidates = seedCandidates(firstIdx, :);

        if size(seedCandidates, 1) < 2
            continue;
        end

        [pgsOpCoords, sortOrder] = sort(seedCandidates(:, 3));
        pgsZCoords = seedCandidates(sortOrder, 2);

        if numel(pgsOpCoords) < 2
            continue;
        end

        initialSeedIndicesInPgs = find(pgsZCoords < seedHeightThresholdBs);
        if isempty(initialSeedIndicesInPgs)
            continue;
        end

        currentInliersIndicesInPgs = initialSeedIndicesInPgs;
        newlyAddedInliersIndicesInPgs = initialSeedIndicesInPgs;
        gpModelForSector = [];
        insacIterCount = 0;

        while ~isempty(newlyAddedInliersIndicesInPgs) && insacIterCount < maxInsacIters
            insacIterCount = insacIterCount + 1;

            xTrainGp = pgsOpCoords(currentInliersIndicesInPgs);
            zTrainGp = pgsZCoords(currentInliersIndicesInPgs);
            if numel(xTrainGp) < 2
                gpModelForSector = [];
                break;
            end

            kXX = localCovSEiso1D(xTrainGp, hypGp);
            kXXNoisy = kXX + gpSigmaNSq * eye(numel(xTrainGp), "like", kXX);

            jitterVal = single(1e-6) * max(diag(kXXNoisy));
            if jitterVal <= 0 || isnan(jitterVal)
                jitterVal = single(1e-6);
            end

            [lChol, pChol] = chol(kXXNoisy + eye(size(kXXNoisy), "like", kXXNoisy) * jitterVal, "lower");
            if pChol ~= 0
                gpModelForSector = [];
                break;
            end
            alphaGp = lChol' \ (lChol \ zTrainGp);

            allPgsIndicesLocal = (1:numel(pgsOpCoords))';
            testPointsIndicesInPgs = setdiff(allPgsIndicesLocal, currentInliersIndicesInPgs);

            if isempty(testPointsIndicesInPgs)
                newlyAddedInliersIndicesInPgs = [];
            else
                xTestGp = pgsOpCoords(testPointsIndicesInPgs);
                zTestActual = pgsZCoords(testPointsIndicesInPgs);

                kXstarX = localCovSEiso1D(xTestGp, xTrainGp, hypGp);
                fStarMeanPreds = kXstarX * alphaGp;

                vCholMatrix = lChol \ kXstarX';
                vFStarPredsDiag = gpSigmaFSq - sum(vCholMatrix.^2, 1)';
                vFStarPredsDiag = max(vFStarPredsDiag, single(1e-9));

                rule1Mask = vFStarPredsDiag < tModelThresh;
                normProximity = abs(zTestActual - fStarMeanPreds) ./ sqrt(vFStarPredsDiag + gpSigmaNSq);
                rule2Mask = normProximity < tDataThresh;

                combinedMask = rule1Mask & rule2Mask;
                newlyAddedInliersIndicesInPgs = testPointsIndicesInPgs(combinedMask);
                if ~isempty(newlyAddedInliersIndicesInPgs)
                    currentInliersIndicesInPgs = unique([currentInliersIndicesInPgs; newlyAddedInliersIndicesInPgs]);
                end
            end

            if ~isempty(currentInliersIndicesInPgs) && numel(currentInliersIndicesInPgs) >= 2
                xFinalTrainSector = pgsOpCoords(currentInliersIndicesInPgs);
                zFinalTrainSector = pgsZCoords(currentInliersIndicesInPgs);

                kXXFinalSector = localCovSEiso1D(xFinalTrainSector, hypGp);
                kXXNoisyFinalSector = kXXFinalSector + gpSigmaNSq * eye(numel(xFinalTrainSector), "like", kXXFinalSector);
                jitterFinal = single(1e-6) * max(diag(kXXNoisyFinalSector));
                if jitterFinal <= 0 || isnan(jitterFinal)
                    jitterFinal = single(1e-6);
                end

                [lFinalChol, pFinal] = chol(kXXNoisyFinalSector + eye(size(kXXNoisyFinalSector), "like", kXXNoisyFinalSector) * jitterFinal, "lower");
                if pFinal ~= 0
                    gpModelForSector = [];
                else
                    alphaFinalSector = lFinalChol' \ (lFinalChol \ zFinalTrainSector);

                    gpModelForSector.xTrain = xFinalTrainSector;
                    gpModelForSector.alpha = alphaFinalSector;
                    gpModelForSector.hyp = hypGp;
                end
            else
                gpModelForSector = [];
            end
        end

        if isempty(gpModelForSector) || ~isfield(gpModelForSector, "xTrain") || isempty(gpModelForSector.xTrain)
            continue;
        end

        groundMaskSector = false(size(sectorRange));
        kQueryTrain = localCovSEiso1D(rangeVals, gpModelForSector.xTrain, gpModelForSector.hyp);
        hgPredictedMeans = kQueryTrain * gpModelForSector.alpha;
        groundMaskSector(validMask) = abs(zVals - hgPredictedMeans) <= tgHeightThresh;
        onGroundMask(:, cols) = groundMaskSector;
    end

    [onGroundRows, onGroundCols] = find(onGroundMask);
    onGroundIdx = [onGroundRows, onGroundCols];
end

function kMatrix = localCovSEiso1D(xQuery, xDataOrHyp, hypParams)
    % ---------------------------------------------------------------------
    % localCovSEiso1D: Build a squared-exponential covariance matrix for 1D
    % GP inputs, supporting self-covariance and cross-covariance forms.
    %
    % Input:
    %   xQuery: [M x 1] or [1 x M] numeric query positions
    %   xDataOrHyp: if nargin==2, [2 x 1] hyperparameters
    %       [log(ell); log(sf)] where ell is length scale and sf is std dev
    %       if nargin==3, [N x 1] numeric data positions
    %   hypParams: (nargin==3 only) [2 x 1] hyperparameters [log(ell); log(sf)]
    %
    % Output:
    %   kMatrix: covariance matrix
    %       nargin==2: [M x M] covariance over xQuery
    %       nargin==3: [M x N] covariance between xQuery and xDataOrHyp
    % ---------------------------------------------------------------------
    if nargin == 2
        xPoints = xQuery(:);
        currentHyp = xDataOrHyp;
        ell = exp(currentHyp(1));
        sf2 = exp(2 * currentHyp(2));

        sqDistMatrix = (xPoints - xPoints').^2;
        kMatrix = sf2 * exp(-0.5 * (sqDistMatrix / (ell^2)));

    elseif nargin == 3
        currentHyp = hypParams;
        ell = exp(currentHyp(1));
        sf2 = exp(2 * currentHyp(2));
        xQ = xQuery(:);
        xD = xDataOrHyp(:);

        sqDistMatrix = (xQ - xD').^2;
        kMatrix = sf2 * exp(-0.5 * (sqDistMatrix / (ell^2)));
    end
end
