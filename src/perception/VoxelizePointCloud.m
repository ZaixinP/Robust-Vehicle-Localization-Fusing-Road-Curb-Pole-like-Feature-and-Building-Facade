function [voxelGrid, gridConfig] = VoxelizePointCloud(frame, validIndices, cfg)
% ---------------------------------------------------------------------
% VoxelizePointCloud: Bin a subset of organized point cloud samples into a
% 3D voxel grid within a specified ROI, storing point indices per voxel.
%
% Input:
%   frame: struct with fields x, y, z sized [H x W] (numeric)
%   validIndices: [K x 1] linear indices into frame fields
%   cfg: struct with fields:
%       voxel_size: [1 x 3] numeric (meters) [dx dy dz]
%       roi_limits: [1 x 6] numeric [xMin xMax yMin yMax zMin zMax]
%
% Output:
%   voxelGrid: cell array sized [Nx x Ny x Nz], each cell contains
%       linear indices (subset of validIndices) that fall into the voxel
%   gridConfig: struct with fields:
%       dims: [1 x 3] grid dimensions
%       origin: [1 x 3] voxel grid origin [xMin yMin zMin]
%       voxelSize: [1 x 3] voxel sizes [dx dy dz]
% ---------------------------------------------------------------------
    voxelSize = double(cfg.voxel_size(:)');
    roi = double(cfg.roi_limits(:)');

    xMin = roi(1);
    xMax = roi(2);
    yMin = roi(3);
    yMax = roi(4);
    zMin = roi(5);
    zMax = roi(6);

    dims = ceil(([xMax - xMin, yMax - yMin, zMax - zMin] ./ voxelSize));
    dims = max(dims, 0);

    gridConfig.dims = dims;
    gridConfig.origin = [xMin, yMin, zMin];
    gridConfig.voxelSize = voxelSize;

    voxelGrid = cell(dims);
    if isempty(validIndices) || any(dims == 0)
        return;
    end

    xVals = double(frame.x(validIndices));
    yVals = double(frame.y(validIndices));
    zVals = double(frame.z(validIndices));

    finiteMask = isfinite(xVals) & isfinite(yVals) & isfinite(zVals);
    if ~all(finiteMask)
        xVals = xVals(finiteMask);
        yVals = yVals(finiteMask);
        zVals = zVals(finiteMask);
        validIndices = validIndices(finiteMask);
    end

    subX = floor((xVals - xMin) ./ voxelSize(1)) + 1;
    subY = floor((yVals - yMin) ./ voxelSize(2)) + 1;
    subZ = floor((zVals - zMin) ./ voxelSize(3)) + 1;

    inBounds = (xVals >= xMin) & (xVals < xMax) & ...
        (yVals >= yMin) & (yVals < yMax) & ...
        (zVals >= zMin) & (zVals < zMax);

    if ~all(inBounds)
        subX = subX(inBounds);
        subY = subY(inBounds);
        subZ = subZ(inBounds);
        validIndices = validIndices(inBounds);
    end

    if isempty(validIndices)
        return;
    end

    voxelGrid = accumarray([subX, subY, subZ], validIndices, dims, @(x) {x}, {});
end
