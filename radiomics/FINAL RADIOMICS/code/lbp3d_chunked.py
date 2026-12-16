"""Run the PyRadiomics LBP3D calculation in voxel chunks to bound memory."""

import numpy as np
import SimpleITK as sitk
from scipy.ndimage import map_coordinates, spline_filter
from scipy.special import sph_harm
from scipy.stats import kurtosis
from trimesh.creation import icosphere


def get_lbp3d_chunked(input_image, input_mask, **settings):
    """Yield the same spherical harmonic maps using one spline prefilter."""
    label = settings.get('label', 1)
    levels = settings.get('lbp3DLevels', 2)
    radius = settings.get('lbp3DIcosphereRadius', 1)
    subdivision = settings.get('lbp3DIcosphereSubdivision', 1)
    vertices = np.asarray(icosphere(subdivision, radius).vertices)
    theta = np.arccos(vertices[:, 2] / radius)
    phi = np.arctan2(vertices[:, 1], vertices[:, 0])
    degrees = np.array([n for n in range(levels) for _ in range(-n, n + 1)])
    harmonics = np.column_stack([
        sph_harm(m, n, theta, phi)
        for n in range(levels)
        for m in range(-n, n + 1)
    ])
    per_degree = [degrees == n for n in range(levels)]

    image = sitk.GetArrayFromImage(input_image)
    mask = sitk.GetArrayViewFromImage(input_mask)
    voxels = np.column_stack(np.where(mask == label))
    coefficients = spline_filter(image, order=3, output=np.float64, mode='constant')
    maps = np.empty((levels + 1, len(voxels)), dtype=np.float64)
    for start in range(0, len(voxels), 32768):
        stop = start + 32768
        points = voxels[start:stop]
        coords = vertices[:, None, :] + points[None, :, :]
        samples = map_coordinates(coefficients, coords.T, order=3, output=image.dtype,
                                  mode='constant', cval=0.0, prefilter=False)
        maps[-1, start:stop] = kurtosis(samples, axis=1)
        binary = samples >= image[tuple(points.T)][:, None]
        projection = (binary[:, :, None] * harmonics[None, :, :]).sum(axis=1)
        for n, terms in enumerate(per_degree):
            components = projection[:, None, terms] * harmonics[None, :, terms]
            sphere = components.sum(axis=2)
            maps[n, start:stop] = np.sqrt((sphere ** 2).sum(axis=1)).real
    del coefficients, image

    roi = tuple(voxels.T)
    output = np.zeros(mask.shape, dtype=np.float64)
    for n, values in enumerate(maps):
        output[roi] = values
        result = sitk.GetImageFromArray(output)
        result.CopyInformation(input_image)
        name = f'lbp-3D-m{n + 1}' if n < levels else 'lbp-3D-k'
        yield result, name, settings
