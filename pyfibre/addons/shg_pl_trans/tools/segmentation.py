import numpy as np
from scipy.ndimage import binary_dilation, binary_closing
from skimage.exposure import equalize_adapthist, rescale_intensity
from skimage.filters import threshold_mean
from skimage.morphology import remove_small_holes
from skimage.transform import resize

from pyfibre.model.objects.segments import FibreSegment, CellSegment
from pyfibre.model.tools.convertors import binary_to_segments
from pyfibre.model.tools.segmentation import (
    create_fibre_filter, rgb_segmentation)
from pyfibre.model.tools.utilities import mean_binary, region_swap

from .shg_pl_trans_kmeans_filter import SHGPLTransKmeansFilter


def fibre_cell_region_swap(multi_image, fibre_mask, cell_mask):
    """Obtain segments from masks and swap over any incorrectly
    assigned segments"""

    region_swap(
        [cell_mask, fibre_mask],
        [multi_image.pl_image, multi_image.shg_image],
        [250, 150], [0.01, 0.1])

    fibre_mask = remove_small_holes(fibre_mask)
    cell_mask = remove_small_holes(cell_mask)

    return fibre_mask, cell_mask


def shg_segmentation(
        multi_image, fibre_networks,
        min_fibre_size=100, min_cell_size=200,
        min_fibre_frac=100, min_cell_frac=0.001,
        **kwargs):

    fibre_filter = create_fibre_filter(
        fibre_networks, multi_image.shape)

    fibre_binary = np.where(fibre_filter > 0.1, 0, 1)
    cell_binary = np.where(fibre_binary, 0, 1)

    # Create a new set of segments for each fibre region
    fibre_segments = binary_to_segments(
        fibre_binary, FibreSegment,
        intensity_image=multi_image.shg_image,
        min_size=min_fibre_size,
        min_frac=min_fibre_frac)

    # Create a new set of segments for each cell region
    cell_segments = binary_to_segments(
        cell_binary, CellSegment,
        intensity_image=multi_image.shg_image,
        min_size=min_cell_size,
        min_frac=min_cell_frac)

    return fibre_segments, cell_segments


def shg_pl_trans_segmentation(
        multi_image, fibre_networks,
        min_fibre_size=100, min_cell_size=200,
        min_fibre_frac=100, min_cell_frac=0.1,
        scale=1.0, debug=None, **kwargs):
    """If `debug` is a dict, it is populated with the intermediate
    images of the segmentation workflow (used for illustration)."""

    norm_stack = [
        rescale_intensity(image)
        for image in multi_image.preprocess_images()
    ]

    # Create an image stack for the rgb_segmentation from SHG and PL
    # images
    fibre_filter = create_fibre_filter(
        fibre_networks, multi_image.shape)

    original_binary = np.where(
        fibre_filter >= threshold_mean(fibre_filter),
        1, 0
    )

    # Create composite RGB image from SHG, PL and transmission
    stack = (norm_stack[0],
             np.sqrt(norm_stack[1] * norm_stack[2]),
             equalize_adapthist(norm_stack[2]))

    # Segment the PL image using k-means clustering
    kmeans_filter = SHGPLTransKmeansFilter()
    fibre_mask, cell_mask = rgb_segmentation(
        stack, kmeans_filter, scale=scale)

    if debug is not None:
        debug['fibre_filter'] = fibre_filter
        debug['graph_binary'] = original_binary.copy()
        debug['rgb_stack'] = np.stack(stack, axis=-1)
        kdebug = dict(kmeans_filter.debug)
        # Trazer as imagens do K-means de volta ao tamanho original
        # (order=0 -> vizinho mais próximo, preserva rótulos)
        for key in ['labels', 'raw_cell_mask', 'clean_cell_mask']:
            if key in kdebug:
                kdebug[key] = resize(
                    kdebug[key], multi_image.shape, order=0,
                    preserve_range=True, anti_aliasing=False
                ).astype(kdebug[key].dtype)
        debug['kmeans'] = kdebug
        debug['pre_swap_fibre'] = fibre_mask.copy()
        debug['pre_swap_cell'] = cell_mask.copy()

    # Swap over any pixel areas that may have been wrongly assigned
    fibre_mask, cell_mask = fibre_cell_region_swap(
        multi_image, fibre_mask, cell_mask)

    if debug is not None:
        debug['post_swap_fibre'] = fibre_mask.copy()
        debug['post_swap_cell'] = cell_mask.copy()

    # Create a binary for the fibrous regions based on information
    # obtained from the rgb segmentation
    fibre_mask = binary_dilation(fibre_mask, iterations=2)
    fibre_mask = binary_closing(fibre_mask)
    new_binary = fibre_mask.astype(int)

    # Generate a filter for the SHG image that combines information
    # from both FIRE and k-means algorithms
    fibre_binary = mean_binary(
        np.array([original_binary, new_binary]),
        norm_stack[0],
        min_intensity=0.10)
    cell_binary = np.where(fibre_binary, 0, 1)

    if debug is not None:
        debug['post_morph_fibre'] = new_binary.copy()
        debug['final_fibre'] = np.array(fibre_binary).copy()
        debug['final_cell'] = np.array(cell_binary).copy()
        debug['shg_image'] = norm_stack[0]
        debug['pl_image'] = norm_stack[1]

    # Create a new set of segments for each fibre region
    fibre_segments = binary_to_segments(
        fibre_binary, FibreSegment,
        intensity_image=multi_image.shg_image,
        min_size=min_fibre_size,
        min_frac=min_fibre_frac)

    # Create a new set of segments for each cell region
    cell_segments = binary_to_segments(
        cell_binary, CellSegment,
        intensity_image=multi_image.pl_image,
        min_size=min_cell_size,
        min_frac=min_cell_frac)

    return fibre_segments, cell_segments
