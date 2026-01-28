import numpy as np
from typing import Sequence, Union, List, Tuple

import math
from dataclasses import dataclass



def default_comp_test(ps, step=0.02, n_points_hiD=5000):
    D = len(ps.elements)
    if D <= 3:
        return ps.simplex_grid(D, step)
    return ps.simplex_random(D, n_points=n_points_hiD)


def _as_idx(arr: Union[Sequence[int], np.ndarray]) -> np.ndarray:
    return np.asarray(arr, dtype=int).ravel()


@dataclass(frozen=True)
class TileInfo:
    # Unclipped tile bounds (useful for indexing)
    x0: float
    y0: float
    x1: float
    y1: float

    # Clipped bounds (intersection with field)
    ix0: float
    iy0: float
    ix1: float
    iy1: float

    # What you asked for
    cx: float
    cy: float
    area: float


def tile_field_from_first_center(
    field: Tuple[float, float, float, float],
    first_center: Tuple[float, float],
    half_size: float,
    *,
    tol: float = 1e-12,
):
    """
    Parameters
    ----------
    field : (xmin, ymin, xmax, ymax)
    first_center : (cx0, cy0)
        Center of the reference (existing) region
    half_size : float
        Half-size of square region (tile side = 2 * half_size)

    Returns
    -------
    centers : (N, 2) np.ndarray
        Centers of clipped regions
    areas : (N,) np.ndarray
        Areas of clipped regions
    mask : (N,) np.ndarray of bool
        True only for the region corresponding to first_center
    """
    xmin, ymin, xmax, ymax = field
    cx0, cy0 = first_center
    h = float(half_size)
    if h <= 0:
        raise ValueError("half_size must be > 0")
    s = 2.0 * h

    # Reference tile bounds
    fx0 = cx0 - h
    fy0 = cy0 - h

    # Grid anchor (align grid so reference tile is exact)
    ax = fx0 - math.floor((fx0 - xmin) / s) * s
    ay = fy0 - math.floor((fy0 - ymin) / s) * s

    # Tile index ranges covering the field
    i_min = math.floor((xmin - ax) / s)
    i_max = math.ceil((xmax - ax) / s) - 1
    j_min = math.floor((ymin - ay) / s)
    j_max = math.ceil((ymax - ay) / s) - 1

    # Reference tile indices (exact by construction)
    i_ref = round((fx0 - ax) / s)
    j_ref = round((fy0 - ay) / s)

    centers = []
    areas = []
    mask = []

    for i in range(i_min, i_max + 1):
        x0 = ax + i * s
        x1 = x0 + s
        for j in range(j_min, j_max + 1):
            y0 = ay + j * s
            y1 = y0 + s

            # Clip to field
            ix0 = max(x0, xmin)
            iy0 = max(y0, ymin)
            ix1 = min(x1, xmax)
            iy1 = min(y1, ymax)

            w = ix1 - ix0
            h_clip = iy1 - iy0
            if w <= tol or h_clip <= tol:
                continue

            area = w * h_clip
            cx = 0.5 * (ix0 + ix1)
            cy = 0.5 * (iy0 + iy1)

            centers.append((cx, cy))
            areas.append(area)
            mask.append((i == i_ref) and (j == j_ref))

    centers = np.asarray(centers, dtype=float)
    areas = np.asarray(areas, dtype=float)
    mask = np.asarray(mask, dtype=bool)

    if not mask.any():
        raise RuntimeError(
            "Reference tile does not intersect the field "
            "and is not present in the output."
        )

    return centers, areas, mask



import h5py
import numpy as np
import json

def save_dict_to_hdf5(file_path, data_dict):
    with h5py.File(file_path, 'w') as f:
        _recursively_save(f, data_dict)

def _recursively_save(group, data):
    if isinstance(data, dict):
        for key, value in data.items():
            subgroup = group.create_group(str(key))
            _recursively_save(subgroup, value)

    elif isinstance(data, list):
        # Turn list into group with numerical keys
        for i, item in enumerate(data):
            subgroup = group.create_group(str(i))
            _recursively_save(subgroup, item)

    elif isinstance(data, np.ndarray):
        if data.dtype == object:
            # convert each element to string (json)
            data_as_str = np.array([json.dumps(x) for x in data], dtype='S256')
            group.create_dataset('value', data=data_as_str)
        else:
            group.create_dataset('value', data=data)

    elif isinstance(data, (int, float, np.int_, np.float64)):
        group.create_dataset('value', data=data)

    elif data is None:
        group.attrs['value'] = 'None'

    else:
        # Fallback: convert unknown object to JSON string
        group.create_dataset('value', data=json.dumps(data))


def load_hdf5_to_dict(file_path):
    with h5py.File(file_path, "r") as f:
        return _load_item(f)



def _load_item(obj):
    """
    Load any HDF5 object (Group or Dataset) and reconstruct Python object.
    """
    # ---------------------------------------------------------
    # CASE 1 — HDF5 GROUP  (recursive dict or list)
    # ---------------------------------------------------------
    if isinstance(obj, h5py.Group):
        keys = list(obj.keys())

        # Empty group → return None or empty dict
        if len(keys) == 0 and "value" not in obj.attrs:
            return {}

        # Detect list: all keys are integers
        if all(k.isdigit() for k in keys):
            lst = []
            for k in sorted(keys, key=lambda x: int(x)):
                lst.append(_load_item(obj[k]))
            return lst

        # Regular dictionary
        out = {}
        for k in keys:
            out[k] = _load_item(obj[k])

        # Special case: group representing None
        if "value" in obj.attrs and obj.attrs["value"] == "None":
            return None

        return out

    # ---------------------------------------------------------
    # CASE 2 — HDF5 DATASET  (arrays / scalars / strings)
    # ---------------------------------------------------------
    elif isinstance(obj, h5py.Dataset):
        data = obj[()]

        # Scalar
        if np.isscalar(data):
            return data

        # Byte strings → JSON or text
        if isinstance(data, (bytes, np.bytes_)):
            try:
                return json.loads(data.decode())
            except:
                return data.decode()

        # Array of byte strings
        if data.dtype.kind == "S":
            try:
                return [json.loads(x.decode()) for x in data]
            except:
                return [x.decode() for x in data]

        # Normal numpy array
        return data

    # ---------------------------------------------------------
    # CASE 3 — Attributes marking None
    # ---------------------------------------------------------
    else:
        raise ValueError("Unknown HDF5 object type:", obj)


def get_arr(runs, key):
    """
    Extract numpy array from runs[key], automatically handling nested {'value': array}.
    """
    val = runs[key]
    if isinstance(val, dict) and "value" in val:
        return np.asarray(val["value"])
    return np.asarray(val)