"""Convert class masks to polygons with explicit coordinate and area semantics."""

import json
from pathlib import Path
from typing import Dict, Optional

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio.features
import rasterio.transform
from pyproj import CRS
from shapely.geometry import shape


def mask_to_geodataframe(
    mask: np.ndarray,
    config: Dict,
    transform: Optional[rasterio.transform.Affine] = None,
    crs: Optional[str] = None,
) -> gpd.GeoDataFrame:
    """Polygonize a mask without inventing a geographic location.

    With no transform/CRS, coordinates are local metres estimated from the
    configured ground resolution. A supplied transform requires its real CRS.
    Areas are measured before simplification; geographic CRS areas use geodesy.
    The minimum region threshold is always measured in source pixels.
    """
    if mask.ndim != 2 or mask.size == 0 or not np.issubdtype(mask.dtype, np.integer):
        raise ValueError("Mask must be a non-empty 2D integer array")
    if (transform is None) != (crs is None):
        raise ValueError("Provide both a transform and its CRS, or neither")
    resolution = float(config["gis"]["default_resolution_m"])
    if not np.isfinite(resolution) or resolution <= 0:
        raise ValueError("Ground resolution must be positive and finite")
    source_crs = CRS.from_user_input(crs) if crs else None
    if transform is None:
        transform = rasterio.transform.from_origin(0, mask.shape[0] * resolution,
                                                   resolution, resolution)
    pixel_area = abs(transform.a * transform.e - transform.b * transform.d)
    if not np.isfinite(pixel_area) or pixel_area == 0:
        raise ValueError("Transform must have a finite, non-zero pixel area")
    geod = source_crs.get_geod() if source_crs and source_crs.is_geographic else None
    if source_crs and not source_crs.is_geographic and not source_crs.is_projected:
        raise ValueError("CRS must be geographic or projected")
    unit_factor = 1.0
    if source_crs and source_crs.is_projected:
        unit_factor = (source_crs.axis_info[0].unit_conversion_factor *
                       source_crs.axis_info[1].unit_conversion_factor)
    records = []
    for class_id in range(config["data"]["num_classes"]):
        binary = (mask == class_id).astype(np.uint8)
        for geometry, _ in rasterio.features.shapes(binary, mask=binary.astype(bool),
                                                   transform=transform):
            polygon = shape(geometry)
            area_px = polygon.area / pixel_area
            if area_px + 1e-6 < config["inference"]["min_polygon_area_px"]:
                continue
            area_m2 = (abs(geod.geometry_area_perimeter(polygon)[0]) if geod
                       else polygon.area * unit_factor)
            simplified = polygon.simplify(config["gis"]["simplify_tolerance"],
                                          preserve_topology=True)
            if not simplified.is_empty:
                records.append({"class_id": class_id,
                                "class_name": config["class_names"][class_id],
                                "area_m2": round(area_m2, 2),
                                "geometry": simplified})
    return gpd.GeoDataFrame(records, columns=["class_id", "class_name", "area_m2", "geometry"],
                            geometry="geometry", crs=source_crs)


def mask_to_geojson(mask, config, transform=None, crs=None) -> str:
    """Return WGS84 GeoJSON for located rasters, or explicitly local coordinates.

    Local exports have no CRS and include a coordinate_space foreign member;
    they must not be placed on a world map as longitude/latitude.
    """
    gdf = mask_to_geodataframe(mask, config, transform, crs)
    if gdf.crs is not None:
        gdf = gdf.to_crs("EPSG:4326")
    collection = json.loads(gdf.to_json())
    if crs is None:
        collection["coordinate_space"] = "local_meters"
        collection["resolution_m"] = config["gis"]["default_resolution_m"]
        collection["area_is_estimated"] = True
    return json.dumps(collection)


def export_geojson(gdf: gpd.GeoDataFrame, output_path: Path) -> None:
    """Export located data in WGS84 or label unlocated data as local metres."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    export = gdf.to_crs("EPSG:4326") if gdf.crs is not None else gdf
    collection = json.loads(export.to_json())
    if gdf.crs is None:
        collection["coordinate_space"] = "local_meters"
        collection["area_is_estimated"] = True
    output_path.write_text(json.dumps(collection), encoding="utf-8")


def export_shapefile(gdf: gpd.GeoDataFrame, output_path: Path) -> None:
    """Export a Shapefile, preserving the source coordinate system."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rename = {column: column[:10] for column in gdf.columns if column != "geometry"}
    gdf.rename(columns=rename).to_file(str(output_path), driver="ESRI Shapefile")


def compute_area_stats(gdf: gpd.GeoDataFrame) -> pd.DataFrame:
    """Aggregate measured polygon areas by class."""
    if gdf.empty or "class_name" not in gdf.columns:
        return pd.DataFrame(columns=["class_name", "total_area_m2", "polygon_count", "pct_of_total"])
    stats = gdf.groupby("class_name").agg(total_area_m2=("area_m2", "sum"),
                                          polygon_count=("area_m2", "count")).reset_index()
    total = stats["total_area_m2"].sum()
    stats["pct_of_total"] = (stats["total_area_m2"] / total * 100).round(2) if total else 0.0
    return stats
