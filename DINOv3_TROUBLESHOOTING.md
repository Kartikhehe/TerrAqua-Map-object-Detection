# DINOv3 Integration & Troubleshooting Log

This document summarizes the steps taken to replace SAM2 with DINOv3 for the Object Detection Platform, the issues encountered, and the specific fixes implemented.

## 1. Initial Implementation (Switching Models)
**Goal:** Replace the purely cloud-based or failing SAM2 implementation with a local DINOv3 + KMeans approach.

*   **Backend (`dinov3_model.py`):** Created a new manager class `DinoV3Manager`.
    *   **Pipeline:** Download Satellite Image -> Crop ROI -> DINOv3 Feature Extraction -> KMeans Clustering (2 clusters) -> Vectorize to GeoJSON.
    *   **Model:** Uses `convnext_tiny` architecture via `timm` with custom checkpoint loading.
*   **Backend (`app.py`):** Updated endpoints to use `DinoV3Manager` and a new `/process` route accepting GeoJSON.
*   **Frontend (`MapApp.jsx`):** Updated tile drawing logic to send the drawn shape's GeoJSON directly to the backend and render the returned mask.

## 2. Dependency Management
**Issue:** `ModuleNotFoundError` for several packages during runtime.
**Fixes:**
*   Installed core ML/Geo libraries: `rasterio`, `shapely`, `geopandas`, `scikit-learn`, `pillow`, `timm`.
*   Fixed specific missing modules: `flask-cors` and `leafmap` were installed after environment checks.

## 3. Network & connection Errors
**Issue:** `[Errno 11001] getaddrinfo failed` during image download.
**Root Cause:** The requested Region of Interest (ROI) was too large, resulting in 800+ tile requests, which triggered network timeouts or rate limits.
**Solution:**
*   **User Action:** Recommended drawing smaller polygons (e.g., specific fields or city blocks) to keep tile counts manageable (< 50).

## 4. Coordinate Reference System (CRS) Issues
**Issue:** `pyproj.exceptions.ProjError: Error creating Transformer from CRS.`
**Root Cause:** Incompatibility between `rasterio`'s CRS object format and `pyproj`'s expectation for string/int inputs, exacerbated by some TIFs (from Leafmap) potentially lacking explicit CRS metadata or using non-standard WKT.

**Attempts & Fixes:**
*   *Attempt 1 (Partial):* Manually converted CRS objects to WKT strings. Added a default fallback to `EPSG:3857` (Web Mercator) if the TIF metadata was empty.
*   *Attempt 2 (Final Fix):* Completely removed manual `pyproj` transformer creation in favor of `rasterio.warp.transform_geom`.
    *   **Why:** `rasterio.warp` is built-in, handles CRS objects natively, and matches the internal logic used by `rasterio.mask`, eliminating the friction between different library versions.

## 5. Geometry Overlap Errors
**Issue:** `ValueError: Input shapes do not overlap raster.`
**Root Cause:** Even after attempting projection, the polygon (Lat/Lon) was not strictly aligning with the downloaded image's bounds (Web Mercator meters) due to the previous projection failures.
**Fix:**
*   The switch to `rasterio.warp.transform_geom` ensured mathematically correct transformations.
*   Added **Debug Logging**:
    *   Prints GeoTIFF Metadata (CRS, Bounds).
    *   Prints Transformed Geometry Bounds.
    *   This confirms visually whether the coordinates are in the same system (e.g., Lat/Lon vs. Meters).

## Summary of Current State
*   **Backend:** Running with robust CRS handling.
*   **Model:** DINOv3 loaded on CPU (or CUDA if available).
*   **Workflow:** Frontend sends GeoJSON -> Backend aligns & crops image -> returns Segmentation result.
