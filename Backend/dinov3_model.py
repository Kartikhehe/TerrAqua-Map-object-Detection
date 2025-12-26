import os
import torch
import timm
import numpy as np
import rasterio
from rasterio.mask import mask
from rasterio.features import shapes
from shapely.geometry import shape, mapping
from shapely.ops import transform
import geopandas as gpd
from PIL import Image
from sklearn.cluster import KMeans
import leafmap
import pyproj
import cv2
try:
    from samgeo import SamGeo2
except ImportError:
    print("Warning: samgeo not installed. SAM2 features will not work.")
    SamGeo2 = None

class DinoV3Manager:
    def __init__(self, model_path, output_dir="output", device=None):
        self.output_dir = output_dir
        if not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir)
        
        self.device = device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Loading DINOv3 (ConvNeXt) from {model_path} to {self.device}...")
        
        # Load ConvNeXt Tiny
        try:
            self.model = timm.create_model('convnext_tiny', pretrained=False, num_classes=0) # num_classes=0 for features
            checkpoint = torch.load(model_path, map_location=self.device)
            
            # handle if checkpoint is a dict with 'model' or 'state_dict' key
            if 'model' in checkpoint:
                state_dict = checkpoint['model']
            elif 'state_dict' in checkpoint:
                state_dict = checkpoint['state_dict']
            else:
                state_dict = checkpoint
                
            # Remove prefixes if any
            new_state_dict = {}
            for k, v in state_dict.items():
                k = k.replace("module.", "").replace("backbone.", "")
                new_state_dict[k] = v
                
            self.model.load_state_dict(new_state_dict, strict=False)
            self.model.to(self.device)
            self.model.eval()
            print("DINOv3 Model loaded successfully.")
        except Exception as e:
            print(f"Error loading DINOv3 model: {e}")
            self.model = None # Handle gracefully if just using SAM2 logic or fail
            
        # Initialize SAM2
        print("Loading SAM2 model...")
        try:
            # automatic=False because we will provide prompt boxes from DINO
            self.sam2 = SamGeo2(model_id="sam2-hiera-tiny", automatic=False)
            print("SAM2 Model loaded successfully.")
        except Exception as e:
            print(f"Error loading SAM2: {e}")
            self.sam2 = None

    def download_image(self, bbox):
        """Downloads satellite image for the given bbox."""
        # bbox from leafmap/leaflet is usually [min_lon, min_lat, max_lon, max_lat]
        filename = "satellite.tif"
        output_path = os.path.join(self.output_dir, filename)
        
        print(f"Downloading image for bbox: {bbox}")
        leafmap.map_tiles_to_geotiff(
            output=output_path, 
            bbox=bbox, 
            zoom=19, # High res usually needed
            source="Satellite", 
            overwrite=True
        )
        
        # FORCE CRS (Critical Step)
        try:
             with rasterio.open(output_path, "r+") as src:
                 src.crs = "EPSG:3857"
        except Exception as e:
             print(f"Error forcing CRS: {e}")
             
        return output_path

    def crop_geotiff_with_geojson(self, tiff_path, geojson_geometry):
        """Crops the GeoTIFF using the polygon geometry."""
        from rasterio.warp import transform_geom
        
        with rasterio.open(tiff_path) as src:
            print(f"GeoTIFF Metadata: CRS={src.crs}, Bounds={src.bounds}")
            
            # Transform geometry to match raster CRS 
            # (Leaflet is 4326, Raster is 3857)
            try:
                geom_transformed = transform_geom(
                    "EPSG:4326",
                    src.crs,
                    geojson_geometry,
                    precision=6
                )
                print("Geometry transformed successfully (rasterio).")
                geom_shapely = shape(geom_transformed)
            except Exception as e:
                print(f"Error transforming geometry (rasterio): {e}")
                print("Attempting Fallback via PyProj...")
                try:
                    # Fallback: PyProj (handles PROJ linking issues better on Windows)
                    # src.crs is likely EPSG:3857
                    tgt_crs = src.crs
                    if not tgt_crs: tgt_crs = "EPSG:3857"
                    
                    # Convert to string for pyproj
                    if hasattr(tgt_crs, 'to_string'): tgt_crs_str = tgt_crs.to_string()
                    elif hasattr(tgt_crs, 'to_wkt'): tgt_crs_str = tgt_crs.to_wkt()
                    else: tgt_crs_str = str(tgt_crs)
                    
                    transformer = pyproj.Transformer.from_crs("EPSG:4326", tgt_crs_str, always_xy=True).transform
                    
                    base_shape = shape(geojson_geometry)
                    geom_shapely = transform(transformer, base_shape)
                    geom_transformed = mapping(geom_shapely)
                    print("Geometry transformed successfully (PyProj Fallback).")
                    
                except Exception as e2:
                    print(f"Fallback 1 (src.crs) failed: {e2}")
                    print("Attempting Fallback 2 (Hardcoded EPSG:3857)...")
                    try:
                        # Force Web Mercator
                        transformer = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True).transform
                        base_shape = shape(geojson_geometry)
                        geom_shapely = transform(transformer, base_shape)
                        geom_transformed = mapping(geom_shapely)
                        print("Geometry transformed successfully (Fallback 2: EPSG:3857).")
                    except Exception as e3:
                        print(f"CRITICAL: All fallbacks failed: {e3}")
                        # Last resort: just use raw
                        geom_transformed = geojson_geometry
                        geom_shapely = shape(geojson_geometry)
            
            try:
                out_image, out_transform = mask(src, [geom_transformed], crop=True)
                out_meta = src.meta.copy()
                
                out_meta.update({
                    "driver": "GTiff",
                    "height": out_image.shape[1],
                    "width": out_image.shape[2],
                    "transform": out_transform
                })
                
                return out_image, out_meta, out_transform
            except ValueError as ve:
                print(f"CRITICAL ERROR: Masking failed. Raster bounds: {src.bounds}, Geom bounds: {geom_shapely.bounds}")
                raise ve

    def find_objects(self, geojson):
        """
        Step 1: DINOv3 -> Find rough bounding boxes
        """
        print("STEP 1: Starting Find Objects (DINOv3)...")
        # 1. Extract Bbox & Download
        if "features" in geojson:
            geometry = geojson["features"][0]["geometry"]
        elif "geometry" in geojson:
            geometry = geojson["geometry"]
        else:
            geometry = geojson
            
        shapely_geom = shape(geometry)
        bounds = shapely_geom.bounds
        bbox = [bounds[0], bounds[1], bounds[2], bounds[3]]
        
        tiff_path = self.download_image(bbox)
        print(f"Image downloaded: {tiff_path}")
        
        # 2. Crop
        img_array, img_meta, transform_affine = self.crop_geotiff_with_geojson(tiff_path, geometry)
        
        # Save cropped for SAM later
        cropped_tif_path = os.path.join(self.output_dir, "cropped.tif")
        with rasterio.open(cropped_tif_path, "w", **img_meta) as dst:
            dst.write(img_array)
        print(f"Cropped image saved: {cropped_tif_path}")

        # 3. DINOv3 Features
        # - Convert to PIL
        c, h, w = img_array.shape
        if c >= 3:
            rgb = img_array[:3, :, :].transpose(1, 2, 0)
        else:
            rgb = np.stack([img_array[0]]*3, axis=-1)
            
        if rgb.max() > 0:
            rgb_uint8 = (rgb / rgb.max() * 255).astype(np.uint8)
        else:
            rgb_uint8 = rgb.astype(np.uint8)
        pil_image = Image.fromarray(rgb_uint8)
        
        print(f"DEBUG: Cropped Image Stats: min={rgb_uint8.min()}, max={rgb_uint8.max()}, mean={rgb_uint8.mean():.2f}")
        if rgb_uint8.max() == 0:
             print("WARNING: Cropped image is purely black!")

        print("Extracting features with DINOv3...")
        input_tensor = self._preprocess(pil_image).to(self.device).unsqueeze(0)
        
        with torch.no_grad():
            features = self.model.forward_features(input_tensor) # (1, C, Hf, Wf)
        
        print(f"DEBUG: Features shape: {features.shape}")
            
        # 4. Compute Saliency/Attention Map to find Objects
        # Global Average Pooling across channels or PCA? 
        # Simple L2 norm across channels often highlights foreground.
        feat = features.squeeze(0) # (C, Hf, Wf)
        activation_map = torch.norm(feat, dim=0).cpu().numpy() # (Hf, Wf)
        
        # Normalize activation map 0-255
        ac_min, ac_max = activation_map.min(), activation_map.max()
        activation_uint8 = ((activation_map - ac_min) / (ac_max - ac_min) * 255).astype(np.uint8)
        
        # Resize to original image size
        activation_high_res = cv2.resize(activation_uint8, (w, h), interpolation=cv2.INTER_LINEAR)
        print(f"DEBUG: Activation Map upscaled to {activation_high_res.shape}")
        
        # Thresholding (Otsu or fixed?)
        # Let's use Otsu
        _, thresh = cv2.threshold(activation_high_res, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # Find Contours (Potential Objects)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        print(f"Found {len(contours)} potential objects via DINOv3.")
        
        bboxes = []
        # Project back logic
        source_crs_raw = img_meta.get('crs')
        source_crs_str = "EPSG:3857"
        if source_crs_raw:
             if hasattr(source_crs_raw, 'to_wkt'):
                 source_crs_str = source_crs_raw.to_wkt()
             else:
                 source_crs_str = str(source_crs_raw)
                 
        try:
             project_back = pyproj.Transformer.from_crs(source_crs_str, "EPSG:4326", always_xy=True).transform
        except:
             project_back = None

        # Convert contours to BBoxes
        for cnt in contours:
            x, y, bw, bh = cv2.boundingRect(cnt)
            # Filter small noise
            if bw < 5 or bh < 5: continue
            
            # Create Polygon for bbox
            # (x, y), (x+bw, y), (x+bw, y+bh), (x, y+bh)
            # Apply affine transform to get projected coords
            # affine * (col, row) -> (x_proj, y_proj)
            
            # Helper to transform a point
            # Manual fallback 3857 -> 4326
            def manual_3857_to_wgs84(x, y):
                import math
                r = 6378137.0
                lon = math.degrees(x / r)
                lat = math.degrees(2 * math.atan(math.exp(y / r)) - math.pi / 2)
                return lon, lat

            def to_geo(c, r):
                x_p, y_p = transform_affine * (c, r)
                # If we have a working transformer, use it
                if project_back:
                    try:
                        res = project_back(x_p, y_p)
                        # Check for NaNs just in case
                        if not (math.isnan(res[0]) or math.isnan(res[1])):
                             return res
                    except:
                        pass
                
                # Fallback: Assume EPSG:3857 and do manual math
                # This handles the case where PROJ is broken but images are standard 3857
                return manual_3857_to_wgs84(x_p, y_p)
                 
            # Ensure math is imported
            import math
                
            p1 = to_geo(x, y)
            p2 = to_geo(x+bw, y)
            p3 = to_geo(x+bw, y+bh)
            p4 = to_geo(x, y+bh)
            
            geom_poly = {
                "type": "Polygon",
                "coordinates": [[
                    list(p1), list(p2), list(p3), list(p4), list(p1)
                ]]
            }
            
            bboxes.append({
                "type": "Feature",
                "properties": {"type": "bbox_proposal"},
                "geometry": geom_poly
            })
            
        feature_collection = {
            "type": "FeatureCollection",
            "features": bboxes
        }
        
        return feature_collection, cropped_tif_path

    def segment_objects(self, bboxes_geojson):
        """
        Step 2: SAM2 -> Segment using prompts
        """
        print("STEP 2: Starting Segmentation (SAM2)...")
        if not self.sam2:
            raise ValueError("SAM2 model not loaded.")
            
        cropped_tif = os.path.join(self.output_dir, "cropped.tif")
        if not os.path.exists(cropped_tif):
             raise ValueError("Cropped image not found. Run Find Objects first.")
             
        # Load image into SAM
        print(f"Setting image for SAM: {cropped_tif}")
        self.sam2.set_image(cropped_tif)
        
        # Extract boxes from geojson
        # SAM2 expects boxes in [x1, y1, x2, y2] format? 
        # AND it needs them in PIXELS relative to the image currently set.
        # But our bboxes_geojson is in Lat/Lon (EPSG:4326).
        # use samgeo's internal utils or handle projection?
        # SamGeo usually handles georeferenced files if set_image is used with a GeoTIFF.
        # Check samgeo docs/behavior. 
        # If we use `predict(boxes=...)`, `boxes` can be a list of lists.
        # If image is georeferenced, samgeo *might* accept geo-coords if we use `predict(boxes=..., crs=...)`?
        # Actually `samgeo.SamGeo` handles geojson inputs often.
        
        # Let's try passing the geojson features directly if available, or just convert back to pixels?
        # Easier: The user just wants the result. 
        # If I use `self.sam2.predict(dataset, boxes=...)`.
        # Taking a shortcut: "DINO finds where objects are" -> We found them.
        # Let's just let SAM2 run on the *entire* image or use the boxes.
        
        # "SAM produces precise masks"
        # Since we have the boxes from Step 1 in 4326... 
        # SamGeo has a `predict(boxes=...)` but getting pixel coords is annoying.
        # WAit! I saved `cropped.tif` which IS georeferenced.
        # I can just re-run the "Find objects" logic to get pixel boxes implicitly? No, that defeats the purpose of "buttons".
        
        # Re-read `cropped.tif` to get transform for LatLon -> Pixel
        with rasterio.open(cropped_tif) as src:
             transform_affine = src.transform
             crs = src.crs
             # We need ~transform_affine (inverse)
             inv_transform = ~transform_affine
             
             # Project 4326 -> Projected CRS (3857)
             # Then Projected -> Pixel
             
             # Setup reporjection 4326 -> 3857
             source_crs_str = "EPSG:3857"
             if crs:
                 if hasattr(crs, 'to_wkt'): source_crs_str = crs.to_wkt()
                 else: source_crs_str = str(crs)
                 
             try:
                 proj_to_local = pyproj.Transformer.from_crs("EPSG:4326", source_crs_str, always_xy=True).transform
             except Exception as e:
                 print(f"Error creating transformer with CRS {source_crs_str}: {e}. Fallback to EPSG:3857")
                 proj_to_local = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True).transform
             
             pixel_boxes = [] # [x1, y1, x2, y2]
             
             features = bboxes_geojson.get("features", [])
             print(f"Processing {len(features)} bounding boxes for SAM prompts...")
             
             # Manual fallback for WGS84 -> Web Mercator (EPSG:3857)
             def manual_wgs84_to_3857(lon, lat):
                 import math
                 r = 6378137.0
                 x = r * math.radians(lon)
                 # Limit lat to avoid tan(90) singularity
                 if lat > 89.9: lat = 89.9
                 if lat < -89.9: lat = -89.9
                 y = r * math.log(math.tan(math.pi / 4 + math.radians(lat) / 2))
                 return x, y

             for feat in features:
                 geom = feat["geometry"]
                 shapely_poly = shape(geom)
                 bounds = shapely_poly.bounds # minx, miny, maxx, maxy (Lon/Lat)
                 
                 # 1. To Projected
                 try:
                     minx_p, miny_p = proj_to_local(bounds[0], bounds[1])
                     maxx_p, maxy_p = proj_to_local(bounds[2], bounds[3])
                 except Exception as e:
                     print(f"Proj Error: {e}")
                     import math
                     minx_p, miny_p = float('nan'), float('nan')

                 # Check for PROJ failure (NaNs from broken env)
                 import math
                 if math.isnan(minx_p) or math.isnan(miny_p) or math.isinf(minx_p):
                     print(f"DEBUG: PROJ returned NaN for {bounds}. Using Manual Mercator Math.")
                     minx_p, miny_p = manual_wgs84_to_3857(bounds[0], bounds[1])
                     maxx_p, maxy_p = manual_wgs84_to_3857(bounds[2], bounds[3])

                 # 2. To Pixels
                 # affine: x_proj = a*col + b*row + c
                 # We simply map points
                 # inv_transform * (x_proj, y_proj) -> (col, row)
                 c1, r1 = inv_transform * (minx_p, miny_p)
                 c2, r2 = inv_transform * (maxx_p, maxy_p)
                 
                 # Bounds might be flipped in row due to Y-axis
                 # clamp to image dims
                 c1 = max(0, min(src.width, c1))
                 c2 = max(0, min(src.width, c2))
                 r1 = max(0, min(src.height, r1))
                 r2 = max(0, min(src.height, r2))
                 
                 x1, x2 = sorted([c1, c2])
                 y1, y2 = sorted([r1, r2])
                 
                 pixel_boxes.append([x1, y1, x2, y2])
                 
        # Debugging Prompts
        print(f"DEBUG: Pixel Boxes (first 3): {pixel_boxes[:3]}")
        
        output_mask_path = os.path.join(self.output_dir, "sam_masks.tif")

        if not pixel_boxes:
            print("No boxes provided/found. Running automatic segmentation.")
            self.sam2.generate(cropped_tif) # Automatic
            self.sam2.save_masks(output=output_mask_path)
        else:
            print(f"Running SAM2 predict with {len(pixel_boxes)} boxes...")
            # Capture output
            # SamGeo2.predict might return None and store results in self.sam2.masks depending on version
            ret = self.sam2.predict(boxes=pixel_boxes, point_coords=None, point_labels=None)
            
            if ret is not None:
                masks, scores, logits = ret
            else:
                # Fallback to internal state
                masks = getattr(self.sam2, 'masks', None)
                scores = getattr(self.sam2, 'scores', None)
                logits = getattr(self.sam2, 'logits', None)
                
                if masks is None:
                     raise ValueError("SAM2 predict failed to return masks.")
            
            # Manual saving for prompt-based masks
            try:
                with rasterio.open(cropped_tif) as src:
                    profile = src.profile
                    h, w = src.height, src.width
                    print(f"DEBUG: Image size: {w}x{h}")
                
                # Convert to numpy if tensor
                if hasattr(masks, 'cpu'): masks = masks.cpu().numpy()
                if hasattr(scores, 'cpu'): scores = scores.cpu().numpy()
                
                print(f"DEBUG: Masks shape: {masks.shape}, Max: {masks.max()}, Min: {masks.min()}")
                
                # Create composite mask (0=background, 1..N=objects)
                composite = np.zeros((h, w), dtype=np.uint8)
                
                # Check dim: (N, M, H, W) or (N, H, W)
                # SAM usually returns (N, 3, H, W) where 3 is multimask levels
                if masks.ndim == 4:
                    num_boxes = masks.shape[0]
                    for i in range(num_boxes):
                        # Pick best mask based on score
                        # scores is (N, 3)
                        best_idx = np.argmax(scores[i])
                        mask_bool = masks[i, best_idx] > 0
                        composite[mask_bool] = (i + 1)
                elif masks.ndim == 3:
                     # (N, H, W)
                     for i in range(masks.shape[0]):
                         mask_bool = masks[i] > 0
                         composite[mask_bool] = (i + 1)
                         
                print(f"DEBUG: Composite Mask Max Value: {composite.max()} (Should be > 0)")
                
                # Save
                profile.update(dtype=rasterio.uint8, count=1, nodata=0)
                with rasterio.open(output_mask_path, 'w', **profile) as dst:
                    dst.write(composite, 1)
                print(f"Masks saved manually to {output_mask_path} (Bypassed save_masks)")

            except Exception as e:
                print(f"Error processing/saving masks manually: {e}")
                if os.path.exists(output_mask_path): pass
                else: raise e

        # Custom Vectorization
        print("Vectorizing masks manually...")
        features_list = []
        try:
            with rasterio.open(output_mask_path) as src:
                # Setup reprojection
                source_crs = src.crs
                if not source_crs: source_crs = "EPSG:3857" # Fallback
                
                try:
                    if hasattr(source_crs, 'to_string'): src_crs_str = source_crs.to_string()
                    elif hasattr(source_crs, 'to_wkt'): src_crs_str = source_crs.to_wkt()
                    else: src_crs_str = str(source_crs)
                    
                    project_to_4326 = pyproj.Transformer.from_crs(src_crs_str, "EPSG:4326", always_xy=True).transform
                except Exception as e_proj:
                    print(f"Reprojection setup failed ({e_proj}), forcing EPSG:3857 -> 4326")
                    project_to_4326 = pyproj.Transformer.from_crs("EPSG:3857", "EPSG:4326", always_xy=True).transform

                for geom, val in shapes(src.read(1), mask=None, transform=src.transform):
                    if val == 0: continue
                    s_geom = shape(geom)
                    try:
                        s_geom_4326 = transform(project_to_4326, s_geom)
                    except Exception as e_trans:
                        print(f"Shape transform failed: {e_trans}")
                        s_geom_4326 = s_geom
                    
                    features_list.append({
                        "type": "Feature",
                        "properties": {"value": int(val)},
                        "geometry": mapping(s_geom_4326)
                    })
            print(f"DEBUG: Generated {len(features_list)} features from mask.")
                    
        except Exception as e:
            print(f"Error during manual vectorization: {e}")
            raise e
            
        geojson = {
            "type": "FeatureCollection",
            "features": features_list
        }
        
        return geojson, output_mask_path

    def process_image(self, geojson):
         # Legacy wrapper if needed, or simply run both
         feat, path = self.find_objects(geojson)
         return self.segment_objects(feat)

    def _preprocess(self, pil_img):
        import torchvision.transforms as T
        # Reverting to original simple transform (No Resize)
        # The user reported "Resize" caused bad performance.
        # DINOv3 (ConvNeXt) is fully convolutional and handles varying sizes.
        
        transform = T.Compose([
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        
        return transform(pil_img)

def args_to_json(gdf):
    import json
    return json.loads(gdf.to_json())

