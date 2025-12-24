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

class DinoV3Manager:
    def __init__(self, model_path, output_dir="output", device=None):
        self.output_dir = output_dir
        if not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir)
        
        self.device = device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Loading model from {model_path} to {self.device}...")
        
        # Load ConvNeXt Tiny
        # We use timm to create the architecture. 
        # Note: If the user's pth is a full model dump, we might need torch.load directly. 
        # Assuming state_dict or similar compatible with timm's convnext_tiny.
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
                
            # Remove prefixes if any (common in DINO checkpoints, e.g. "student.", "backbone.")
            new_state_dict = {}
            for k, v in state_dict.items():
                k = k.replace("module.", "").replace("backbone.", "")
                new_state_dict[k] = v
                
            self.model.load_state_dict(new_state_dict, strict=False)
            self.model.to(self.device)
            self.model.eval()
            print("Model loaded successfully.")
        except Exception as e:
            print(f"Error loading model: {e}")
            raise e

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
                print("Geometry transformed successfully.")
                geom_shapely = shape(geom_transformed)
                print(f"Geometry Bounds: {geom_shapely.bounds}")
            except Exception as e:
                print(f"Error transforming geometry: {e}")
                # Fallback: assume geometry is already correct or try raw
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

    def process_image(self, geojson):
        """
        Full pipeline: 
        1. Extract Bbox from GeoJSON
        2. Download Image
        3. Crop
        4. DINOv3 Features
        5. KMeans Mask
        6. Vectorize -> GeoJSON
        """
        
        # 1. Extract Bbox
        # GeoJSON is expected to be a Feature or Geometry
        if "features" in geojson:
            # Assume single feature for now
            geometry = geojson["features"][0]["geometry"]
        elif "geometry" in geojson:
            geometry = geojson["geometry"]
        else:
            geometry = geojson # Assume raw geometry dict
            
        shapely_geom = shape(geometry)
        bounds = shapely_geom.bounds # minx, miny, maxx, maxy
        bbox = [bounds[0], bounds[1], bounds[2], bounds[3]]
        
        # 2. Download
        tiff_path = self.download_image(bbox)
        
        # 3. Crop
        img_array, img_meta, transform_affine = self.crop_geotiff_with_geojson(tiff_path, geometry)
        
        # Helper: Save cropped TIF for debugging/viewing?
        cropped_tif_path = os.path.join(self.output_dir, "cropped.tif")
        with rasterio.open(cropped_tif_path, "w", **img_meta) as dst:
            dst.write(img_array)
            
        # Helper: Convert to PNG for model (RGB)
        # img_array is (C, H, W). We need (H, W, C) RGB
        # If 4 channels (RGBA), take first 3
        c, h, w = img_array.shape
        if c >= 3:
            rgb = img_array[:3, :, :].transpose(1, 2, 0)
        else:
            # Handle grayscale?
            rgb = np.stack([img_array[0]]*3, axis=-1)
            
        # Normalize to 0-255 if not already
        if rgb.max() > 0:
            rgb_uint8 = (rgb / rgb.max() * 255).astype(np.uint8)
        else:
            rgb_uint8 = rgb.astype(np.uint8)
            
        pil_image = Image.fromarray(rgb_uint8)
        # pil_image.save(os.path.join(self.output_dir, "input_crop.png"))
        
        # 4. DINOv3 Features
        # Preprocess
        input_tensor = self._preprocess(pil_image).to(self.device).unsqueeze(0)
        
        with torch.no_grad():
            features = self.model.forward_features(input_tensor) 
            # ConvNeXt features: (B, C, H, W)
            # We want per-pixel features for segmentation.
            # Upsample features to match original image size?
            # Or run KMeans on low-res and upsample mask?
            # Usually better to upsample features or downsample image.
            # Let's upsample features to image size
            
        feat = features # (1, C, Hf, Wf)
        
        # OPTIMIZATION: Do NOT upsample features. 
        # Perform KMeans on low-res features, then upsample the mask.
        # This saves ~50GB+ RAM for large images.
        
        B, C, Hf, Wf = feat.shape
        feat_flat = feat.squeeze(0).permute(1, 2, 0).reshape(-1, C).cpu().numpy()
        
        # 5. KMeans Mask
        # Simple 2-cluster: Object vs Background
        kmeans = KMeans(n_clusters=2, n_init=3)
        labels = kmeans.fit_predict(feat_flat)
        mask_low_res = labels.reshape(Hf, Wf).astype(np.uint8)
        
        # Upsample the mask to original image size (h, w) using Nearest Neighbor
        # We use PIL or cv2 for this, or torch.
        # Using rasterio/numpy approach:
        import cv2
        # cv2.resize expects (width, height)
        mask = cv2.resize(mask_low_res, (w, h), interpolation=cv2.INTER_NEAREST)
        
        # Heuristic: Which cluster is the object?
        # Usually object is central or distinct. 
        # Without prompts, it's arbitrary. We return the mask as is.
        # Maybe return both? Or just 1 where label==1
        
        # Post-process: Remove background (0) if user wants specific object?
        # Let's assume cluster 1 is object for now.
        
        # 6. Vectorize -> GeoJSON
        # We need to project back to EPSG:4326 for Leaflet
        
        # mask is in pixel coords of the cropped geotiff.
        # transform_affine maps pixels to projected CRS (e.g. 3857)
        
        results = []
        # mask needs to be uint8
        # Prepare source CRS for reproduction back to 4326
        source_crs_raw = img_meta.get('crs')
        source_crs_str = "EPSG:3857" # Default fallback
        if source_crs_raw:
             if hasattr(source_crs_raw, 'to_wkt'):
                 source_crs_str = source_crs_raw.to_wkt()
             else:
                 source_crs_str = str(source_crs_raw)

        # Setup transformer once if possible to avoid overhead in loop
        try:
             project_back = pyproj.Transformer.from_crs(source_crs_str, "EPSG:4326", always_xy=True).transform
        except Exception as e:
             print(f"Reprojection setup failed: {e}. Outputting using raw coordinates.")
             project_back = None

        for geom, val in shapes(mask, mask=(mask > 0), transform=transform_affine):
             # geom is in projected CRS
             # Reproject to 4326
             
             if project_back:
                 try:
                     geom_4326 = transform(project_back, shape(geom))
                 except Exception as e:
                     # fallback
                     geom_4326 = shape(geom)
             else:
                 geom_4326 = shape(geom)
                 
             results.append({
                 "type": "Feature",
                 "properties": {"value": int(val)},
                 "geometry": mapping(geom_4326)
             })
             
        feature_collection = {
            "type": "FeatureCollection",
            "features": results
        }
        
        return feature_collection, cropped_tif_path

    def _preprocess(self, pil_img):
        import torchvision.transforms as T
        transform = T.Compose([
            T.Resize((224, 224)), # Or keep original size? DINO/ConvNeXt is fully convolutional usually.
                                  # But resizing changes scale. 
                                  # Let's Resize to a multiple of 32 or keep original?
                                  # If we want detailed mask, keeping resolution is better.
                                  # But standard models trained on 224.
            # Let's try keeping resolution but ensuring div by 32
            # T.Resize((pil_img.height // 32 * 32, pil_img.width // 32 * 32)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        
        # If we resize, the mask will be small. 
        # I'll stick to input size if memory allows. 
        # But for 'convnext_tiny', 224 is standard. 
        # Let's just transform to tensor and normalize. 
        # The model should handle varying sizes.
        
        transform_simple = T.Compose([
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        
        return transform_simple(pil_img)

