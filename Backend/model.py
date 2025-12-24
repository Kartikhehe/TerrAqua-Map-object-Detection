import os
import leafmap
from samgeo import SamGeo2

class SAMGeoManager:
    def __init__(self, output_dir="output"):
        self.output_dir = output_dir
        if not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir)
        
        # Initialize SAM class (lazy loading or on init)
        # Using the model_id from the user request
        self.sam2 = SamGeo2(model_id="sam2-hiera-large", automatic=True)
        self.current_image = None
        self.current_bbox = None

    def set_bbox(self, bbox):
        self.current_bbox = bbox
        return bbox

    def _convert_to_png(self, input_path):
        """Converts TIF to PNG for text/web display using matplotlib or fallback."""
        try:
            import matplotlib.pyplot as plt
            import rasterio
            from rasterio.plot import show
            import numpy as np
            
            output_png = input_path.replace(".tif", ".png")
            
            with rasterio.open(input_path) as src:
                # Read the image
                data = src.read()
                # If it's single band, might need colormap
                
                plt.figure(figsize=(10, 10))
                show(src)
                plt.axis("off")
                plt.savefig(output_png, bbox_inches='tight', pad_inches=0)
                plt.close()
            return output_png
        except Exception as e:
            print(f"Error converting to PNG: {e}")
            return None

    def download_image(self, bbox):
        """Downloads satellite image for the given bbox."""
        self.current_bbox = bbox
        filename = "satellite.tif"
        output_path = os.path.join(self.output_dir, filename)
        
        leafmap.map_tiles_to_geotiff(
            output=output_path, 
            bbox=bbox, 
            zoom=20, 
            source="Satellite", 
            overwrite=True
        )
        self.current_image = output_path
        self._convert_to_png(output_path)
        return output_path

    def generate_masks(self):
        """Generates masks for the current image."""
        if not self.current_image:
            raise ValueError("No image downloaded. Call download_image first.")
        
        self.sam2.generate(self.current_image)
        output_path = os.path.join(self.output_dir, "masks.tif")
        self.sam2.save_masks(output=output_path) # Saves TIF
        self._convert_to_png(output_path)
        return output_path

    def generate_annotations(self):
        """Generates annotations image."""
        if not self.current_image:
            raise ValueError("No image downloaded.")
            
        output_path = os.path.join(self.output_dir, "annotations.tif")
        # show_anns handles plotting, might allow png directly if filename ends in png
        # But instructions said tif. Let's try saving as tif then convert.
        self.sam2.show_anns(axis="off", alpha=0.7, output=output_path)
        self._convert_to_png(output_path)
        return output_path
    
    def generate_vectors(self):
        """Converts raster masks to vector gpkg."""
        mask_path = os.path.join(self.output_dir, "masks.tif")
        if not os.path.exists(mask_path):
             raise ValueError("No masks generated. Call generate_masks first.")
             
        output_path = os.path.join(self.output_dir, "masks.gpkg")
        self.sam2.raster_to_vector(mask_path, output_path)
        return output_path

    def get_file_path(self, filename):
        return os.path.join(self.output_dir, filename)
