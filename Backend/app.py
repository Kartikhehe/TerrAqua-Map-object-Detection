from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
import os
# from model import SAMGeoManager 
from dinov3_model import DinoV3Manager

app = Flask(__name__)
CORS(app)

# Initialize the manager
# manager = SAMGeoManager(output_dir="output")
# Path to DINOv3 model
MODEL_PATH = "dinov3_convnext_tiny_pretrain_lvd1689m-21b726bb.pth"
if not os.path.exists(MODEL_PATH):
    print(f"Warning: Model file {MODEL_PATH} not found.")

dino_manager = DinoV3Manager(model_path=MODEL_PATH, output_dir="output")

@app.route('/find_objects', methods=['POST'])
def find_objects():
    print("--------------------------------------------------", flush=True)
    print("Received POST request at /find_objects", flush=True)
    try:
        data = request.json
        if not data:
            return jsonify({"error": "No data provided"}), 400
            
        print("Starting DINOv3 Object Finding...", flush=True)
        feature_collection, cropped_path = dino_manager.find_objects(data)
        print("Find Objects finished successfully.", flush=True)
        
        return jsonify(feature_collection)
    except Exception as e:
        print(f"!!! Error finding objects: {e}", flush=True)
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

@app.route('/segment_objects', methods=['POST'])
def segment_objects():
    print("--------------------------------------------------", flush=True)
    print("Received POST request at /segment_objects", flush=True)
    try:
        data = request.json
        # data should be the feature collection of boxes from step 1
        if not data:
            return jsonify({"error": "No data provided"}), 400
            
        print("Starting SAM2 Segmentation...", flush=True)
        feature_collection, mask_path = dino_manager.segment_objects(data)
        print("Segmentation finished successfully.", flush=True)
        
        return jsonify(feature_collection)
    except Exception as e:
        print(f"!!! Error segmentation: {e}", flush=True)
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

@app.route('/process', methods=['POST'])
def process():
    # Legacy/Full pipeline wrapper
    print("--------------------------------------------------", flush=True)
    print("Received POST request at /process (Full Pipeline)", flush=True)
    try:
        data = request.json
        if not data: return jsonify({"error": "No data"}), 400
        
        # Run Step 1
        print("Running Step 1: Find Objects...")
        bboxes, _ = dino_manager.find_objects(data)
        
        # Run Step 2
        print("Running Step 2: Segment...")
        masks, _ = dino_manager.segment_objects(bboxes)
        
        return jsonify(masks)
    except Exception as e:
        print(f"Error in full pipeline: {e}", flush=True)
        return jsonify({"error": str(e)}), 500

@app.route('/api/image/<filename>', methods=['GET'])
def get_image(filename):
    try:
        file_path = os.path.join("output", filename)
        if os.path.exists(file_path):
            return send_file(file_path)
        else:
            return jsonify({"error": "File not found"}), 404
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    # Host 0.0.0.0 to ensure it's accessible externally/IPs
    # Threaded=True to handle multiple requests (e.g. image loading while processing)
    print("Starting Flask server on http://0.0.0.0:5000", flush=True)
    app.run(debug=True, port=5000, host='0.0.0.0', threaded=True)
