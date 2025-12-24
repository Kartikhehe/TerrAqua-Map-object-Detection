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

@app.route('/process', methods=['POST'])
def process():
    print("--------------------------------------------------", flush=True)
    print("Received POST request at /process", flush=True)
    try:
        data = request.json
        # Expecting GeoJSON or at least { "geometry": ... } or { "features": ... }
        if not data:
            print("Error: No JSON data provided", flush=True)
            return jsonify({"error": "No data provided"}), 400
            
        print(f"Request data keys: {list(data.keys())}", flush=True)
        print("Starting DINOv3 processing pipeline...", flush=True)
        
        feature_collection, cropped_path = dino_manager.process_image(data)
        
        print("Pipeline finished successfully.", flush=True)
        print(f"Checking output file: {cropped_path}", flush=True)
        print("--------------------------------------------------", flush=True)
        
        return jsonify(feature_collection)
        
    except Exception as e:
        print(f"!!! Error processing request: {e}", flush=True)
        import traceback
        traceback.print_exc()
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
