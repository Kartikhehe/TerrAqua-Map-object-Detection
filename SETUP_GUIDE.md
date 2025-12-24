# Setup Instructions

## 1. Python Environment Setup
You requested a Python 3.10 environment. Since I cannot install system-level software, please follow these steps:

1.  **Install Python 3.10**: Download and install it from the official [Python website](https://www.python.org/downloads/). Make sure to check "Add Python to PATH" during installation.
2.  **Create a Virtual Environment**:
    Open a terminal in the `Backend` directory and run:
    ```bash
    python -m venv venv
    ```
3.  **Activate the Environment**:
    *   Windows: `venv\Scripts\activate`
    *   Mac/Linux: `source venv/bin/activate`
4.  **Install Dependencies**:
    ```bash
    pip install -r requirements.txt
    ```
    *Note: `segment-geospatial` and `leafmap` depend on `gdal` and `rasterio`, which can be tricky to install on Windows. If `pip install` fails, consider using Conda:*
    ```bash
    conda create -n samgeo python=3.10
    conda activate samgeo
    pip install segment-geospatial leafmap samgeo flask flask-cors
    ```

## 2. Running the Backend
1.  Navigate to the `Backend` directory.
2.  Run the Flask app:
    ```bash
    python app.py
    ```
    The server will start at `http://127.0.0.1:5000`.

## 3. Running the Frontend
1.  Navigate to the root project directory.
2.  Run the development server:
    ```bash
    npm run dev
    ```
3.  Open the application in your browser.

## 4. Usage
1.  Use the rectangle or polygon draw tool on the map to select a Region of Interest (ROI).
2.  Use the control panel on the top right to:
    *   **Download Image**: Fetches the satellite image for the ROI.
    *   **Generate Masks**: Runs the SAM model (this may take a moment).
    *   **Show Annotations**: Overlays the generated annotations.
    *   **Vectorize & Download**: Converts the result to a GeoPackage for download.
