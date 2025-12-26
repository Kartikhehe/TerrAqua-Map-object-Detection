import { useState, useRef } from "react";
import { MapContainer, TileLayer, ImageOverlay, FeatureGroup, LayersControl, GeoJSON } from "react-leaflet";
import { EditControl } from "react-leaflet-draw";
import "leaflet/dist/leaflet.css";
import "leaflet-draw/dist/leaflet.draw.css";

const API_BASE = "http://127.0.0.1:5000";

function MyMap() {
    const [mapLayers, setMapLayers] = useState({
        satellite: null,
        masks: null,
        annotations: null,
    });
    const [bbox, setBbox] = useState(null);
    const [drawnFeature, setDrawnFeature] = useState(null);
    const [geoJsonData, setGeoJsonData] = useState(null);
    const [loading, setLoading] = useState(false);
    const [vectorUrl, setVectorUrl] = useState(null);

    const [bboxes, setBboxes] = useState(null);
    const [step, setStep] = useState(0);

    const onCreated = (e) => {
        const { layerType, layer } = e;
        if (layerType === "rectangle" || layerType === "polygon") {
            const bounds = layer.getBounds();
            const newBbox = [
                bounds.getSouthWest().lng,
                bounds.getSouthWest().lat,
                bounds.getNorthEast().lng,
                bounds.getNorthEast().lat,
            ];
            setBbox(newBbox);

            const geojson = layer.toGeoJSON();
            setDrawnFeature(geojson);
            // Reset previous results when new region drawn
            setBboxes(null);
            setGeoJsonData(null);
            console.log("ROI Selected:", newBbox, geojson);
        }
    };

    const findObjects = async () => {
        if (!drawnFeature) return alert("Please draw a region first!");
        setLoading(true);
        setStep(1);
        try {
            console.log("Step 1: Finding Objects with DINOv3...");
            const res = await fetch(`${API_BASE}/find_objects`, {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(drawnFeature),
            });

            if (!res.ok) throw new Error("Network response was not ok");

            const data = await res.json();
            console.log("Received Bboxes:", data);

            // Show bboxes (Yellow/Orange)
            setBboxes(data);
            setGeoJsonData(data); // Display bboxes temporarily

        } catch (err) {
            console.error(err);
            alert("Error finding objects: " + err.message);
        } finally {
            setLoading(false);
            setStep(0);
        }
    };

    const segmentObjects = async () => {
        if (!bboxes) return alert("No objects found to segment!");
        setLoading(true);
        setStep(2);
        try {
            console.log("Step 2: Segmenting with SAM2...");
            const res = await fetch(`${API_BASE}/segment_objects`, {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(bboxes),
            });

            if (!res.ok) throw new Error("Network response was not ok");

            const data = await res.json();
            console.log("Received Masks:", data);

            // Show Final Masks (Update GeoJSON)
            setGeoJsonData(data);

        } catch (err) {
            console.error(err);
            alert("Error segmenting objects: " + err.message);
        } finally {
            setLoading(false);
            setStep(0);
        }
    };

    // Helper to convert array bbox back to Leaflet bounds for ImageOverlay
    const getBoundsFromBbox = (box) => {
        if (!box) return null;
        // box is [min_lon, min_lat, max_lon, max_lat]
        // Leaflet bounds: [[min_lat, min_lon], [max_lat, max_lon]]
        return [[box[1], box[0]], [box[3], box[2]]];
    };

    return (
        <div style={{ position: "relative" }}>
            <div style={{
                position: "absolute",
                top: 10,
                right: 10,
                zIndex: 1000,
                background: "white",
                padding: 10,
                borderRadius: 5,
                boxShadow: "0 2px 10px rgba(0,0,0,0.2)",
                display: "flex",
                flexDirection: "column",
                gap: "5px"
            }}>
                <h4>Object Detection Pipeline</h4>
                <div style={{ display: 'flex', flexDirection: 'column', gap: '5px' }}>
                    <button
                        onClick={findObjects}
                        disabled={loading || !drawnFeature}
                        style={{ padding: '8px', cursor: 'pointer' }}
                    >
                        {loading && step === 1 ? "Finding Objects..." : "1. Find Objects (DINOv3)"}
                    </button>

                    <button
                        onClick={segmentObjects}
                        disabled={loading || !bboxes}
                        style={{ padding: '8px', cursor: 'pointer' }}
                    >
                        {loading && step === 2 ? "Segmenting..." : "2. Segment (SAM2)"}
                    </button>
                </div>
                {/* 
                <button onClick={generateMasks} disabled={loading || !mapLayers.satellite}>
                    2. Generate Masks
                </button>
                */}
            </div>

            <MapContainer
                center={[20.5937, 78.9629]}
                zoom={5}
                style={{ height: "100vh", width: "100%" }}
            >
                <LayersControl position="topleft">
                    <LayersControl.BaseLayer checked name="OpenStreetMap">
                        <TileLayer
                            url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png"
                            attribution="© OpenStreetMap contributor"
                        />
                    </LayersControl.BaseLayer>
                    <LayersControl.BaseLayer name="Satellite (Esri)">
                        <TileLayer
                            url="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
                            attribution="Tiles &copy; Esri &mdash; Source: Esri, i-cubed, USDA, USGS, AEX, GeoEye, Getmapping, Aerogrid, IGN, IGP, UPR-EGP, and the GIS User Community"
                        />
                    </LayersControl.BaseLayer>
                </LayersControl>

                <FeatureGroup>
                    <EditControl
                        position="topleft"
                        onCreated={onCreated}
                        draw={{
                            rectangle: true,
                            polygon: true,
                            circle: false,
                            marker: false,
                            circlemarker: false,
                            polyline: false,
                        }}
                    />
                </FeatureGroup>

                {/* Render the result GeoJSON */}
                {geoJsonData && (
                    <GeoJSON
                        key={JSON.stringify(geoJsonData)}
                        data={geoJsonData}
                        style={(feature) => {
                            // Differentiate between BBoxes (Step 1) and Masks (Step 2)
                            // We can check if feature has 'bbox_proposal' property set in backend Step 1
                            const isProposal = feature.properties && feature.properties.type === "bbox_proposal";
                            return {
                                color: isProposal ? "orange" : "red",
                                weight: 2,
                                fillOpacity: isProposal ? 0.0 : 0.4 // Empty fill for boxes, filled for masks
                            };
                        }}
                    />
                )}
            </MapContainer>
        </div>
    );
}

export default MyMap;
