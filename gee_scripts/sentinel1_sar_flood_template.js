/**
 * Reusable Google Earth Engine Template: Sentinel-1 SAR Flood Extent Extraction
 * Data: Copernicus Sentinel-1 IW GRD (10 m, VV polarization) & JRC Global Surface Water
 * Usage: Replace `aoi` and event dates with your target urban watershed.
 */

// 1. Define Area of Interest (Example bounding box — replace with your city AOI)
var aoi = ee.Geometry.Rectangle([72.45, 22.90, 72.72, 23.15]);
Map.centerObject(aoi, 11);

// 2. Define Pre-Flood Baseline and Flood-Event Windows
var preStart = '2025-05-01';
var preEnd   = '2025-05-31';
var evtStart = '2025-08-01';
var evtEnd   = '2025-08-10';

// 3. Filter Sentinel-1 IW GRD (Descending, VV)
var s1Collection = ee.ImageCollection('COPERNICUS/S1_GRD')
  .filterBounds(aoi)
  .filter(ee.Filter.eq('instrumentMode', 'IW'))
  .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VV'))
  .filter(ee.Filter.eq('orbitProperties_pass', 'DESCENDING'))
  .select('VV');

var preImg = s1Collection.filterDate(preStart, preEnd).median().clip(aoi);
var evtImg = s1Collection.filterDate(evtStart, evtEnd).min().clip(aoi);

// 4. Speckle Filtering (50 m focal median) & Backscatter Change Detection
var preSmooth = preImg.focal_median(50, 'circle', 'meters');
var evtSmooth = evtImg.focal_median(50, 'circle', 'meters');
var diffDb = evtSmooth.subtract(preSmooth);

// Candidate flood pixels: strong backscatter drop (< -3.0 dB) and low VV (< -15 dB)
var floodRaw = diffDb.lt(-3.0).and(evtSmooth.lt(-15.0));

// 5. Mask Out Permanent Surface Water (JRC seasonality >= 10 months)
var jrcWater = ee.Image('JRC/GSW1_4/GlobalSurfaceWater').select('seasonality');
var permanentWater = jrcWater.gte(10).unmask(0);
var floodExtent = floodRaw.updateMask(permanentWater.not()).selfMask();

// 6. Display Layers
Map.addLayer(preSmooth, {min: -25, max: 0}, 'Pre-Flood Sentinel-1 VV (dB)', false);
Map.addLayer(evtSmooth, {min: -25, max: 0}, 'Flood-Event Sentinel-1 VV (dB)', false);
Map.addLayer(floodExtent, {palette: ['#0066FF']}, 'Extracted Open-Land Flood Extent');
