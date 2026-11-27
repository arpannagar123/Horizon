"use strict";

(() => {
  const totalFires = document.getElementById("total-fires");
  const peakBrightness = document.getElementById("peak-brightness");
  const connectionStatus = document.getElementById("connection-status");
  const mapStatus = document.getElementById("map-status");
  const mapCount = document.getElementById("map-count");
  const rawDetections = document.getElementById("raw-detections");
  const refreshButton = document.getElementById("refresh-button");
  const weatherAsOf = document.getElementById("weather-as-of");
  const forecastWarning = document.getElementById("forecast-warning");
  const riskToggle = document.getElementById("risk-toggle");

  // Spread prediction elements
  const spreadToggle = document.getElementById("spread-toggle");
  const predictedArea = document.getElementById("predicted-area");
  const spreadRiskBadge = document.getElementById("spread-risk-badge");
  const multiSelectToggle = document.getElementById("multi-select-toggle");
  const clearHotspotSelection = document.getElementById("clear-hotspot-selection");
  const hotspotSelectionStatus = document.getElementById("hotspot-selection-status");
  const startSpreadPrediction = document.getElementById("start-spread-prediction");
  const liveFirmsToggle = document.getElementById("live-firms-toggle");
  const firesSourceNote = document.getElementById("fires-source-note");
  const horizonButtons = document.querySelectorAll(".horizon-btn");

  // Forest Fire Filter elements
  const forestOnlyToggle = document.getElementById("forest-only-toggle");
  const minFrpSlider = document.getElementById("min-frp-slider");
  const minFrpVal = document.getElementById("min-frp-val");

  if (!window.L) {
    if (mapStatus) mapStatus.textContent = "The map library did not load. Check internet connection and reload.";
    if (connectionStatus) connectionStatus.textContent = "Map library unavailable.";
    if (refreshButton) refreshButton.disabled = true;
    return;
  }

  let selectedHorizonHours = 24;
  const selectedHotspotIds = new Set();
  let multiSelectEnabled = false;

  const map = L.map("map", {
    preferCanvas: true,
    worldCopyJump: false,
    zoomControl: false,
    minZoom: 2,
    maxZoom: 16,
    maxBounds: [
      [-85, -180],
      [85, 180],
    ],
    maxBoundsViscosity: 1.0,
  }).setView([20, 0], 2);
  // Hold the weather sample coordinate through zoom-only map changes. A zoom
  // may alter Leaflet's viewport center slightly, but must not alter the same
  // hotspot's weather inputs and spread distance.
  let weatherReferenceCenter = map.getCenter();
  let weatherReferenceZoom = map.getZoom();

  L.control.zoom({ position: "topright" }).addTo(map);
  L.tileLayer(
    "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}",
    {
      attribution: "Tiles &copy; Esri, DeLorme, NAVTEQ",
      minZoom: 2,
      maxZoom: 16,
      noWrap: true,
      bounds: [
        [-85, -180],
        [85, 180],
      ],
    }
  ).addTo(map);

  const fireLayer = L.featureGroup().addTo(map);

  // Spread prediction layer (polygons & ellipses)
  const spreadLayer = L.geoJSON([], {
    // Predicted zones are visual overlays only. They must not intercept clicks
    // intended for hotspots underneath, especially during multi-selection.
    interactive: false,
    style: (feature) => {
      const type = feature.properties?.feature_type;
      const risk = feature.properties?.risk_level || "moderate";

      if (type === "unified_spread_zone") {
        return {
          color: "#f43f5e",
          weight: 1.5,
          dashArray: "4, 4",
          fillColor: "#e11d48",
          fillOpacity: 0.12,
        };
      }

      const riskColors = {
        moderate: "#fb923c",
        high: "#f97316",
        extreme: "#ef4444",
      };
      const color = riskColors[risk] || "#fb923c";
      return {
        color,
        weight: 1.2,
        opacity: 0.85,
        fillColor: color,
        fillOpacity: 0.28,
      };
    },
    onEachFeature: (feature, layer) => {
      const props = feature.properties || {};
      const tooltip = document.createElement("div");
      tooltip.style.lineHeight = "1.4";

      if (props.feature_type === "unified_spread_zone") {
        tooltip.innerHTML = `
          <strong>Experimental spread-area estimate (${props.hours}h)</strong><br>
          Total Projected Area: <strong>${props.projected_total_area_km2} km²</strong><br>
          Modeled Hotspots: ${props.forest_hotspots_count ?? props.hotspot_count ?? "—"}<br>
          This is not an observed fire perimeter.<br>
          Risk Tier: <span style="text-transform:uppercase">${props.risk_level}</span>
        `;
      } else {
        const learnedRate = props.trained_speed_km_day == null
          ? "Fallback: FIRMS trend / weather heuristic"
          : `GFA trained speed estimate: ${props.trained_speed_km_day} km/day`;
        tooltip.innerHTML = `
          <strong>🔥 Experimental spread estimate (${props.hours}h)</strong><br>
          Head Spread Rate: <strong>${props.head_ros_kmh} km/h</strong><br>
          Max Forward Distance: <strong>${props.max_forward_km} km</strong><br>
          Estimated Ellipse Area: <strong>${props.spread_area_km2} km²</strong><br>
          ${learnedRate}<br>
          FRP: ${props.frp_mw} MW · Brightness: ${props.brightness_k} K<br>
          Recent FIRMS outward trend: ${props.observed_growth_kmh == null ? "not enough repeat observations" : `${props.observed_growth_kmh} km/h`}<br>
          Spread Direction: ${props.spread_direction_deg}° (downwind)<br>
          This is not an observed fire perimeter.<br>
          Risk: <span style="text-transform:uppercase;font-weight:bold">${props.risk_level}</span>
        `;
      }
      layer.bindTooltip(tooltip, { className: "fire-tooltip", sticky: true });
    },
  }).addTo(map);

  const riskLayer = L.geoJSON([], {
    style: (feature) => {
      const category = feature.properties?.category;
      const colors = {
        low: "#facc15",
        moderate: "#fbbf24",
        high: "#fb923c",
        very_high: "#f43f5e",
      };
      const color = colors[category] || "#facc15";
      return {
        color,
        weight: 0.35,
        opacity: 0.42,
        fillColor: color,
        fillOpacity: 0.17,
      };
    },
    onEachFeature: (feature, layer) => {
      const properties = feature.properties || {};
      const tooltip = document.createElement("span");
      tooltip.textContent =
        `Weather risk cell: ${properties.score} / 100 (${properties.category}) · ` +
        `${properties.temperature_c} °C · RH ${properties.relative_humidity_pct}% · ` +
        `wind ${properties.wind_speed_ms} m/s · rain last hour ${properties.last_hour_precipitation_mm} mm`;
      layer.bindTooltip(tooltip, { className: "fire-tooltip" });
    },
  });

  const fireRenderer = L.canvas({ padding: 0.5 });
  let requestController = null;
  let refreshTimer = null;
  let currentHotspotFeatures = [];

  function setStatus(message, isError = false) {
    if (!mapStatus) return;
    mapStatus.textContent = message;
    mapStatus.classList.toggle("error", isError);
  }

  function clearPredictionForEditedSelection(message = "Selection ready. Click Run spread prediction to calculate.") {
    window.clearTimeout(refreshTimer);
    if (requestController) requestController.abort();
    refreshButton.disabled = false;
    spreadLayer.clearLayers();
    renderHotspotClusters(currentHotspotFeatures);
    if (predictedArea) predictedArea.textContent = "—";
    if (spreadRiskBadge) spreadRiskBadge.textContent = "—";
    if (hotspotSelectionStatus) hotspotSelectionStatus.textContent = message;
    if (clearHotspotSelection) clearHotspotSelection.disabled = selectedHotspotIds.size === 0;
    if (startSpreadPrediction) startSpreadPrediction.disabled = selectedHotspotIds.size === 0;
    setStatus(selectedHotspotIds.size ? message : "Selection cleared. Click a hotspot to choose one.");
  }

  async function fetchJson(url, options = {}) {
    const response = await fetch(url, options);
    if (!response.ok) {
      let detail = `Request failed (${response.status})`;
      try {
        const body = await response.json();
        if (typeof body.detail === "string") detail = body.detail;
      } catch {
        // Keep status code
      }
      throw new Error(detail);
    }
    return response.json();
  }


  async function loadSummary() {
    try {
      const health = await fetchJson("/api/v1/health");
      connectionStatus.textContent = health.firms_map_key_configured
        ? "Connected · NASA FIRMS feed ready"
        : "Connected · NASA FIRMS key unavailable";
    } catch (error) {
      connectionStatus.textContent = `Data status: ${error.message}`;
    }
  }

  function selectHotspots(hotspotIds) {
    const ids = [...new Set(hotspotIds.filter(Boolean))];
    if (!ids.length) return;
    if (multiSelectEnabled) {
      const allSelected = ids.every((id) => selectedHotspotIds.has(id));
      ids.forEach((id) => allSelected ? selectedHotspotIds.delete(id) : selectedHotspotIds.add(id));
    } else {
      selectedHotspotIds.clear();
      ids.forEach((id) => selectedHotspotIds.add(id));
    }
    renderHotspotClusters(currentHotspotFeatures);
    clearPredictionForEditedSelection(
      `${selectedHotspotIds.size} hotspot${selectedHotspotIds.size === 1 ? "" : "s"} selected. Click Run spread prediction.`
    );
  }

  function renderHotspotClusters(features) {
    fireLayer.clearLayers();
    const cells = new Map();
    const cellSize = map.getZoom() <= 4 ? 42 : map.getZoom() <= 7 ? 34 : map.getZoom() <= 10 ? 28 : 22;
    for (const feature of features) {
      const coordinates = feature.geometry?.coordinates;
      const id = feature.properties?.hotspot_id;
      if (!Array.isArray(coordinates) || coordinates.length < 2 || !id) continue;
      const point = map.latLngToLayerPoint([Number(coordinates[1]), Number(coordinates[0])]);
      const key = `${Math.floor(point.x / cellSize)}:${Math.floor(point.y / cellSize)}`;
      if (!cells.has(key)) cells.set(key, []);
      cells.get(key).push(feature);
    }

    for (const group of cells.values()) {
      const ids = group.map((feature) => feature.properties.hotspot_id);
      const selectedCount = ids.filter((id) => selectedHotspotIds.has(id)).length;
      const centerLat = group.reduce((sum, f) => sum + Number(f.geometry.coordinates[1]), 0) / group.length;
      const centerLon = group.reduce((sum, f) => sum + Number(f.geometry.coordinates[0]), 0) / group.length;
      const isCluster = group.length > 1;
      let marker;
      if (isCluster) {
        const size = Math.min(46, 28 + Math.log2(group.length) * 4);
        const stateClass = selectedCount === group.length ? " selected" : selectedCount ? " partially-selected" : "";
        marker = L.marker([centerLat, centerLon], {
          icon: L.divIcon({
            className: "hotspot-cluster-icon",
            html: `<span class="hotspot-cluster${stateClass}" style="--cluster-size:${size}px">${group.length.toLocaleString()}</span>`,
            iconSize: [size, size],
            iconAnchor: [size / 2, size / 2],
          }),
          keyboard: true,
          title: `${group.length} clustered hotspots · click to select`,
        });
      } else {
        const feature = group[0];
        const props = feature.properties || {};
        const brightness = Number(props.brightness_temperature || props.brightness_temperature_k || 320);
        const frp = Number(props.fire_radiative_power || props.fire_radiative_power_mw || 0);
        const color = frp >= 30 ? "#ef4444" : brightness >= 330 ? "#f97316" : "#fbbf24";
        marker = L.circleMarker([centerLat, centerLon], {
          radius: frp >= 30 ? 6 : brightness >= 330 ? 5 : 4,
          color: selectedCount ? "#d4e56b" : "#ffffff",
          weight: selectedCount ? 3 : 1,
          fillColor: color,
          fillOpacity: 0.9,
          renderer: fireRenderer,
        });
        const tooltip = document.createElement("div");
        tooltip.textContent = `Hotspot · ${centerLat.toFixed(4)}, ${centerLon.toFixed(4)} · ${props.observation_date || ""} ${props.observation_time || ""} UTC · FRP ${frp.toFixed(1)} MW`;
        marker.bindTooltip(tooltip, { className: "fire-tooltip" });
      }
      marker.hotspotIds = ids;
      marker.on("click", (event) => {
        L.DomEvent.stopPropagation(event);
        selectHotspots(ids);
      });
      marker.addTo(fireLayer);
    }
  }

  // Resolve selection at the map level. This remains reliable when Leaflet
  // replaces marker layers after a refresh or Clear action.
  map.on("click", (event) => {
    const clickPoint = map.latLngToLayerPoint(event.latlng);
    let nearestMarker = null;
    let nearestDistance = 16;
    fireLayer.eachLayer((marker) => {
      if (!marker.hotspotIds?.length) return;
      const point = map.latLngToLayerPoint(marker.getLatLng());
      const distance = point.distanceTo(clickPoint);
      if (distance < nearestDistance) {
        nearestMarker = marker;
        nearestDistance = distance;
      }
    });
    if (!nearestMarker) return;

    selectHotspots(nearestMarker.hotspotIds);
  });

  // -------------------------------------------------------------
  // Viewport Data & Fire Spread Prediction Loading
  // -------------------------------------------------------------
  async function loadViewport({ runPrediction = false } = {}) {
    if (requestController) requestController.abort();
    const controller = new AbortController();
    requestController = controller;
    refreshButton.disabled = true;
    if (startSpreadPrediction) startSpreadPrediction.disabled = true;
    setStatus("Computing fire area spread predictions & fetching hotspots…");

    const bounds = map.getBounds();
    const rawWest = bounds.getWest();
    const rawEast = bounds.getEast();
    const normalizeLongitude = (longitude) =>
      ((longitude + 180) % 360 + 360) % 360 - 180;
    const west =
      rawEast - rawWest >= 360 ? -180 : normalizeLongitude(rawWest);
    const east =
      rawEast - rawWest >= 360 ? 180 : normalizeLongitude(rawEast);

    const forestOnly = forestOnlyToggle ? forestOnlyToggle.checked : true;
    const minFrp = minFrpSlider ? minFrpSlider.value : "10";

    const query = new URLSearchParams({
      west: west.toFixed(5),
      south: Math.max(-90, bounds.getSouth()).toFixed(5),
      east: east.toFixed(5),
      north: Math.min(90, bounds.getNorth()).toFixed(5),
      hours: String(selectedHorizonHours),
        weather_lat: weatherReferenceCenter.lat.toFixed(5),
        weather_lon: weatherReferenceCenter.lng.toFixed(5),
      use_live_firms: liveFirmsToggle ? String(liveFirmsToggle.checked) : "true",
      forest_only: String(forestOnly),
      min_frp: minFrp,
    });
    if (runPrediction) {
      selectedHotspotIds.forEach((hotspotId) => query.append("selected_hotspots", hotspotId));
    }

    try {
      // Parallel fetch: spread prediction + optional weather grid
      const tasks = [
        fetchJson(`/api/v1/fire-spread/predict?${query}`, { signal: controller.signal }),
      ];
      if (riskToggle && riskToggle.checked) {
        tasks.push(
          fetchJson(`/api/v1/fire-weather/retrospective?${query}`, { signal: controller.signal })
        );
      }

      const results = await Promise.all(tasks);
      if (controller.signal.aborted) return;

      const spreadData = results[0];
      const weatherData = results[1] || null;

      fireLayer.clearLayers();
      spreadLayer.clearLayers();

      const features = spreadData.features || [];
      const allHotspotFeatures = features.filter((f) => 
        f.properties?.feature_type === "active_forest_hotspot" || 
        f.properties?.feature_type === "active_hotspot"
      );
      const qualifiedClusterFeatures = allHotspotFeatures.filter(
        (f) => f.properties?.spread_qualified
      );
      const showOnlyQualified = forestOnlyToggle ? forestOnlyToggle.checked : true;
      const hotspotFeatures = showOnlyQualified
        ? qualifiedClusterFeatures
        : allHotspotFeatures;
      currentHotspotFeatures = hotspotFeatures;
      const polygonFeatures = features.filter(
        (f) => f.properties?.feature_type === "spread_perimeter" || f.properties?.feature_type === "unified_spread_zone"
      );

      // Render zoom-aware clusters; they split as the map is zoomed in.
      renderHotspotClusters(hotspotFeatures);

      // Render spread polygons if toggle enabled
      if (spreadToggle && spreadToggle.checked) {
        spreadLayer.addData({
          type: "FeatureCollection",
          features: polygonFeatures,
        });
      }

      // Update metrics
      const areaVal = runPrediction ? Number(spreadData.properties?.projected_spread_area_km2 || 0) : 0;
      const selectedCount = selectedHotspotIds.size;
      const qualifiedClusters = Number(
        spreadData.properties?.spread_qualified_clusters ?? spreadData.properties?.forest_wildfire_incidents ?? 0
      );
      const peak = hotspotFeatures.reduce((value, feature) => {
        const brightness = Number(
          feature.properties?.brightness_temperature_k ?? feature.properties?.brightness_temperature ?? 0
        );
        return Math.max(value, brightness);
      }, 0);

      if (predictedArea) predictedArea.textContent = runPrediction && selectedCount ? `${areaVal.toLocaleString()} km²` : "—";
      if (totalFires) totalFires.textContent = qualifiedClusters.toLocaleString();
      if (peakBrightness) peakBrightness.textContent = peak > 0 ? `${peak.toFixed(1)} K` : "—";
      
      if (spreadRiskBadge) {
        const risk = areaVal > 500 ? "Extreme" : (areaVal > 100 ? "High" : (areaVal > 0 ? "Moderate" : "Low"));
        spreadRiskBadge.textContent = runPrediction && selectedCount ? risk : "—";
        spreadRiskBadge.style.color = risk === "Extreme" ? "#ef4444" : (risk === "High" ? "#f97316" : "#fbbf24");
      }
      if (hotspotSelectionStatus) {
        hotspotSelectionStatus.textContent = runPrediction && selectedCount
          ? `${selectedCount} hotspot${selectedCount === 1 ? "" : "s"} selected · ${areaVal.toLocaleString()} km² estimated over ${selectedHorizonHours}h${areaVal === 0 ? " · no qualifying spread estimate for this selection" : ""}`
          : selectedCount
          ? `${selectedCount} hotspot${selectedCount === 1 ? "" : "s"} selected. Click Run spread prediction.`
          : "Select a hotspot, then click Run spread prediction. Turn on Select multiple to choose several.";
      }
      if (multiSelectToggle) {
        multiSelectToggle.setAttribute("aria-pressed", String(multiSelectEnabled));
        multiSelectToggle.textContent = multiSelectEnabled ? "✓ Multi-select on" : "＋ Select multiple";
      }
      if (clearHotspotSelection) clearHotspotSelection.disabled = selectedCount === 0;
      if (startSpreadPrediction) startSpreadPrediction.disabled = selectedCount === 0;

      if (mapCount) {
        const rawCount = Number(spreadData.properties?.raw_detections ?? allHotspotFeatures.length);
        if (rawDetections) rawDetections.textContent = rawCount.toLocaleString();
        mapCount.textContent = `${rawCount.toLocaleString()} MODIS detections · ${qualifiedClusters.toLocaleString()} spread candidates (24h; count varies)`;
      }
      if (firesSourceNote) {
        const count = Number(spreadData.properties?.raw_detections || 0);
        firesSourceNote.textContent = spreadData.properties?.used_live_firms
          ? `NASA FIRMS MODIS_NRT · ${count.toLocaleString()} detections in the last 24 hours (count varies) · land cover unverified`
          : `${spreadData.properties?.fire_data_source || "Live NASA FIRMS unavailable"}${spreadData.properties?.live_firms_error ? `: ${spreadData.properties.live_firms_error}` : ""}`;
      }

      if (weatherData && riskToggle && riskToggle.checked) {
        riskLayer.clearLayers();
        riskLayer.addData(weatherData);
      }

      setStatus(
        !spreadData.properties?.used_live_firms && spreadData.properties?.live_firms_error
          ? `Live NASA FIRMS data unavailable: ${spreadData.properties.live_firms_error}`
          : allHotspotFeatures.length > 0 && qualifiedClusters === 0 && showOnlyQualified
          ? `NASA reported ${allHotspotFeatures.length.toLocaleString()} satellite hotspots in this view, but none passed the spread filters. Turn off “Show Spread-Qualified Locations Only” to inspect all hotspots.`
          : runPrediction && selectedCount
          ? `Showing the ${selectedHorizonHours}h spread estimate for ${selectedCount} selected hotspot${selectedCount === 1 ? "" : "s"}; overlapping selected zones count once. This is an experimental estimate, not an observed perimeter.`
          : selectedCount
          ? `${selectedCount} hotspot${selectedCount === 1 ? "" : "s"} selected. Click Run spread prediction to calculate the estimate.`
          : `Showing ${hotspotFeatures.length.toLocaleString()} ${showOnlyQualified ? "potential fire clusters" : "raw NASA hotspots"}. Select hotspots and click Run spread prediction.`
      );
    } catch (error) {
      if (!controller.signal.aborted && error.name !== "AbortError") {
        setStatus(`Notice: ${error.message}`, true);
      }
    } finally {
      if (requestController === controller) {
        refreshButton.disabled = false;
        if (startSpreadPrediction) startSpreadPrediction.disabled = selectedHotspotIds.size === 0;
      }
    }
  }

  if (multiSelectToggle) {
    multiSelectToggle.addEventListener("click", () => {
      multiSelectEnabled = !multiSelectEnabled;
      multiSelectToggle.setAttribute("aria-pressed", String(multiSelectEnabled));
      multiSelectToggle.textContent = multiSelectEnabled ? "✓ Multi-select on" : "＋ Select multiple";
    });
  }

  if (clearHotspotSelection) {
    clearHotspotSelection.addEventListener("click", () => {
      selectedHotspotIds.clear();
      fireLayer.clearLayers();
      renderHotspotClusters(currentHotspotFeatures);
      clearPredictionForEditedSelection("Selection cleared. Click a hotspot to choose one.");
    });
  }

  if (startSpreadPrediction) {
    startSpreadPrediction.addEventListener("click", () => {
      if (selectedHotspotIds.size) void loadViewport({ runPrediction: true });
    });
  }

  // Horizon buttons (12h, 24h, 48h)
  horizonButtons.forEach((btn) => {
    btn.addEventListener("click", () => {
      horizonButtons.forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      selectedHorizonHours = Number(btn.getAttribute("data-hours") || 24);
      clearPredictionForEditedSelection(
        selectedHotspotIds.size
          ? `Horizon set to ${selectedHorizonHours}h. Click Run spread prediction to update the estimate.`
          : "Select a hotspot, then run the prediction."
      );
    });
  });

  if (spreadToggle) {
    spreadToggle.addEventListener("change", () => {
      if (spreadToggle.checked) {
        spreadLayer.addTo(map);
      } else {
        spreadLayer.remove();
      }
      void loadViewport();
    });
  }

  if (liveFirmsToggle) {
    liveFirmsToggle.addEventListener("change", () => {
      void loadViewport();
    });
  }

  if (forestOnlyToggle) {
    forestOnlyToggle.addEventListener("change", () => {
      void loadViewport();
    });
  }

  if (minFrpSlider && minFrpVal) {
    minFrpSlider.addEventListener("input", () => {
      minFrpVal.textContent = `${minFrpSlider.value} MW`;
    });
    minFrpSlider.addEventListener("change", () => {
      void loadViewport();
    });
  }

  if (riskToggle) {
    riskToggle.addEventListener("change", () => {
      if (riskToggle.checked) riskLayer.addTo(map);
      else riskLayer.remove();
      void loadViewport();
    });
  }

  map.on("moveend", () => {
    if (selectedHotspotIds.size) return;
    const currentZoom = map.getZoom();
    if (currentZoom === weatherReferenceZoom) {
      weatherReferenceCenter = map.getCenter();
    } else {
      // Leaflet emits moveend for both zoom and pan. Preserve the weather
      // coordinate for zoom-only moves; update it on the next actual pan.
      weatherReferenceZoom = currentZoom;
    }
    window.clearTimeout(refreshTimer);
    refreshTimer = window.setTimeout(loadViewport, 350);
  });

  map.on("zoomend", () => renderHotspotClusters(currentHotspotFeatures));

  refreshButton.addEventListener("click", loadViewport);

  // -------------------------------------------------------------
  // 7-Day Regional Weather & Wildfire Forecast View
  // -------------------------------------------------------------
  const openWeatherForecastBtn = document.getElementById("open-weather-forecast-btn");
  const railFireDashboardBtn = document.getElementById("rail-fire-dashboard-btn");
  const railWeatherForecastBtn = document.getElementById("rail-weather-forecast-btn");
  const closeForecastBtn = document.getElementById("close-forecast-btn");
  const weatherForecastView = document.getElementById("weather-forecast-view");
  const fireDashboardView = document.getElementById("fire-dashboard-view");
  const landingView = document.getElementById("landing-view");
  const pageEyebrow = document.getElementById("page-eyebrow");
  const pageTitle = document.getElementById("page-title");
  const pageSubtitle = document.getElementById("page-subtitle");
  const weatherSearchInput = document.getElementById("weather-search-input");
  const weatherSearchBtn = document.getElementById("weather-search-btn");
  const forecastCurrentCard = document.getElementById("forecast-current-card");
  const forecastDaysContainer = document.getElementById("forecast-days-container");
  const forecastEmptyState = document.getElementById("forecast-empty-state");
  const forecastRainPanel = document.getElementById("forecast-rain-panel");
  const rainSummaryPills = document.getElementById("rain-summary-pills");
  const rainChartCanvas = document.getElementById("rainfall-chart");
  const rainTableBody = document.getElementById("rain-table-body");
  const quickChips = document.querySelectorAll(".quick-chip");
  const mapElement = document.getElementById("map");
  const mapToolbar = document.querySelector(".map-toolbar");
  const mapFooter = document.querySelector(".map-footer");

  let forecastRequestActive = false;

  async function load7DayWeather(query) {
    if (forecastRequestActive) return;
    if (!query || !query.trim()) return;
    query = query.trim();
    forecastRequestActive = true;
    if (forecastCurrentCard) forecastCurrentCard.style.display = "none";
    if (forecastDaysContainer) forecastDaysContainer.replaceChildren();
    if (forecastRainPanel) forecastRainPanel.style.display = "none";
    if (weatherSearchBtn) {
      weatherSearchBtn.disabled = true;
      weatherSearchBtn.textContent = "Running model…";
    }
    if (forecastEmptyState) {
      forecastEmptyState.className = "forecast-empty-state is-loading";
      forecastEmptyState.style.display = "flex";
      forecastEmptyState.setAttribute("role", "status");
      forecastEmptyState.setAttribute("aria-live", "polite");
      forecastEmptyState.innerHTML = `<div class="rainfall-loading-visual" aria-hidden="true">
        <span class="rainfall-loading-sweep"></span>
        <svg class="rainfall-loading-cloud" viewBox="0 0 64 48"><path class="cloud-shape" d="M19 35h29a11 11 0 0 0 0-22 16 16 0 0 0-30-2A12 12 0 0 0 19 35Z"/><path class="cloud-drop drop-one" d="m23 38-3 6"/><path class="cloud-drop drop-two" d="m33 39-3 6"/><path class="cloud-drop drop-three" d="m43 38-3 6"/></svg>
        <div class="rainfall-loading-bars"><i></i><i></i><i></i><i></i><i></i><i></i><i></i></div>
      </div><div class="rainfall-loading-copy"><span class="rainfall-loading-kicker"><i></i> TRAINED MODEL · RUNNING</span><strong>Building your seven-day outlook</strong><p>Calculating rainfall amount and rain probability for your selected location.</p><div class="rainfall-loading-track" aria-hidden="true"><span></span></div><small>Model outputs are being prepared</small></div>`;
    }

    try {
      const data = await fetchJson(`/api/v1/predict/forecast?query=${encodeURIComponent(query)}`);
      renderWeatherForecast(data);
    } catch (err) {
      if (forecastEmptyState) {
        forecastEmptyState.className = "forecast-empty-state is-error";
        forecastEmptyState.style.display = "flex";
        forecastEmptyState.innerHTML = "<span class=\"empty-state-mark\" aria-hidden=\"true\">!</span><div><strong>Rainfall model could not run</strong><p></p></div>";
        forecastEmptyState.querySelector("p").textContent = `${err.message} Check the server logs, weather provider connection, and trained rainfall model files, then retry.`;
      }
    } finally {
      forecastRequestActive = false;
      if (weatherSearchBtn) {
        weatherSearchBtn.disabled = false;
        weatherSearchBtn.textContent = "Run model";
      }
    }
  }

  function renderWeatherForecast(data) {
    const loc = data.location || {};
    const days = data.forecast_days || [];
    if (!days.length || days.some((day) => !Number.isFinite(Number(day.model_rainfall_mm)) || !Number.isFinite(Number(day.model_rain_chance_pct)))) {
      throw new Error("The server did not return both trained rainfall model outputs for each day.");
    }

    // Hide empty placeholder once user searches
    if (forecastEmptyState) forecastEmptyState.style.display = "none";

    // Keep only the selected place identity; current API weather is not a
    // rainfall-model output and should not be presented as one.
    if (forecastCurrentCard) {
      forecastCurrentCard.style.display = "flex";
      const place = document.createElement("strong");
      place.className = "current-loc-name";
      place.textContent = `Model location · ${loc.name || "Selected location"}`;
      const coords = document.createElement("span");
      coords.className = "current-loc-sub";
      coords.textContent = `Coordinates ${loc.latitude ?? "—"}°, ${loc.longitude ?? "—"}° · rainfall values below are model outputs`;
      const sourceNote = document.createElement("span");
      sourceNote.className = "current-loc-sub forecast-input-note";
      sourceNote.textContent = data.forecast_input_note || "";
      forecastCurrentCard.replaceChildren(place, coords);
      if (data.forecast_input_note) forecastCurrentCard.appendChild(sourceNote);
    }

    // 2. Render 7-Day Forecast Grid
    if (forecastDaysContainer) {
      forecastDaysContainer.innerHTML = "";
      days.forEach((day) => {
        // This panel shows only rainfall model outputs; never substitute the
        // WeatherAPI rainfall field when a model output is absent.
        const mlRain    = Number(day.model_rainfall_mm);
        const mlRainChance = Number(day.model_rain_chance_pct);

        const card = document.createElement("div");
        card.className = "forecast-day-card rainfall-model-day";
        card.innerHTML = `
          <div class="fday-header">
            <div class="fday-name">${day.day_name}</div>
            <div class="fday-date">${day.formatted_date}</div>
          </div>
          <div class="rain-model-day-amount">${mlRain.toFixed(1)} <span>mm</span></div>
          <div class="rain-model-day-label">Model rainfall</div>
          <div class="rain-model-day-chance">${mlRainChance.toFixed(1)}% <span>rain chance</span></div>
        `;
        forecastDaysContainer.appendChild(card);
      });
    }

    // 3. Render 7-Day Rainfall Prediction Panel, High-Res Chart & Detail Table
    // Rainfall analysis receives model values only.
    const mlDays = days.map((d) => ({
      ...d,
      precip_mm: Number(d.model_rainfall_mm),
      rain_chance_pct: Number(d.model_rain_chance_pct),
    }));
    renderRainfallAnalysis(mlDays);
  }

  function rainfallCategory(mm) {
    if (mm >= 50) return "Very Heavy Rain (model)";
    if (mm >= 25) return "Heavy Rain (model)";
    if (mm >= 7.5) return "Moderate Rain (model)";
    if (mm >= 2.5) return "Light Rain (model)";
    if (mm > 0) return "Low Rain (model)";
    return "No Rain (model)";
  }

  function renderRainfallAnalysis(days) {
    if (!forecastRainPanel) return;
    forecastRainPanel.style.display = "flex";

    const totalRain = days.reduce((sum, d) => sum + (d.precip_mm || 0), 0);
    const maxDay = days.reduce((prev, curr) => ((curr.precip_mm || 0) > (prev.precip_mm || 0) ? curr : prev), days[0] || {});
    const rainyDaysCount = days.filter((d) => Number(d.rain_chance_pct) >= 50).length;

    // 3a. Header Summary Pills
    if (rainSummaryPills) {
      rainSummaryPills.innerHTML = `
        <div class="rain-pill">
          <span class="rain-pill-val">${totalRain.toFixed(1)} mm</span>
          <span class="rain-pill-lbl">7-Day Total</span>
        </div>
        <div class="rain-pill">
          <span class="rain-pill-val">${maxDay.precip_mm != null ? `${Number(maxDay.precip_mm).toFixed(1)} mm (${maxDay.day_name.slice(0, 3)})` : "0.0 mm"}</span>
          <span class="rain-pill-lbl">Peak Rainfall Day</span>
        </div>
        <div class="rain-pill">
          <span class="rain-pill-val">${rainyDaysCount} / 7</span>
          <span class="rain-pill-lbl">Days with model chance ≥50%</span>
        </div>
      `;
    }

    // 3b. Draw Beautiful Canvas Graph
    drawRainfallGraph(days);

    // 3c. Populate Detailed Table
    if (rainTableBody) {
      rainTableBody.innerHTML = days.map((d) => {
        const mm = d.precip_mm || 0;
        let tagClass = "none";
        let impact = "Model predicts little or no rain.";

        if (mm >= 25.0) {
          tagClass = "heavy";
          impact = "High predicted rainfall; potential heavy runoff.";
        } else if (mm >= 7.5) {
          tagClass = "moderate";
          impact = "Model predicts substantial rainfall.";
        } else if (mm > 0) {
          tagClass = "light";
          impact = "Model predicts light rainfall.";
        }

        return `
          <tr>
            <td><strong>${d.day_name}</strong></td>
            <td>${d.formatted_date}</td>
            <td class="rain-vol-cell">🌧️ ${mm.toFixed(1)} mm</td>
            <td>${Number.isFinite(Number(d.rain_chance_pct)) ? `${Number(d.rain_chance_pct).toFixed(1)}%` : "—"}</td>
            <td>
              <span class="rain-tag ${tagClass}">${rainfallCategory(mm)}</span>
            </td>
            <td style="font-size: 10px; color: #94a3b8;">${impact}</td>
          </tr>
        `;
      }).join("");
    }
  }

  function drawRainfallGraph(days) {
    if (!rainChartCanvas) return;
    const ctx = rainChartCanvas.getContext("2d");
    if (!ctx) return;

    const dpr = window.devicePixelRatio || 1;
    const rect = rainChartCanvas.getBoundingClientRect();
    const width = rect.width || 800;
    const height = rect.height || 250;

    rainChartCanvas.width = width * dpr;
    rainChartCanvas.height = height * dpr;
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, width, height);

    const n = days.length;
    if (!n) return;

    const pad = { left: 48, right: 44, top: 40, bottom: 42 };
    const plotW = Math.max(1, width - pad.left - pad.right);
    const plotH = Math.max(1, height - pad.top - pad.bottom);
    const stepX = plotW / n;
    const chanceTop = pad.top + 8;
    const chanceBottom = pad.top + plotH * 0.53;
    const rainTop = chanceBottom + 28;
    const rainBottom = height - pad.bottom - 22;
    const xs = days.map((_, i) => pad.left + stepX * (i + 0.5));
    const rainValues = days.map((d) => Math.max(0, Number(d.precip_mm) || 0));
    const maxRain = Math.max(...rainValues, 0);
    const rawRainMax = Math.max(maxRain * 1.12, 0.1);
    const magnitude = Math.pow(10, Math.floor(Math.log10(rawRainMax)));
    const niceStep = [1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10].find((step) => step * magnitude >= rawRainMax) || 10;
    const rainAxisMax = niceStep * magnitude;
    const rainBandH = Math.max(1, rainBottom - rainTop);

    // Probability gets its own upper band; rainfall bars get a separate,
    // data-scaled lower band. This keeps drizzle visible without mixing units.
    ctx.font = "9px Inter, system-ui, sans-serif";
    ctx.textBaseline = "middle";
    ctx.textAlign = "right";
    [0, 50, 100].forEach((value) => {
      const y = chanceBottom - (value / 100) * (chanceBottom - chanceTop);
      ctx.strokeStyle = value === 0 ? "rgba(148,163,184,.2)" : "rgba(148,163,184,.1)";
      ctx.setLineDash(value === 0 ? [] : [3, 5]);
      ctx.beginPath();
      ctx.moveTo(pad.left, y);
      ctx.lineTo(width - pad.right, y);
      ctx.stroke();
      ctx.fillStyle = "#78879c";
      ctx.fillText(`${value}%`, width - 7, y);
    });
    ctx.setLineDash([]);

    [0, 0.5, 1].forEach((fraction) => {
      const y = rainBottom - fraction * rainBandH;
      const amount = rainAxisMax * fraction;
      ctx.strokeStyle = fraction === 0 ? "rgba(56,189,248,.25)" : "rgba(56,189,248,.1)";
      ctx.setLineDash(fraction === 0 ? [] : [2, 5]);
      ctx.beginPath();
      ctx.moveTo(pad.left, y);
      ctx.lineTo(width - pad.right, y);
      ctx.stroke();
      ctx.fillStyle = "#718399";
      ctx.textAlign = "right";
      ctx.fillText(`${amount < 1 ? amount.toFixed(1) : amount.toFixed(0)}`, pad.left - 8, y);
    });
    ctx.setLineDash([]);

    // Light vertical guides tie each day's probability to its rainfall bar.
    xs.forEach((x) => {
      ctx.strokeStyle = "rgba(148,163,184,.07)";
      ctx.setLineDash([2, 5]);
      ctx.beginPath();
      ctx.moveTo(x, chanceTop);
      ctx.lineTo(x, rainBottom);
      ctx.stroke();
    });
    ctx.setLineDash([]);

    // Rainfall bars, scaled to this forecast's actual model output range.
    days.forEach((day, i) => {
      const amount = rainValues[i];
      const x = xs[i];
      const barW = Math.min(34, Math.max(10, stepX * 0.34));
      const barH = amount > 0 ? Math.max(4, (amount / rainAxisMax) * rainBandH) : 0;
      const y = rainBottom - barH;
      if (barH > 0) {
        const gradient = ctx.createLinearGradient(0, y, 0, rainBottom);
        gradient.addColorStop(0, "#54d2f2");
        gradient.addColorStop(1, "rgba(56,189,248,.28)");
        ctx.fillStyle = gradient;
        ctx.beginPath();
        ctx.roundRect(x - barW / 2, y, barW, barH, [6, 6, 2, 2]);
        ctx.fill();

        ctx.font = "600 9px Inter, system-ui, sans-serif";
        ctx.textAlign = "center";
        ctx.textBaseline = "bottom";
        ctx.fillStyle = "#7bdcf5";
        ctx.fillText(amount < 10 ? amount.toFixed(1) : amount.toFixed(0), x, y - 4);
      }
    });

    // Smooth probability line and soft fill in its own chart band.
    const chanceValues = days.map((d) => Math.max(0, Math.min(100, Number(d.rain_chance_pct) || 0)));
    const points = chanceValues.map((chance, i) => ({
      x: xs[i],
      y: chanceBottom - (chance / 100) * (chanceBottom - chanceTop),
    }));
    const trace = () => {
      ctx.moveTo(points[0].x, points[0].y);
      for (let i = 1; i < points.length; i++) {
        const prev = points[i - 1];
        const point = points[i];
        const midX = (prev.x + point.x) / 2;
        const midY = (prev.y + point.y) / 2;
        ctx.quadraticCurveTo(prev.x, prev.y, midX, midY);
      }
      const last = points[points.length - 1];
      ctx.lineTo(last.x, last.y);
    };
    if (points.length > 1) {
      ctx.beginPath();
      trace();
      ctx.lineTo(points[points.length - 1].x, chanceBottom);
      ctx.lineTo(points[0].x, chanceBottom);
      ctx.closePath();
      const fill = ctx.createLinearGradient(0, chanceTop, 0, chanceBottom);
      fill.addColorStop(0, "rgba(192,132,252,.17)");
      fill.addColorStop(1, "rgba(192,132,252,.015)");
      ctx.fillStyle = fill;
      ctx.fill();

      ctx.beginPath();
      trace();
      ctx.strokeStyle = "#c084fc";
      ctx.lineWidth = 2.5;
      ctx.lineJoin = "round";
      ctx.lineCap = "round";
      ctx.stroke();
    }

    points.forEach((point, i) => {
      ctx.beginPath();
      ctx.arc(point.x, point.y, 4, 0, Math.PI * 2);
      ctx.fillStyle = "#d8a8ff";
      ctx.fill();
      ctx.lineWidth = 2;
      ctx.strokeStyle = "#101827";
      ctx.stroke();

      const label = `${chanceValues[i].toFixed(0)}%`;
      ctx.font = "600 9px Inter, system-ui, sans-serif";
      const labelWidth = ctx.measureText(label).width;
      const labelY = Math.max(chanceTop + 10, point.y - 11);
      ctx.fillStyle = "rgba(16,24,39,.92)";
      ctx.beginPath();
      ctx.roundRect(point.x - labelWidth / 2 - 5, labelY - 7, labelWidth + 10, 14, 7);
      ctx.fill();
      ctx.fillStyle = "#ead8ff";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(label, point.x, labelY);
    });

    // Compact legend and day labels.
    ctx.textBaseline = "middle";
    ctx.textAlign = "left";
    ctx.font = "600 9px Inter, system-ui, sans-serif";
    ctx.fillStyle = "#51c9ee";
    ctx.beginPath();
    ctx.roundRect(pad.left, 13, 10, 8, 2);
    ctx.fill();
    ctx.fillStyle = "#cbd5e1";
    ctx.fillText("Model rainfall · mm", pad.left + 16, 17);
    const secondLegendX = Math.min(width - 135, pad.left + 145);
    ctx.fillStyle = "#c084fc";
    ctx.beginPath();
    ctx.arc(secondLegendX, 17, 3.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = "#cbd5e1";
    ctx.fillText("Rain chance · %", secondLegendX + 9, 17);

    days.forEach((day, i) => {
      ctx.textAlign = "center";
      ctx.textBaseline = "top";
      ctx.font = "600 10px Inter, system-ui, sans-serif";
      ctx.fillStyle = "#b9c5d4";
      ctx.fillText((day.day_name || "").slice(0, 3), xs[i], height - 29);
      ctx.font = "8px Inter, system-ui, sans-serif";
      ctx.fillStyle = "#75849a";
      ctx.fillText((day.formatted_date || "").split(",")[0], xs[i], height - 15);
    });

  }

  function toggleForecastView(show) {
    if (!weatherForecastView || !fireDashboardView) return;
    document.body.classList.toggle("rainfall-mode", show);
    fireDashboardView.style.display = show ? "none" : "flex";
    weatherForecastView.style.display = show ? "flex" : "none";
    fireDashboardView.inert = show;
    weatherForecastView.inert = !show;
    if (pageEyebrow) pageEyebrow.textContent = show ? "TRAINED MODEL OUTPUTS · GLOBAL ERA5 TRAINING" : "NASA FIRMS · MODIS NRT · GLOBAL";
    if (pageTitle) pageTitle.textContent = show ? "Rainfall outlook" : "Fire intelligence";
    if (pageSubtitle) pageSubtitle.textContent = show ? "Seven-day rainfall amount and probability from your trained models" : "Satellite detections and experimental spread screening";
    if (openWeatherForecastBtn) openWeatherForecastBtn.classList.toggle("active", show);
    if (railWeatherForecastBtn) {
      railWeatherForecastBtn.classList.toggle("active", show);
      railWeatherForecastBtn.setAttribute("aria-current", show ? "page" : "false");
    }
    if (railFireDashboardBtn) {
      railFireDashboardBtn.classList.toggle("active", !show);
      railFireDashboardBtn.setAttribute("aria-current", show ? "false" : "page");
    }
    if (show) {
      // Show results only after an explicit user submission.
      if (weatherSearchInput) window.setTimeout(() => weatherSearchInput.focus(), 0);
    } else {
      if (map) {
        setTimeout(() => map.invalidateSize(), 50);
      }
    }
  }

  function dismissLanding(openRainfall, focusSpread = false) {
    if (!landingView || !document.body.classList.contains("landing-mode")) {
      toggleForecastView(openRainfall);
      return;
    }
    landingView.classList.add("is-leaving");
    window.setTimeout(() => {
      document.body.classList.remove("landing-mode");
      landingView.style.display = "none";
      landingView.classList.remove("is-leaving");
      document.querySelector(".sidebar")?.removeAttribute("inert");
      document.querySelector(".topbar")?.removeAttribute("inert");
      toggleForecastView(openRainfall);
      window.scrollTo({ top: 0, behavior: "smooth" });
      if (focusSpread) window.setTimeout(() => document.getElementById("multi-select-toggle")?.focus(), 80);
      if (!openRainfall) window.setTimeout(() => map.invalidateSize(), 80);
    }, 300);
  }

  ["landing-nav-fire", "landing-open-fire", "feature-open-fire", "landing-footer-open"].forEach((id) => {
    document.getElementById(id)?.addEventListener("click", () => dismissLanding(false));
  });
  ["landing-open-rain", "feature-open-rain"].forEach((id) => {
    document.getElementById(id)?.addEventListener("click", () => dismissLanding(true));
  });
  document.getElementById("feature-open-spread")?.addEventListener("click", () => dismissLanding(false, true));

  if (openWeatherForecastBtn) {
    openWeatherForecastBtn.addEventListener("click", () => {
      const isVisible = weatherForecastView && weatherForecastView.style.display !== "none";
      toggleForecastView(!isVisible);
    });
  }

  if (railWeatherForecastBtn) {
    railWeatherForecastBtn.addEventListener("click", () => toggleForecastView(true));
  }

  if (railFireDashboardBtn) {
    railFireDashboardBtn.addEventListener("click", () => toggleForecastView(false));
  }

  if (closeForecastBtn) {
    closeForecastBtn.addEventListener("click", () => {
      toggleForecastView(false);
    });
  }

  if (weatherSearchBtn && weatherSearchInput) {
    const triggerSearch = () => {
      const val = weatherSearchInput.value.trim();
      if (!val) {
        alert("Please enter a place, city, or forest name to predict weather.");
        weatherSearchInput.focus();
        return;
      }
      void load7DayWeather(val);
    };

    weatherSearchBtn.addEventListener("click", triggerSearch);

    weatherSearchInput.addEventListener("keydown", (e) => {
      if (e.key === "Enter") {
        triggerSearch();
      }
    });
  }

  quickChips.forEach((chip) => {
    chip.addEventListener("click", () => {
      const loc = chip.getAttribute("data-loc");
      if (loc) {
        if (weatherSearchInput) weatherSearchInput.value = loc;
        weatherSearchInput?.focus();
      }
    });
  });

  // Initialize
  void loadSummary();
  void loadViewport();
})();
