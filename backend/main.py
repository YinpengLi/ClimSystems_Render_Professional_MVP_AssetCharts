from __future__ import annotations

import io
import os
import json
import zipfile
import hashlib
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from shapely.geometry import Point, LineString, Polygon, mapping, shape
from lxml import etree
import shapefile  # pyshp (pure python)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
UPLOAD_DIR = os.path.join(DATA_DIR, "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

OFFICE_CSV = os.path.join(DATA_DIR, "OFFICE_Data_Change_Score.csv")
PORTFOLIO_XLSX = os.path.join(DATA_DIR, "Physical_risk_RFP_model_portfolio.xlsx")

app = FastAPI(title="ClimSystems MVP (Render)", version="2.0")

# Frontend
FRONTEND_DIR = os.path.join(os.path.dirname(BASE_DIR), "frontend")
app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")

@app.get("/", response_class=HTMLResponse)
def index():
    p = os.path.join(FRONTEND_DIR, "index.html")
    with open(p, "r", encoding="utf-8") as f:
        return f.read()

@app.get("/health")
def health():
    return {"status": "ok", "service": "ClimSystems MVP (Render)"}

# ------------------ helpers ------------------

def stable_hash(obj: Any) -> str:
    b = json.dumps(obj, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(b).hexdigest()[:16]

def load_office_df() -> pd.DataFrame:
    if not os.path.exists(OFFICE_CSV):
        raise HTTPException(status_code=500, detail="OFFICE CSV missing: backend/data/OFFICE_Data_Change_Score.csv")
    df = pd.read_csv(OFFICE_CSV)
    for c in ["Year", "Percentile", "Scenario"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce").astype("Int64")
    if "Value" in df.columns:
        df["Value"] = pd.to_numeric(df["Value"], errors="coerce")
    return df

def load_portfolio_df() -> pd.DataFrame:
    if not os.path.exists(PORTFOLIO_XLSX):
        raise HTTPException(status_code=500, detail="Portfolio XLSX missing: backend/data/Physical_risk_RFP_model_portfolio.xlsx")
    return pd.read_excel(PORTFOLIO_XLSX, sheet_name=0)

def _coords(text: str) -> List[Tuple[float, float]]:
    coords: List[Tuple[float, float]] = []
    for chunk in text.strip().split():
        parts = chunk.split(",")
        if len(parts) >= 2:
            lon = float(parts[0]); lat = float(parts[1])
            coords.append((lon, lat))
    return coords

def parse_kmz_to_features(kmz_bytes: bytes) -> Dict[str, Any]:
    with io.BytesIO(kmz_bytes) as bio:
        with zipfile.ZipFile(bio, "r") as z:
            kml_names = [n for n in z.namelist() if n.lower().endswith(".kml")]
            if not kml_names:
                raise HTTPException(status_code=400, detail="KMZ contains no KML.")
            kml_data = z.read(kml_names[0])

    root = etree.fromstring(kml_data)
    ns = {"kml": "http://www.opengis.net/kml/2.2"}
    placemarks = root.findall(".//kml:Placemark", namespaces=ns)

    features: List[Dict[str, Any]] = []
    for pm in placemarks:
        name_el = pm.find("kml:name", namespaces=ns)
        name = name_el.text.strip() if name_el is not None and name_el.text else "KMZ Feature"

        pt = pm.find(".//kml:Point/kml:coordinates", namespaces=ns)
        if pt is not None and pt.text:
            xy = _coords(pt.text)
            if xy:
                geom = Point(xy[0][0], xy[0][1])
                features.append({"type":"Feature","properties":{"name":name,"geom_type":"Point"},"geometry":mapping(geom)})
                continue

        ls = pm.find(".//kml:LineString/kml:coordinates", namespaces=ns)
        if ls is not None and ls.text:
            xy = _coords(ls.text)
            if len(xy) >= 2:
                geom = LineString(xy)
                features.append({"type":"Feature","properties":{"name":name,"geom_type":"LineString"},"geometry":mapping(geom)})
                continue

        poly = pm.find(".//kml:Polygon//kml:outerBoundaryIs//kml:LinearRing/kml:coordinates", namespaces=ns)
        if poly is not None and poly.text:
            xy = _coords(poly.text)
            if len(xy) >= 3:
                geom = Polygon(xy)
                features.append({"type":"Feature","properties":{"name":name,"geom_type":"Polygon"},"geometry":mapping(geom)})
                continue

    if not features:
        raise HTTPException(status_code=400, detail="No supported geometries found in KMZ.")
    return {"type":"FeatureCollection","features":features}

def read_shapefile_zip_to_features(zip_bytes: bytes) -> Dict[str, Any]:
    with io.BytesIO(zip_bytes) as bio:
        with zipfile.ZipFile(bio, "r") as z:
            names = z.namelist()
            shp = next((n for n in names if n.lower().endswith(".shp")), None)
            shx = next((n for n in names if n.lower().endswith(".shx")), None)
            dbf = next((n for n in names if n.lower().endswith(".dbf")), None)
            if not (shp and shx and dbf):
                raise HTTPException(status_code=400, detail="ZIP must contain .shp, .shx, .dbf")
            shp_bytes = z.read(shp); shx_bytes = z.read(shx); dbf_bytes = z.read(dbf)

    r = shapefile.Reader(shp=io.BytesIO(shp_bytes), shx=io.BytesIO(shx_bytes), dbf=io.BytesIO(dbf_bytes))
    fields = [f[0] for f in r.fields[1:]]
    feats: List[Dict[str, Any]] = []
    for sr in r.iterShapeRecords():
        attrs = dict(zip(fields, sr.record))
        geom = sr.shape.__geo_interface__
        if geom.get("type") != "LineString":
            continue
        line = shape(geom)
        length_km_est = float(line.length * 111.0)  # MVP estimate only
        props = {k: (None if v == "" else v) for k, v in attrs.items()}
        props["segment_length_km_est"] = length_km_est
        feats.append({"type":"Feature","properties":props,"geometry":geom})
    if not feats:
        raise HTTPException(status_code=400, detail="No LineString features found.")
    return {"type":"FeatureCollection","features":feats}

def deterministic_mock_value(lon: float, lat: float, indicator: str, year: int, scenario: str, percentile: int) -> float:
    seed = int(hashlib.md5(f"{lon:.5f}|{lat:.5f}|{indicator}|{year}|{scenario}|{percentile}".encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)
    base = (abs(lat) % 10) / 10.0 + (abs(lon) % 10) / 20.0
    jitter = float(rng.normal(0, 0.08))
    trend = (year - 2005) / 100.0
    scen = (int(str(scenario)[-2:]) % 7) / 10.0 if str(scenario).isdigit() else 0.2
    pct = (percentile - 50) / 100.0
    return float(max(0.0, base + jitter + trend + scen + pct))

# ------------------ Office (real CSV) ------------------

@app.get("/api/office/filters")
def office_filters():
    df = load_office_df()

    def uniq(col: str):
        if col not in df.columns: return []
        vals = df[col].dropna().unique().tolist()
        try: return sorted(vals)
        except Exception: return sorted([str(v) for v in vals])

    units = {}
    if "Indicator" in df.columns and "Units" in df.columns:
        try: units = df.groupby("Indicator")["Units"].first().dropna().to_dict()
        except Exception: units = {}

    return {
        "perils": uniq("Peril"),
        "indicators": uniq("Indicator"),
        "states": uniq("State"),
        "years": uniq("Year"),
        "percentiles": uniq("Percentile"),
        "scenarios": uniq("Scenario"),
        "units_by_indicator": units,
    }

@app.get("/api/office/points")
def office_points(indicator: str, peril: str, year: int, percentile: int, scenario: int, state: Optional[str] = None):
    df = load_office_df()
    q = df[
        (df["Indicator"] == indicator) &
        (df["Peril"] == peril) &
        (df["Year"].astype(int) == int(year)) &
        (df["Percentile"].astype(int) == int(percentile)) &
        (df["Scenario"].astype(int) == int(scenario))
    ]
    if state: q = q[q["State"] == state]
    if q.empty: return {"type":"FeatureCollection","features":[]}

    gcols = ["Store_No","Store_Name","Brand","State","Address","Latitude","Longitude"]
    g = q.groupby(gcols, as_index=False)["Value"].mean()
    feats = []
    for _, r in g.iterrows():
        try:
            lon, lat = float(r["Longitude"]), float(r["Latitude"])
        except Exception:
            continue
        feats.append({
            "type":"Feature",
            "properties":{
                "store_no": str(r["Store_No"]),
                "store_name": r["Store_Name"],
                "brand": r["Brand"],
                "state": r["State"],
                "address": r["Address"],
                "value": float(r["Value"]) if pd.notna(r["Value"]) else None,
            },
            "geometry": mapping(Point(lon, lat)),
        })
    return {"type":"FeatureCollection","features":feats}

@app.get("/api/office/summary")
def office_summary(indicator: str, peril: str, year: int, percentile: int, scenario: int, state: Optional[str] = None):
    df = load_office_df()
    q = df[
        (df["Indicator"] == indicator) &
        (df["Peril"] == peril) &
        (df["Year"].astype(int) == int(year)) &
        (df["Percentile"].astype(int) == int(percentile)) &
        (df["Scenario"].astype(int) == int(scenario))
    ]
    if state: q = q[q["State"] == state]
    vals = q["Value"].dropna().astype(float) if "Value" in q.columns else pd.Series([], dtype=float)
    if vals.empty: return {"count": 0}
    return {
        "count": int(vals.shape[0]),
        "mean": float(vals.mean()),
        "p50": float(vals.quantile(0.5)),
        "p90": float(vals.quantile(0.9)),
        "min": float(vals.min()),
        "max": float(vals.max()),
    }

@app.get("/api/office/top_assets")
def office_top_assets(indicator: str, peril: str, year: int, percentile: int, scenario: int, n: int = 15, state: Optional[str] = None):
    df = load_office_df()
    q = df[
        (df["Indicator"] == indicator) &
        (df["Peril"] == peril) &
        (df["Year"].astype(int) == int(year)) &
        (df["Percentile"].astype(int) == int(percentile)) &
        (df["Scenario"].astype(int) == int(scenario))
    ]
    if state: q = q[q["State"] == state]
    if q.empty: return []
    gcols = ["Store_No","Store_Name","Brand","State","Address","Latitude","Longitude"]
    g = q.groupby(gcols, as_index=False)["Value"].mean().sort_values("Value", ascending=False).head(int(n))
    return g.to_dict(orient="records")

@app.get("/api/office/export_csv")
def office_export_csv(indicator: str, peril: str, year: int, percentile: int, scenario: int, state: Optional[str] = None):
    df = load_office_df()
    q = df[
        (df["Indicator"] == indicator) &
        (df["Peril"] == peril) &
        (df["Year"].astype(int) == int(year)) &
        (df["Percentile"].astype(int) == int(percentile)) &
        (df["Scenario"].astype(int) == int(scenario))
    ]
    if state: q = q[q["State"] == state]
    buf = io.StringIO()
    q.to_csv(buf, index=False)
    buf.seek(0)
    filename = f"office_export_{peril}_{indicator}_{year}_S{scenario}_P{percentile}.csv".replace(" ", "_")
    return StreamingResponse(iter([buf.getvalue()]), media_type="text/csv",
                             headers={"Content-Disposition": f'attachment; filename="{filename}"'})

# ------------------ Portfolio (real Excel) ------------------

@app.get("/api/portfolio/preview")
def portfolio_preview(limit: int = 50):
    df = load_portfolio_df()
    return {"columns": df.columns.tolist(), "rows": df.head(int(limit)).to_dict(orient="records"), "count": int(df.shape[0])}

# ------------------ Uploads (KMZ + Line ZIP) ------------------

@app.post("/api/upload/kmz")
async def upload_kmz(file: UploadFile = File(...)):
    b = await file.read()
    fc = parse_kmz_to_features(b)
    uid = stable_hash(fc)
    name = f"kmz_{uid}.geojson"
    with open(os.path.join(UPLOAD_DIR, name), "w", encoding="utf-8") as f:
        json.dump(fc, f)
    return {"upload_name": name, "feature_count": len(fc["features"])}

@app.post("/api/upload/linezip")
async def upload_linezip(file: UploadFile = File(...)):
    b = await file.read()
    fc = read_shapefile_zip_to_features(b)
    uid = stable_hash({"n": len(fc["features"])})
    name = f"line_{uid}.geojson"
    with open(os.path.join(UPLOAD_DIR, name), "w", encoding="utf-8") as f:
        json.dump(fc, f)
    return {"upload_name": name, "segment_count": len(fc["features"])}

@app.get("/api/uploads")
def list_uploads():
    return {"uploads": sorted([fn for fn in os.listdir(UPLOAD_DIR) if fn.endswith(".geojson")])}

@app.get("/api/uploads/{upload_name}")
def get_upload(upload_name: str):
    path = os.path.join(UPLOAD_DIR, upload_name)
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="Upload not found")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

@app.get("/api/mock/geom_scores")
def mock_geom_scores(upload_name: str, indicator: str, peril: str, year: int, percentile: int, scenario: str):
    fc = get_upload(upload_name)
    out = []
    for feat in fc.get("features", []):
        geom = feat.get("geometry", {})
        gt = geom.get("type")
        try:
            if gt == "Point":
                lon, lat = geom["coordinates"][0], geom["coordinates"][1]
                centroid = Point(lon, lat)
            elif gt in ("LineString","Polygon"):
                centroid = shape(geom).centroid
            else:
                continue
        except Exception:
            continue
        lon, lat = float(centroid.x), float(centroid.y)
        val = deterministic_mock_value(lon, lat, indicator, int(year), str(scenario), int(percentile))
        props = dict(feat.get("properties", {}))
        props.update({"value": val, "indicator": indicator, "peril": peril, "year": int(year), "percentile": int(percentile), "scenario": str(scenario)})
        out.append({"type":"Feature","properties":props,"geometry":geom})
    return {"type":"FeatureCollection","features":out}

@app.get("/api/mock/linear_rollup")
def mock_linear_rollup(upload_name: str, indicator: str, year: int, percentile: int, scenario: str):
    fc = get_upload(upload_name)
    segs = []
    for feat in fc.get("features", []):
        geom = feat.get("geometry", {})
        if geom.get("type") != "LineString":
            continue
        centroid = shape(geom).centroid
        lon, lat = float(centroid.x), float(centroid.y)
        val = deterministic_mock_value(lon, lat, indicator, int(year), str(scenario), int(percentile))
        props = dict(feat.get("properties", {}))
        length_km = float(props.get("segment_length_km_est") or 0.0)
        segs.append({"segment_id": props.get("segment_id") or props.get("LID") or None, "value": val, "length_km": length_km})
    if not segs:
        return {"count": 0}
    total_len = sum(s["length_km"] for s in segs if s["length_km"] > 0)
    roll = float(np.mean([s["value"] for s in segs])) if total_len <= 0 else float(sum(s["value"]*s["length_km"] for s in segs)/total_len)
    top = sorted(segs, key=lambda x: x["value"], reverse=True)[:15]
    return {"count": len(segs), "length_km_total_est": float(total_len), "length_weighted_value": roll, "top_segments": top}


# ------------------ Asset-level APIs (Office CSV) ------------------

@app.get("/api/office/assets")
def office_assets(peril: Optional[str] = None, scenario: Optional[int] = None, percentile: Optional[int] = None, year: Optional[int] = None):
    """List unique assets (stores) available for selection."""
    df = load_office_df()
    q = df
    if peril:
        q = q[q["Peril"] == peril]
    if scenario is not None:
        q = q[q["Scenario"].astype(int) == int(scenario)]
    if percentile is not None:
        q = q[q["Percentile"].astype(int) == int(percentile)]
    if year is not None:
        q = q[q["Year"].astype(int) == int(year)]

    cols = ["Store_No","Store_Name","Brand","State","Address","Latitude","Longitude"]
    q = q[cols].drop_duplicates()
    q = q.sort_values(["Brand","State","Store_Name"], kind="mergesort")
    return q.to_dict(orient="records")


@app.get("/api/office/asset_timeseries")
def office_asset_timeseries(store_no: str, peril: str, indicator: str, scenario: int, percentile: int):
    """Return timeseries of a single indicator across available years for one asset."""
    df = load_office_df()
    q = df[
        (df["Store_No"].astype(str) == str(store_no)) &
        (df["Peril"] == peril) &
        (df["Indicator"] == indicator) &
        (df["Scenario"].astype(int) == int(scenario)) &
        (df["Percentile"].astype(int) == int(percentile))
    ]
    if q.empty:
        return {"store_no": str(store_no), "series": [], "unit": None}

    unit = None
    if "Units" in q.columns:
        try:
            unit = q["Units"].dropna().iloc[0]
        except Exception:
            unit = None

    g = q.groupby(["Year"], as_index=False)["Value"].mean().sort_values("Year")
    series = [{"year": int(r["Year"]), "value": float(r["Value"]) if r["Value"]==r["Value"] else None} for _, r in g.iterrows()]

    # location for map
    meta_cols = ["Store_No","Store_Name","Brand","State","Address","Latitude","Longitude"]
    meta = q[meta_cols].drop_duplicates().iloc[0].to_dict()
    for k in ["Latitude","Longitude"]:
        try:
            meta[k] = float(meta[k])
        except Exception:
            meta[k] = None
    meta["Store_No"] = str(meta["Store_No"])

    return {"store": meta, "series": series, "unit": unit}


@app.get("/api/office/asset_indicator_snapshot")
def office_asset_indicator_snapshot(store_no: str, peril: str, year: int, scenario: int, percentile: int):
    """Return all indicators for one asset at a specific year (for bar + radar)."""
    df = load_office_df()
    q = df[
        (df["Store_No"].astype(str) == str(store_no)) &
        (df["Peril"] == peril) &
        (df["Year"].astype(int) == int(year)) &
        (df["Scenario"].astype(int) == int(scenario)) &
        (df["Percentile"].astype(int) == int(percentile))
    ]
    if q.empty:
        return {"store_no": str(store_no), "year": int(year), "rows": [], "units": {}}

    # average in case duplicates exist
    g = q.groupby(["Indicator"], as_index=False)["Value"].mean().sort_values("Value", ascending=False)
    units = {}
    if "Units" in q.columns:
        try:
            units = q.groupby("Indicator")["Units"].first().dropna().to_dict()
        except Exception:
            units = {}

    rows = [{"indicator": r["Indicator"], "value": float(r["Value"]) if r["Value"]==r["Value"] else None} for _, r in g.iterrows()]

    # store meta
    meta_cols = ["Store_No","Store_Name","Brand","State","Address","Latitude","Longitude"]
    meta = q[meta_cols].drop_duplicates().iloc[0].to_dict()
    for k in ["Latitude","Longitude"]:
        try:
            meta[k] = float(meta[k])
        except Exception:
            meta[k] = None
    meta["Store_No"] = str(meta["Store_No"])

    return {"store": meta, "year": int(year), "rows": rows, "units": units}


@app.get("/api/office/asset_radar")
def office_asset_radar(store_no: str, peril: str, scenario: int, percentile: int, baseline_year: int = 2005, compare_year: int = 2050, top_n: int = 12):
    """Radar payload comparing baseline vs a chosen year for the same asset + peril."""
    base = office_asset_indicator_snapshot(store_no, peril, baseline_year, scenario, percentile)
    comp = office_asset_indicator_snapshot(store_no, peril, compare_year, scenario, percentile)

    # Build label set from both years
    bmap = {r["indicator"]: r["value"] for r in base.get("rows", [])}
    cmap = {r["indicator"]: r["value"] for r in comp.get("rows", [])}

    # Rank indicators by compare year value (fallback baseline)
    all_inds = sorted(set(list(bmap.keys()) + list(cmap.keys())))
    ranked = sorted(all_inds, key=lambda k: (cmap.get(k) if cmap.get(k) is not None else (bmap.get(k) if bmap.get(k) is not None else -1)), reverse=True)
    ranked = ranked[: max(3, int(top_n))]

    labels = ranked
    base_vals = [bmap.get(k) for k in labels]
    comp_vals = [cmap.get(k) for k in labels]

    units = {}
    units.update(base.get("units", {}) or {})
    units.update(comp.get("units", {}) or {})

    return {
        "store": comp.get("store") or base.get("store"),
        "peril": peril,
        "scenario": int(scenario),
        "percentile": int(percentile),
        "baseline_year": int(baseline_year),
        "compare_year": int(compare_year),
        "labels": labels,
        "baseline": base_vals,
        "compare": comp_vals,
        "units": units,
    }

# ------------------ Insights (facts-only) ------------------

@app.post("/api/insights")
async def insights(payload: Dict[str, Any]):
    mode = payload.get("mode")
    if mode == "office":
        s = payload.get("summary", {})
        if not s or s.get("count", 0) == 0:
            return {"text":"No data available for the selected filters."}
        indicator = payload.get("indicator",""); peril = payload.get("peril","")
        year = payload.get("year",""); scenario = payload.get("scenario",""); percentile = payload.get("percentile","")
        unit = payload.get("unit") or ""
        return {"text": (
            f"{peril} / {indicator} ({unit}) — Year {year}, Scenario {scenario}, P{percentile}. "
            f"Mean {s['mean']:.3f} (P50 {s['p50']:.3f}; P90 {s['p90']:.3f}). "
            f"Range {s['min']:.3f}–{s['max']:.3f}. "
            "Use the map and Top Assets list to identify hotspots and prioritise follow-up."
        )}
    if mode == "geom":
        vals = [v for v in (payload.get("values") or []) if isinstance(v,(int,float))]
        if not vals:
            return {"text":"No numeric results to summarise for the uploaded geometry."}
        return {"text": (
            f"Uploaded geometry summary (mock): {len(vals)} features scored. "
            f"Mean {float(np.mean(vals)):.3f}; max {float(np.max(vals)):.3f}. "
            "In production, these will be sourced from the ClimSystems API with dataset/method versioning."
        )}
    if mode == "linear":
        r = payload.get("rollup") or {}
        if r.get("count",0)==0:
            return {"text":"No line segments available to summarise."}
        return {"text": (
            f"Linear asset summary (mock): {r['count']} segments; "
            f"total length (est) {r.get('length_km_total_est',0):.1f} km; "
            f"length-weighted value {r.get('length_weighted_value',0):.3f}. "
            "Review top segments to prioritise investigation."
        )}
    return {"text":"Unsupported insight mode."}
