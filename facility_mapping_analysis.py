"""
Facility Mapping Scenario Analysis
MAP 1: MHC→DH upgrades, HC→MHC upgrades
MAP 2: HC→HP downgrades
"""

import pandas as pd
import numpy as np
import math

# ── CONFIG ──────────────────────────────────────────────────────────────────
LAST_3_YEARS = [2023, 2024, 2025]
ROAD_FACTOR  = 1.3      # straight-line → road distance multiplier (fallback)
OUTPUT_FILE  = "facility_mapping_results.xlsx"

# Distance thresholds in km (30 min = 20 km, 2 hrs = 80 km at 40 km/h)
EXCL_KM  = 20   # exclusion: ≤20 km from DH/L2TH/MHC → stay HC
REMOTE_KM = 80  # remote threshold: ≥80 km → A2 scenario

# ── HELPERS ─────────────────────────────────────────────────────────────────
def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371
    dlat, dlon = math.radians(lat2-lat1), math.radians(lon2-lon1)
    a = math.sin(dlat/2)**2 + math.cos(math.radians(lat1))*math.cos(math.radians(lat2))*math.sin(dlon/2)**2
    return R * 2 * math.asin(math.sqrt(a))

def road_km(lat1, lon1, lat2, lon2):
    """Estimated road distance: haversine × road factor"""
    return haversine_km(lat1, lon1, lat2, lon2) * ROAD_FACTOR

# ── 1. FACILITY COORDINATES ──────────────────────────────────────────────────
xl = pd.read_excel("Health Facility/Facility GIS_.xlsx", sheet_name=None)
hc_gis   = xl["HC"].copy()
hp_gis   = xl["HP"].copy()
hosp_gis = xl["HOSP"].copy()
hc_ref   = xl["HC Referral"].copy().rename(columns={"Health center": "name"})

# Standardise column names
hc_gis  = hc_gis.rename(columns={"Health center": "name"})
hp_gis  = hp_gis.rename(columns={"Facility Name": "name"})
hosp_gis = hosp_gis.rename(columns={"Hospital Name": "name", "Province name": "Province", "District name": "District"})

# All 11 MHC coordinates (GIS file + user-supplied)
MHC_COORDS = pd.DataFrame([
    {"name": "Bigogwe MHC",                  "lat": -1.624677, "lon": 29.424025},
    {"name": "Gatenga MHC",                  "lat": -1.980340, "lon": 30.091533},
    {"name": "Rutare (Gicumbi) MHC",         "lat": -1.730887, "lon": 30.176516},
    {"name": "Remera (Gasabo) MHC",          "lat": -1.959463, "lon": 30.107035},
    {"name": "Ngeruka MHC",                  "lat": -2.333818, "lon": 30.102522},
    {"name": "Gikonko (Gisagara) MHC",       "lat": -2.484348, "lon": 29.855369},
    {"name": "Bweyeye MHC",                  "lat": -2.617607, "lon": 29.213743},
    {"name": "Nyabitimbo MHC",               "lat": -2.559985, "lon": 29.070170},
    {"name": "Kanyinya MHC",                 "lat": -1.916857, "lon": 30.005198},
    {"name": "Nyarurenzi MHC",               "lat": -2.050492, "lon": 30.051860},
    {"name": "Mahama refugee camp II MHC",   "lat": -2.314870, "lon": 30.842598},
])

# HC → assigned referral hospital lookup (from HC Referral sheet)
hc_ref_lookup = dict(zip(hc_ref["name"], hc_ref["Hospital"]))

# Hospitals (DH, L2TH, PH, RH) – exclude specialized/mental health
HOSP_TYPES = ["District Hospital", "Level II Teaching Hospital",
              "Provincial Hospital", "Referral"]
hosp_gis["Type"] = hosp_gis["Type"].fillna("")
hosp_ref = hosp_gis[hosp_gis["Type"].isin(HOSP_TYPES)].copy()
print(f"Reference hospitals (DH/L2TH/PH/RH): {len(hosp_ref)}")

# ── 2. HMIS: annual OPD + Deliveries ────────────────────────────────────────
DE_MAP = {"T6H8cO1Tr5t": "OPD_new", "o73Sit5drOc": "OPD_old", "TWmX6JS19hO": "Deliveries"}

df = pd.read_parquet("df_final_opd.parquet")
df["period"] = pd.to_datetime(df["period"], errors="coerce")
df["year"]   = df["period"].dt.year
df["indicator"] = df["dataElement"].map(DE_MAP)

# 3-year window
df3 = df[df["year"].isin(LAST_3_YEARS) & df["indicator"].notna()].copy()

# Annual totals per facility
annual = (df3.groupby(["name", "facility_category", "year", "indicator"])["value"]
            .sum().reset_index()
            .pivot_table(index=["name","facility_category","year"],
                         columns="indicator", values="value", fill_value=0)
            .reset_index())
annual.columns.name = None
annual["OPD_total"] = annual.get("OPD_new", 0) + annual.get("OPD_old", 0)

# Mean over last 3 years
avg = (annual.groupby(["name","facility_category"])[["OPD_total","Deliveries"]]
             .mean().round(0).reset_index())

print(f"Facilities with HMIS data: {avg['name'].nunique()}")

# Sub-district lookup from HMIS parquet (used to tag each facility)
fac_sub_lookup = (df.dropna(subset=["name","sub_district"])
                    [["name","sub_district"]].drop_duplicates(subset=["name"])
                    .set_index("name")["sub_district"].to_dict())

# ── 3. DISTANCE: each HC → nearest DH/L2TH/MHC ─────────────────────────────
import geopandas as gpd

# Load GeoPackage actual road distances (HC → referral hospital)
gpkg_path = "shapefiles/HC_to_hospital/Health_centers_to_Hospitals.gpkg"
gdf_roads = gpd.read_file(gpkg_path)
gdf_roads["dist_km"] = gdf_roads["Dist_hosp"] / 1000.0
# Lookup: HC_Name → (referral_hospital, actual_road_km)
gpkg_lookup = gdf_roads.set_index("HC_Name")[["Hosp_name","dist_km"]].to_dict("index")
print(f"GeoPackage road distances loaded: {len(gpkg_lookup)} HCs")

# Correct referral hospitals for each MHC (GIS "CS" name → HMIS "MHC" referral)
# Bigogwe corrected by user (GeoPackage wrongly shows Ruhengeri RH)
MHC_REFERRAL = {
    "Bigogwe MHC":                "Shyira DH",
    "Gatenga MHC":                "Nyarugenge DH",
    "Rutare (Gicumbi) MHC":      "Byumba DH",
    "Remera (Gasabo) MHC":       "Kibagabaga DH",
    "Ngeruka MHC":                "Nyamata DH",
    "Gikonko (Gisagara) MHC":    "Gakoma DH",
    "Bweyeye MHC":               "Bushenge PH",
    "Nyabitimbo MHC":            "Mibilizi DH",
    "Kanyinya MHC":              "Muhima DH",
    "Nyarurenzi MHC":            "Muhima DH",
    "Mahama refugee camp II MHC": "Kirehe DH",
}

# Hospital coordinates for referral distance calculation (haversine fallback)
hosp_coord_lookup = (hosp_gis
    .rename(columns={"Hospital Name": "name"})
    .dropna(subset=["Latitude", "Longitude"])
    .set_index("name")[["Latitude", "Longitude"]]
    .to_dict("index"))

def referral_dist_km(lat, lon, referral_hospital, gis_name=None):
    """
    Return road distance (km) from a facility to its assigned referral hospital.
    Uses GeoPackage distance if the GeoPackage hospital matches; otherwise haversine × road factor.
    """
    if gis_name and gis_name in gpkg_lookup:
        gpkg = gpkg_lookup[gis_name]
        if gpkg["Hosp_name"] == referral_hospital:
            return round(gpkg["dist_km"], 1)
    # Fallback: haversine × road factor
    if referral_hospital in hosp_coord_lookup:
        h = hosp_coord_lookup[referral_hospital]
        return round(road_km(lat, lon, h["Latitude"], h["Longitude"]), 1)
    return None

# Build coordinate lookup: name → (lat, lon)
def build_coord_lookup(df_gis, name_col="name"):
    return df_gis.dropna(subset=["Latitude","Longitude"]).set_index(name_col)[["Latitude","Longitude"]].to_dict("index")

hosp_lookup = build_coord_lookup(hosp_ref)
mhc_lookup  = MHC_COORDS.set_index("name")[["lat","lon"]].rename(columns={"lat":"Latitude","lon":"Longitude"}).to_dict("index")

# Reference points A: DH/L2TH/MHC (exclusion rule + primary classification)
ref_all = {}
for n, v in hosp_lookup.items():
    ref_all[n] = (v["Latitude"], v["Longitude"])
for n, v in mhc_lookup.items():
    ref_all[n] = (v["Latitude"], v["Longitude"])

# Reference points B: DH/L2TH only (A1/A2 secondary condition)
ref_dh_only = {n: (v["Latitude"], v["Longitude"]) for n, v in hosp_lookup.items()}

def nearest_ref_km(lat, lon, ref_dict, gis_name=None, use_gpkg_for=None):
    """
    Find nearest reference facility in km.
    If gis_name is in the GeoPackage and the referral hospital is in ref_dict,
    use the actual road distance; otherwise fall back to haversine × road_factor.
    """
    best_name, best_km = None, 9999

    # Check GeoPackage first for the assigned referral hospital
    if gis_name and gis_name in gpkg_lookup:
        gpkg = gpkg_lookup[gis_name]
        hosp_name = gpkg["Hosp_name"]
        if hosp_name in ref_dict:
            best_name = hosp_name
            best_km   = gpkg["dist_km"]

    # Compare against all other reference points using haversine
    for rname, (rlat, rlon) in ref_dict.items():
        km = road_km(lat, lon, rlat, rlon)
        if km < best_km:
            best_km, best_name = km, rname

    return best_name, round(best_km, 1)

# ── 4. BUILD HC TABLE ────────────────────────────────────────────────────────
# GIS uses "CS" names for MHCs; HMIS uses "MHC" names — they won't merge.
# Exclude ALL MHC facilities from the GIS loop (both type=MHC and those
# listed as "Health Center" in GIS but actually MHC in HMIS).
GIS_MHC_NAMES = {
    "Bigogwe CS", "Gatenga CS", "Gitare CS", "Rutare (Gicumbi) CS",
    "Remera (Gasabo) CS",
    "Ngeruka CS", "Gikonko (Gisagara) CS", "Bweyeye CS",
    "Nyabitimbo CS", "Kanyinya CS", "Nyarurenzi CS",
    "Mahama Refugee Camp II CS",
}

hc_rows = []
for _, row in hc_gis.iterrows():
    if pd.isna(row["Latitude"]) or pd.isna(row["Longitude"]):
        continue
    fac_type = str(row.get("Type","")).strip()
    if "Medic" in fac_type or row["name"] in GIS_MHC_NAMES:
        continue  # will be added from MHC_COORDS with correct HMIS names
    gis_name = row["name"]
    nn,  dk  = nearest_ref_km(row["Latitude"], row["Longitude"], ref_all,     gis_name)
    nnd, dkd = nearest_ref_km(row["Latitude"], row["Longitude"], ref_dh_only, gis_name)
    ref_hosp = hc_ref_lookup.get(gis_name)
    ref_dist = referral_dist_km(row["Latitude"], row["Longitude"], ref_hosp, gis_name) if ref_hosp else None
    hc_rows.append({
        "name":                  gis_name,
        "Province":              row.get("Province",""),
        "District":              row.get("District",""),
        "Type":                  "HC",
        "Latitude":              row["Latitude"],
        "Longitude":             row["Longitude"],
        "sub_district":          fac_sub_lookup.get(gis_name, ""),
        "nearest_ref":           nn,
        "dist_km_to_ref":        dk,
        "nearest_dh":            nnd,
        "dist_km_to_dh":         dkd,
        "referral_hospital":     ref_hosp,
        "dist_km_to_referral":   ref_dist,
    })

hc_df = pd.DataFrame(hc_rows)

# Add all 11 MHCs from MHC_COORDS (names match HMIS exactly)
mhc_rows = []
for _, mrow in MHC_COORDS.iterrows():
    gis_cs = mrow["name"].replace(" MHC"," CS").replace("refugee camp II","Refugee Camp II")
    nn,  dk  = nearest_ref_km(mrow["lat"], mrow["lon"], ref_all,     gis_cs)
    nnd, dkd = nearest_ref_km(mrow["lat"], mrow["lon"], ref_dh_only, gis_cs)
    ref_hosp = MHC_REFERRAL.get(mrow["name"])
    ref_dist = referral_dist_km(mrow["lat"], mrow["lon"], ref_hosp, gis_cs) if ref_hosp else None
    mhc_rows.append({
        "name": mrow["name"], "Province": "", "District": "", "Type": "MHC",
        "sub_district": fac_sub_lookup.get(mrow["name"], ""),
        "Latitude": mrow["lat"], "Longitude": mrow["lon"],
        "nearest_ref": nn, "dist_km_to_ref": dk,
        "nearest_dh": nnd, "dist_km_to_dh": dkd,
        "referral_hospital": ref_hosp, "dist_km_to_referral": ref_dist,
    })
hc_df = pd.concat([hc_df, pd.DataFrame(mhc_rows)], ignore_index=True)

# Merge HMIS averages
hc_df = hc_df.merge(avg[["name","OPD_total","Deliveries"]], on="name", how="left")
hc_df["OPD_total"]  = hc_df["OPD_total"].fillna(0).round(0)
hc_df["Deliveries"] = hc_df["Deliveries"].fillna(0).round(0)

# ── 4b. DISTANCE BENCHMARK ───────────────────────────────────────────────────
# Global average referral distance across all HCs and MHCs.
# An HC whose referral distance exceeds this average is considered "isolated"
# and the distance factor contributes to the upgrade decision.
global_avg_ref_dist = hc_df["dist_km_to_referral"].dropna().mean()
hc_df["above_avg_dist"] = hc_df["dist_km_to_referral"].gt(global_avg_ref_dist).fillna(False)
print(f"Global avg referral distance: {global_avg_ref_dist:.1f} km")
print(f"Facilities above avg referral distance: {hc_df['above_avg_dist'].sum()}")

# ── 5. APPLY SCENARIOS ───────────────────────────────────────────────────────

def classify(row):
    d_all      = row["dist_km_to_ref"]   # km to nearest DH/L2TH/MHC
    d_dh       = row["dist_km_to_dh"]    # km to nearest DH/L2TH only
    opd        = row["OPD_total"]
    delv       = row["Deliveries"]
    typ        = row["Type"]
    above_dist = row.get("above_avg_dist", False)   # referral dist > global avg

    # ── MAP 1: Scenario A – MHC → DH ──────────────────────────────────────
    if typ == "MHC":
        if opd >= 40000 and delv >= 1000:
            return "Upgrade MHC → District Hospital"
        return "Maintain as MHC"

    # ── MAP 1: Scenario B – HC → MHC or Maintain ──────────────────────────
    # Exclusion rule: ≤20 km (≈30 min) from DH/L2TH/MHC → stay HC
    if d_all <= EXCL_KM:
        return f"Maintain as HC (≤{EXCL_KM} km from DH/L2TH/MHC)"

    # A1: intermediate (<80 km from DH/L2TH/MHC AND DH/L2TH also <80 km)
    if d_all < REMOTE_KM and d_dh < REMOTE_KM:
        if opd >= 40000 or delv >= 500:
            if above_dist:
                return "Upgrade HC → MHC (A1: high-volume + above-avg referral distance)"
            return "Upgrade HC → MHC (A1: intermediate, high-volume)"
        # Distance-driven upgrade: referral distance above global average + moderate volume
        if above_dist and (opd >= 20000 or delv >= 300):
            return "Upgrade HC → MHC (A1: above-avg referral distance)"
        return "Maintain as HC (intermediate, below threshold)"

    # A2: remote (≥80 km from DH/L2TH/MHC AND DH/L2TH also ≥80 km)
    if d_all >= REMOTE_KM and d_dh >= REMOTE_KM:
        if opd >= 10000 or delv >= 500:
            return "Upgrade HC → MHC (A2: remote, volume threshold met)"
        return "Maintain as HC (remote, below threshold)"

    return "Maintain as HC"

hc_df["Scenario_MAP1"] = hc_df.apply(classify, axis=1)

# ── 6. SUMMARY ───────────────────────────────────────────────────────────────
print("\n" + "="*70)
print("MAP 1 RESULTS")
print("="*70)
print(hc_df["Scenario_MAP1"].value_counts().to_string())

mhc_dh = hc_df[hc_df["Scenario_MAP1"] == "Upgrade MHC → District Hospital"]
hc_mhc = hc_df[hc_df["Scenario_MAP1"].str.startswith("Upgrade HC")]

print("\n" + "="*70)
print("MAP 1: MHC → District Hospital candidates")
print("="*70)
print(mhc_dh[["name","Province","District","OPD_total","Deliveries","dist_km_to_referral"]].to_string(index=False))

print("\n" + "="*70)
print("MAP 1: HC → MHC upgrade candidates")
print("="*70)
print(hc_mhc[["name","Province","District","OPD_total","Deliveries","dist_km_to_referral","Scenario_MAP1"]].to_string(index=False))

# ── 7. EXPORT ────────────────────────────────────────────────────────────────
with pd.ExcelWriter(OUTPUT_FILE, engine="openpyxl") as writer:
    cols = ["name","Province","District","sub_district","Type","Latitude","Longitude",
            "OPD_total","Deliveries",
            "referral_hospital","dist_km_to_referral","above_avg_dist",
            "nearest_ref","dist_km_to_ref",
            "nearest_dh","dist_km_to_dh",
            "Scenario_MAP1"]
    hc_df[cols].to_excel(writer, sheet_name="All Facilities", index=False)
    mhc_dh[cols].to_excel(writer, sheet_name="MHC to DH", index=False)
    hc_mhc[cols].to_excel(writer, sheet_name="HC to MHC", index=False)
    hc_df[hc_df["Type"]=="MHC"][cols].to_excel(writer, sheet_name="MHC Status", index=False)

print(f"\nResults exported to {OUTPUT_FILE}")
