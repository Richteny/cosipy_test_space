import os
import numpy as np
import xarray as xr
import rioxarray
import geopandas as gpd
from rasterio.features import geometry_mask
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.spatial import cKDTree
import matplotlib.pyplot as plt

# ==============================================================================
# 1. FILE PATHS & PARAMETERS
# ==============================================================================
HAR_DIR = "/data/scratch/richteny/HARv2_HMA/harv2_data"
STATIC_HGT_FILE = os.path.join(HAR_DIR, "HARv2_d10km_static_hgt.nc")
YEAR = 2017

DEM_PATH = "/data/scratch/richteny/thesis/cosipy_test_space/data/static/Guliya/DEM/guliya_nasadem_30km.tif"
SHP_PATH = "/data/scratch/richteny/thesis/cosipy_test_space/data/static/Guliya/Shapefiles/Guliya_RGI6.shp"
OUT_DIR = "/data/scratch/richteny/thesis/cosipy_test_space/wind_test_output"
os.makedirs(OUT_DIR, exist_ok=True)

# Downscaling & Wind Redistribution Parameters
LAPSE_T = -0.0065       # K/m (temperature lapse rate)
LAPSE_P = 0.0001        # 1/m (orographic precipitation gradient)
PHASE_OFFSET = 0.0      # Ding et al. (2014) T0 tuning offset [K]
U_THRESH = 5.0          # m/s wind speed threshold for snow saltation/suspension
W_SX = 0.04             # Weight for Winstral Sx (1/deg)
W_CURV = 15.0           # Weight for Laplacian curvature (m)
F_MIN = 0.25            # Minimum snow catch on heavily scoured tongues
F_MAX = 1.50            # Maximum snow catch in sheltered leeward hollows

# ==============================================================================
# 2. LOAD & PREPARE 30m DEM + GLACIER MASK IN METRIC UTM CRS
# ==============================================================================
print("Loading and clipping 30m DEM...")
gdf = gpd.read_file(SHP_PATH)

# Estimate local UTM CRS automatically for accurate metric distances
utm_crs = gdf.estimate_utm_crs()
gdf_utm = gdf.to_crs(utm_crs)

# Buffer by 1 km so Winstral Sx upwind rays have valid terrain outside glacier margins
bounds = gdf_utm.total_bounds
buffer_m = 1000.0
bbox = (bounds[0] - buffer_m, bounds[1] - buffer_m, bounds[2] + buffer_m, bounds[3] + buffer_m)

dem_raw = rioxarray.open_rasterio(DEM_PATH).squeeze()
dem_utm = dem_raw.rio.reproject(utm_crs, resolution=30.0).rio.clip_box(*bbox)

dem = dem_utm.values.astype(np.float64)
res_m = abs(float(dem_utm.rio.resolution()[0]))
ny, nx = dem.shape

# Create boolean glacier mask aligned with dem_utm
glacier_mask = ~geometry_mask(
    gdf_utm.geometry,
    out_shape=(ny, nx),
    transform=dem_utm.rio.transform(),
    invert=False
)
print(f"DEM Grid Shape: {ny} x {nx} at {res_m:.1f} m resolution (UTM: {utm_crs.to_epsg()})")

# ==============================================================================
# 3. PRECOMPUTE CURVATURE & 16-SECTOR WINSTRAL Sx LOOKUP TABLE
# ==============================================================================
print("Computing Curvature and 16-Sector Winstral Sx...")

def compute_curvature(dem_arr, res, smooth_radius_m=90.0):
    dem_smooth = gaussian_filter(dem_arr, sigma=smooth_radius_m / res)
    d2z_dy2 = np.gradient(np.gradient(dem_smooth, res, axis=0), res, axis=0)
    d2z_dx2 = np.gradient(np.gradient(dem_smooth, res, axis=1), res, axis=1)
    return d2z_dx2 + d2z_dy2

def compute_sx_single_sector(dem_arr, res, wind_from_deg, dmax_m=210.0, sector_deg=22.5, step_deg=5.0):
    rows, cols = dem_arr.shape
    y_grid, x_grid = np.indices((rows, cols), dtype=np.float64)
    offsets = np.arange(-sector_deg / 2.0, sector_deg / 2.0 + step_deg, step_deg)
    azimuths = (wind_from_deg + offsets) % 360.0
    steps = np.arange(1, int(np.floor(dmax_m / res)) + 1)
    distances = steps * res
    
    sx_sector = np.zeros((len(azimuths), rows, cols), dtype=np.float64)
    for i, az in enumerate(azimuths):
        rad = np.deg2rad(az)
        dx_step = np.sin(rad)
        dy_step = -np.cos(rad)
        max_slope = np.full((rows, cols), -90.0, dtype=np.float64)
        for s, dist in zip(steps, distances):
            z_up = map_coordinates(dem_arr, [y_grid + s * dy_step, x_grid + s * dx_step], order=1, mode='nearest')
            slope_deg = np.rad2deg(np.arctan((z_up - dem_arr) / dist))
            max_slope = np.maximum(max_slope, slope_deg)
        sx_sector[i] = max_slope
    return np.mean(sx_sector, axis=0)

curvature = compute_curvature(dem, res_m, smooth_radius_m=90.0)

n_sectors = 16
sector_step = 360.0 / n_sectors
sector_angles = np.arange(0, 360, sector_step)
sx_lut = np.zeros((n_sectors, ny, nx), dtype=np.float32)

for idx, angle in enumerate(sector_angles):
    sx_lut[idx] = compute_sx_single_sector(dem, res_m, wind_from_deg=angle, dmax_m=210.0)

# ==============================================================================
# 4. BUILD CURVILINEAR (WRF ROTATED) -> 30m DEM INTERPOLATION WEIGHTS
# ==============================================================================
print("Building spatial interpolation weights from HARv2 curvilinear WRF grid...")

ds_hgt = xr.open_dataset(STATIC_HGT_FILE)
hgt_var = [v for v in ds_hgt.data_vars if ds_hgt[v].ndim >= 2 and "bnds" not in v][0]
har_hgt = ds_hgt[hgt_var].squeeze()

# Locate 2D geographic latitude/longitude arrays in the HARv2 WRF static file
lat_name = [c for c in ds_hgt.coords if "lat" in c.lower()][0]
lon_name = [c for c in ds_hgt.coords if "lon" in c.lower()][0]
har_lat = ds_hgt[lat_name].squeeze().values
har_lon = ds_hgt[lon_name].squeeze().values

# Reproject 30m DEM grid centers to WGS84 (lat/lon) to match HARv2 2D lat/lon
dem_wgs84 = dem_utm.rio.reproject("EPSG:4326")
# Note: Use exact pixel-by-pixel coordinate transformation from dem_utm to EPSG:4326
import pyproj
xx_utm, yy_utm = np.meshgrid(dem_utm.x.values, dem_utm.y.values)
to_wgs84 = pyproj.Transformer.from_crs(utm_crs, "EPSG:4326", always_xy=True)
target_lon, target_lat = to_wgs84.transform(xx_utm, yy_utm)

# Subset HARv2 curvilinear grid to a small bounding box around Guliya for fast IDW interpolation
pad_deg = 0.5
sub_mask = (
    (har_lat >= target_lat.min() - pad_deg) & (har_lat <= target_lat.max() + pad_deg) &
    (har_lon >= target_lon.min() - pad_deg) & (har_lon <= target_lon.max() + pad_deg)
)
rows_sub, cols_sub = np.where(sub_mask)
r_min, r_max = rows_sub.min(), rows_sub.max() + 1
c_min, c_max = cols_sub.min(), cols_sub.max() + 1

sub_lat = har_lat[r_min:r_max, c_min:c_max]
sub_lon = har_lon[r_min:r_max, c_min:c_max]

# Project both HARv2 subset points and 30m DEM points into UTM for exact metric distance weighting
to_utm = pyproj.Transformer.from_crs("EPSG:4326", utm_crs, always_xy=True)
har_x_utm, har_y_utm = to_utm.transform(sub_lon, sub_lat)

tree = cKDTree(np.column_stack([har_x_utm.ravel(), har_y_utm.ravel()]))
dists, idxs = tree.query(np.column_stack([xx_utm.ravel(), yy_utm.ravel()]), k=4)

# Inverse Distance Weighting (IDW, power=2) across the 4 nearest WRF grid cells
weights = 1.0 / np.maximum(dists, 1.0) ** 2
weights /= weights.sum(axis=1, keepdims=True)

def interp_har_to_30m(da_sub):
    """
    Interpolates a 2D (y, x) or 3D (time, y, x) HARv2 subset array onto the 30m DEM grid
    using precomputed 4-neighbor metric IDW weights.
    """
    arr = da_sub.values
    if arr.ndim == 2:
        flat = arr.reshape(-1)
        out = np.sum(flat[idxs] * weights, axis=1)
        return out.reshape(ny, nx)
    elif arr.ndim == 3:
        nt = arr.shape[0]
        flat = arr.reshape(nt, -1)
        out = np.sum(flat[:, idxs] * weights[None, :, :], axis=2)
        return out.reshape(nt, ny, nx)

# ==============================================================================
# 5. LOAD HARv2 VARIABLES & DOWNSCALE TO 30m DEM
# ==============================================================================
print(f"Loading HARv2 files for {YEAR}...")

def load_har_var_sub(var_name, year, time_slice=None):
    fpath = os.path.join(HAR_DIR, f"HARv2_d10km_h_2d_{var_name}_{year}.nc")
    ds = xr.open_dataset(fpath)
    vname = [v for v in ds.data_vars if ds[v].ndim == 3][0]
    da = ds[vname]
    if time_slice is not None:
        da = da.sel(time=time_slice)
    # Slice spatially using the last two dimensions (south_north, west_east)
    return da.isel({da.dims[-2]: slice(r_min, r_max), da.dims[-1]: slice(c_min, c_max)})

# Filter to January first for rapid testing (set time_mask = None for full year)
ds_time_ref = xr.open_dataset(os.path.join(HAR_DIR, f"HARv2_d10km_h_2d_t2_{YEAR}.nc"))
time_mask = ds_time_ref.time.dt.month == 1

t2_sub   = load_har_var_sub("t2", YEAR, time_mask)     # Air temp at 2m [K]
psfc_sub = load_har_var_sub("psfc", YEAR, time_mask)   # Surface pressure [Pa or hPa]
q2_sub   = load_har_var_sub("q2", YEAR, time_mask)     # Specific humidity at 2m [kg/kg]
prcp_sub = load_har_var_sub("prcp", YEAR, time_mask)   # Total precipitation [mm/h]
u10_sub  = load_har_var_sub("u10", YEAR, time_mask)    # Zonal wind [m/s] (earth-relative in HARv2)
v10_sub  = load_har_var_sub("v10", YEAR, time_mask)    # Meridional wind [m/s] (earth-relative in HARv2)

har_hgt_sub = har_hgt.isel({har_hgt.dims[-2]: slice(r_min, r_max), har_hgt.dims[-1]: slice(c_min, c_max)})
z_har_30m = interp_har_to_30m(har_hgt_sub)
dz = dem - z_har_30m  # Elevation difference (DEM minus HAR 10km cell) [m]

T_30m = interp_har_to_30m(t2_sub) + (LAPSE_T * dz)[None, :, :]
Q2_30m = interp_har_to_30m(q2_sub)
P_raw = interp_har_to_30m(prcp_sub) * np.maximum(0.0, 1.0 + LAPSE_P * dz)[None, :, :]

# Barometric pressure scaling (convert Pa -> hPa if needed)
psfc_vals = interp_har_to_30m(psfc_sub)
if np.nanmean(psfc_vals) > 2000.0:
    psfc_vals = psfc_vals / 100.0
g, Rd = 9.81, 287.05
PRES_30m = psfc_vals * np.exp((-g * dz[None, :, :]) / (Rd * T_30m))

# Derive RH [%] at 30m elevation from conserved q2 [kg/kg], PRES_30m [hPa], and T_30m [K]
def method_EW_Sonntag_vec(TK):
    """Sonntag (1990) saturation vapor pressure over water [hPa]"""
    return 6.112 * np.exp((17.62 * (TK - 273.15)) / (243.12 + (TK - 273.15)))

e_30m = (Q2_30m * PRES_30m) / (0.622 + 0.378 * Q2_30m)
esat_30m = method_EW_Sonntag_vec(T_30m)
RH_30m = np.clip(100.0 * (e_30m / esat_30m), 0.0, 100.0)

U10_30m = interp_har_to_30m(u10_sub)
V10_30m = interp_har_to_30m(v10_sub)

# ==============================================================================
# 6. VECTORIZED DING ET AL. (2014) PRECIPITATION PHASE PARTITIONING
# ==============================================================================
print("Running vectorized Ding et al. (2014) snow/rain partitioning...")

def calc_wetbulb_vec(TK, RH, pressure_hpa):
    Ta = TK - 273.16
    esat = method_EW_Sonntag_vec(TK)
    ea = (RH / 100.0) * esat

    lheat = 1000.0 * (2501.3 - 2.361 * Ta)
    cp = 1005.0 + ((Ta + 23.15) ** 2) / 3364.0
    Pre_Pa = pressure_hpa * 100.0
    gam = cp * Pre_Pa / (0.622 * lheat)

    esat_Pa = esat * 100.0
    ea_Pa = ea * 100.0
    del_ = (4098.0 * esat_Pa) / ((237.3 + Ta) ** 2)

    return Ta - (esat_Pa - ea_Pa) / (gam + del_)

def partition_precip_vec(TK, Twb, RH, RRR, Zref_m, phase_offset=0.0):
    Zref_km = Zref_m / 1000.0
    rh_frac = RH / 100.0

    dT_ = 0.215 - 0.099 * rh_frac + 1.018 * (rh_frac ** 2)
    dS_ = 2.374 - 1.634 * rh_frac
    T0_ = -5.87 - 0.1042 * Zref_km + 0.0885 * (Zref_km ** 2) + 16.06 * rh_frac - 9.614 * (rh_frac ** 2)
    T0_ = T0_ + phase_offset

    cond = (dT_ / dS_) > np.log(2.0)
    Tmin = np.where(cond, T0_ - dS_ * np.log(np.exp(dT_ / dS_) - 2.0 * np.exp(-dT_ / dS_)), T0_)
    Tmax = np.where(cond, 2.0 * T0_ - Tmin, T0_)

    solid_fraction = 1.0 / (1.0 + np.exp((Twb - T0_) / dS_))

    Pr_sno = np.where(Twb <= Tmin, RRR, np.where(Twb < Tmax, RRR * solid_fraction, 0.0))
    Pr_liq = RRR - Pr_sno
    return Pr_liq, Pr_sno

Twb_30m = calc_wetbulb_vec(T_30m, RH_30m, PRES_30m)
Pr_liq, Pr_sno_raw = partition_precip_vec(T_30m, Twb_30m, RH_30m, P_raw, dem[None, :, :], PHASE_OFFSET)

# ==============================================================================
# 7. APPLY DYNAMIC WIND REDISTRIBUTION TO SOLID SNOWFALL
# ==============================================================================
print("Applying dynamic Winstral Sx + Curvature wind scouring to snowfall...")

wind_speed = np.hypot(U10_30m, V10_30m)
wind_from_deg = (270.0 - np.rad2deg(np.arctan2(V10_30m, U10_30m))) % 360.0

sector_idx = (np.round(wind_from_deg / sector_step).astype(np.int32)) % n_sectors
_, yy_idx, xx_idx = np.indices(sector_idx.shape)
sx_dynamic = sx_lut[sector_idx, yy_idx, xx_idx]

raw_f = 1.0 + (W_SX * sx_dynamic) + (W_CURV * curvature[None, :, :])
f_wind = np.clip(raw_f, F_MIN, F_MAX)

f_wind_active = np.where(wind_speed >= U_THRESH, f_wind, 1.0)
Pr_sno_wind = Pr_sno_raw * f_wind_active

# ==============================================================================
# 8. DIAGNOSTICS & COMPARISON PLOTS (JANUARY SNOWFALL: BEFORE VS. AFTER WIND)
# ==============================================================================
sum_sno_raw = np.sum(Pr_sno_raw, axis=0)
sum_sno_wind = np.sum(Pr_sno_wind, axis=0)
eff_multiplier = np.divide(sum_sno_wind, sum_sno_raw, out=np.ones_like(sum_sno_raw), where=sum_sno_raw > 0)

fig, axes = plt.subplots(1, 3, figsize=(17, 5.5))

im0 = axes[0].imshow(np.where(glacier_mask, sum_sno_raw, np.nan), cmap="Blues")
axes[0].set_title(f"Jan {YEAR} Snowfall - Ding (2014) Raw [mm w.e.]")
plt.colorbar(im0, ax=axes[0])

im1 = axes[1].imshow(np.where(glacier_mask, sum_sno_wind, np.nan), cmap="Blues")
axes[1].set_title(f"Jan {YEAR} Snowfall - With Wind Scour [mm w.e.]")
plt.colorbar(im1, ax=axes[1])

im2 = axes[2].imshow(np.where(glacier_mask, eff_multiplier, np.nan), cmap="RdBu", vmin=0.25, vmax=1.5)
axes[2].set_title("Effective January Wind Catch Ratio")
plt.colorbar(im2, ax=axes[2])

for ax in axes:
    ax.contour(glacier_mask, levels=[0.5], colors="black", linewidths=1.0)
    ax.axis("off")

plt.tight_layout()
plot_path = os.path.join(OUT_DIR, f"guliya_jan_{YEAR}_wind_snowfall_test.png")
plt.savefig(plot_path, dpi=200)
print(f"Saved diagnostic figure to {plot_path}")
