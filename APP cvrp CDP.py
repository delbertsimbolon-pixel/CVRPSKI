import io
import math
import requests
import pandas as pd
import streamlit as st
import folium
from folium.plugins import AntPath
from streamlit_folium import st_folium

from solver import (
    convert_products_to_box,
    validate_fleet_and_demand,
    compute_saving_matrix,
    generate_asis_routes,
    solve_cvrp,
    run_monte_carlo_simulation,
)

# -------------------------------
# Session state initialization
# -------------------------------
for key in [
    "cvrp_result",
    "asis_result",
    "saving_df",
    "product_breakdown_df",
    "mc_asis",
    "mc_tobe",
    "opt_data",
]:
    if key not in st.session_state:
        st.session_state[key] = None

if "num_locations" not in st.session_state:
    st.session_state.num_locations = 3

# --- PAGE CONFIG ---
st.set_page_config(
    page_title="Optimasi & Simulasi CVRP - PT Sarana Karya Industri",
    layout="wide",
    page_icon="🚚",
)

st.title("🚚 Sistem Optimasi & Simulasi Distribusi Produk (CVRP)")
st.caption("Studi Kasus: PT Sarana Karya Industri — Standardisasi Muatan Box (5 Produk) & Armada Dinamis")

# -------------------------------
# Dataset Sampel Default PT SKI
# -------------------------------
SAMPLE_CSV_DATA = """Location Name,Location Type,Latitude,Longitude,Pouch (pcs),Label (pcs),Ribbon (roll),Box Packaging (pcs),Hardware (unit)
Depot PT Sarana Karya Industri,depot,-6.308450,106.901250,0,0,0,0,0
PT Mitra Kemasan Pulogadung,delivery point,-6.191820,106.911450,4000,100000,40,5000,2
PT Cimanggis Consumer Goods,delivery point,-6.384120,106.867450,6000,100000,20,10000,1
PT Bekasi Jaya Manufaktur,delivery point,-6.298150,107.094320,8000,100000,60,10000,0
PT Serpong Retailindo,delivery point,-6.301850,106.668420,2000,150000,20,5000,1
PT Surya Logistik Sunter,delivery point,-6.148910,106.885620,2000,150000,20,10000,1
PT Sentul Inti Pangan,delivery point,-6.528740,106.854210,4000,200000,30,5000,2
PT Cikarang Prima Kemas,delivery point,-6.294620,107.152840,4000,250000,20,15000,2
PT Jatake Mandiri Kemas,delivery point,-6.201450,106.578910,4000,100000,20,10000,1
PT Cakung Global Distribusi,delivery point,-6.182340,106.942180,6000,200000,35,5000,1
PT Delta Raya Industri,delivery point,-6.335410,107.148920,3000,100000,40,5000,1
"""


# -------------------------------
# OSRM & Map Helpers (dengan Fallback Haversine)
# -------------------------------
def _haversine_road_meters(coord1, coord2):
    r = 6371000.0
    lat1, lon1 = math.radians(coord1[0]), math.radians(coord1[1])
    lat2, lon2 = math.radians(coord2[0]), math.radians(coord2[1])
    dlat, dlon = lat2 - lat1, lon2 - lon1
    a = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    return int(2 * r * math.asin(math.sqrt(a)) * 1.3)


def get_osrm_matrices(data):
    coords = data["raw_coords"]
    try:
        coord_string = ";".join([f"{lon},{lat}" for lat, lon in coords])
        url = f"http://router.project-osrm.org/table/v1/driving/{coord_string}?annotations=duration,distance"
        response = requests.get(url, timeout=15)
        response.raise_for_status()
        result = response.json()

        if result.get("code") != "Ok":
            raise ValueError(f"OSRM error: {result}")

        data["distance_matrix"] = [
            [int(v) if v is not None else 999999999 for v in row] for row in result["distances"]
        ]
        data["time_matrix"] = [
            [math.ceil(v / 60) if v is not None else 999999 for v in row] for row in result["durations"]
        ]
        data["routing_source"] = "OSRM Road Network"
    except Exception:
        n = len(coords)
        dist_mat = [[0 if i == j else _haversine_road_meters(coords[i], coords[j]) for j in range(n)] for i in range(n)]
        time_mat = [[math.ceil((dist_mat[i][j] / 1000.0) / 35.0 * 60) for j in range(n)] for i in range(n)]
        data["distance_matrix"] = dist_mat
        data["time_matrix"] = time_mat
        data["routing_source"] = "Haversine Road Factor (Fallback)"
    return data


@st.cache_data(show_spinner=False)
def get_osrm_route_geometry(start_coord, end_coord):
    start_lat, start_lon = start_coord
    end_lat, end_lon = end_coord
    try:
        url = (
            f"http://router.project-osrm.org/route/v1/driving/"
            f"{start_lon},{start_lat};{end_lon},{end_lat}?overview=full&geometries=geojson&steps=false"
        )
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        result = response.json()
        if result.get("code") != "Ok":
            return [start_coord, end_coord]
        geometry = result["routes"][0]["geometry"]["coordinates"]
        return [(lat, lon) for lon, lat in geometry]
    except Exception:
        return [start_coord, end_coord]


def get_full_osrm_route(route):
    all_points = []
    coords = route["Coordinates"]
    for i in range(len(coords) - 1):
        segment_points = get_osrm_route_geometry(coords[i], coords[i + 1])
        if i > 0 and len(segment_points) > 0:
            segment_points = segment_points[1:]
        all_points.extend(segment_points)
    return all_points


def create_route_map(routes, default_lat=-6.30845, default_lon=106.90125, is_asis=False):
    colors_tobe = ["#0055FF", "#00A86B", "#FF6600", "#8A2BE2", "#DC143C", "#008B8B", "#B8860B"]
    colors_asis = ["#696969", "#A52A2A", "#556B2F", "#483D8B", "#8B4513", "#2F4F4F", "#808080"]
    palette = colors_asis if is_asis else colors_tobe

    valid_routes = [r for r in routes if r.get("Coordinates") and len(r["Coordinates"]) > 1]
    if not valid_routes:
        return folium.Map(location=[default_lat, default_lon], zoom_start=11)

    fmap = folium.Map(location=valid_routes[0]["Coordinates"][0], zoom_start=10)
    for route in valid_routes:
        v_color = palette[(route["Vehicle"] - 1) % len(palette)]
        road_points = get_full_osrm_route(route)
        if road_points:
            AntPath(
                locations=road_points,
                color=v_color,
                weight=5,
                opacity=0.85,
                delay=1000 if is_asis else 700,
            ).add_to(fmap)

        for idx, stop in enumerate(route["Schedule"]):
            is_depot = stop["Stop Type"] in ["Depot", "Return to Depot", "Reload Depot"]
            folium.Marker(
                location=[stop["Latitude"], stop["Longitude"]],
                tooltip=f"Armada {route['Vehicle']} - Stop {idx + 1}: {stop['Location']}",
                popup=(
                    f"<b>{stop['Location']}</b> ({stop['Stop Type']})<br>"
                    f"Armada: {route['Vehicle']}<br>"
                    f"Estimasi Tiba: {stop.get('Time', 'N/A')}<br>"
                    f"Muatan Turun: {stop.get('Demand', 0)} box<br>"
                    f"Utilisasi Armada: {route.get('Utilization (%)', 0)}%<br>"
                    f"Total Jarak Rute: {route.get('Distance (km)', 0)} km"
                ),
                icon=folium.Icon(color="red" if is_depot else "blue", icon="home" if is_depot else "info-sign"),
            ).add_to(fmap)
    return fmap


def parse_time_to_minutes(time_str):
    try:
        parts = str(time_str).strip().split(":")
        return int(parts[0]) * 60 + (int(parts[1]) if len(parts) > 1 else 0)
    except Exception:
        return 480


def parse_dataframe_to_locations(df_in):
    locs = []
    depots = []
    df_in.columns = df_in.columns.str.strip()
    req_cols = [
        "Location Name",
        "Location Type",
        "Latitude",
        "Longitude",
        "Pouch (pcs)",
        "Label (pcs)",
        "Ribbon (roll)",
        "Box Packaging (pcs)",
        "Hardware (unit)",
    ]
    missing = [c for c in req_cols if c not in df_in.columns]
    if missing:
        return None, None, f"Kolom wajib belum lengkap: {missing}"

    for _, row in df_in.iterrows():
        if pd.isna(row["Location Name"]) or pd.isna(row["Location Type"]):
            continue
        l_type = str(row["Location Type"]).strip().lower()
        if l_type == "depot":
            depots.append(len(locs))
            p_pcs = l_pcs = r_roll = pkg_pcs = hw_u = 0
        else:
            p_pcs = int(row["Pouch (pcs)"]) if not pd.isna(row["Pouch (pcs)"]) else 0
            l_pcs = int(row["Label (pcs)"]) if not pd.isna(row["Label (pcs)"]) else 0
            r_roll = int(row["Ribbon (roll)"]) if not pd.isna(row["Ribbon (roll)"]) else 0
            pkg_pcs = int(row["Box Packaging (pcs)"]) if not pd.isna(row["Box Packaging (pcs)"]) else 0
            hw_u = int(row["Hardware (unit)"]) if not pd.isna(row["Hardware (unit)"]) else 0

        t_box, brk = convert_products_to_box(p_pcs, l_pcs, r_roll, pkg_pcs, hw_u)
        locs.append(
            {
                "name": str(row["Location Name"]),
                "coords": (float(row["Latitude"]), float(row["Longitude"])),
                "pouch_pcs": p_pcs,
                "label_pcs": l_pcs,
                "ribbon_roll": r_roll,
                "packaging_pcs": pkg_pcs,
                "hardware_unit": hw_u,
                "demand_box": t_box,
                "breakdown": brk,
            }
        )
    return locs, depots, None


# -------------------------------
# Sidebar: Armada Dinamis & Simulasi
# -------------------------------
st.sidebar.header("🚚 Parameter Armada (Dinamis)")
num_vehicles = st.sidebar.number_input(
    "Jumlah Kendaraan Tersedia (m)", min_value=1, max_value=20, value=2, step=1
)

cap_mode = st.sidebar.radio(
    "Pengaturan Kapasitas Armada",
    ["Seragam (Semua Kendaraan Sama)", "Berbeda per Kendaraan"],
)

vehicle_capacities = []
if cap_mode == "Seragam (Semua Kendaraan Sama)":
    uniform_cap = st.sidebar.number_input(
        "Kapasitas Maksimal per Armada (Box)", min_value=1, max_value=5000, value=45
    )
    vehicle_capacities = [uniform_cap] * num_vehicles
else:
    for v in range(num_vehicles):
        cap_v = st.sidebar.number_input(
            f"Kapasitas Armada {v + 1} (Box)", min_value=1, max_value=5000, value=45, key=f"cap_v_{v}"
        )
        vehicle_capacities.append(cap_v)

fuel_cost_per_km = st.sidebar.number_input("Biaya BBM per KM (Rp)", min_value=0, max_value=100000, value=2500)
driver_cost_per_vehicle = st.sidebar.number_input(
    "Biaya Tetap/Driver per Armada (Rp)", min_value=0, max_value=2000000, value=150000
)
depot_start_str = st.sidebar.text_input("Jam Berangkat dari Depot (HH:MM)", value="08:00")

st.sidebar.header("🎲 Parameter Simulasi Monte Carlo")
n_replications = st.sidebar.number_input("Jumlah Replikasi Simulasi", min_value=50, max_value=5000, value=500, step=50)
mean_speed_kmh = st.sidebar.number_input("Rata-rata Kecepatan Armada (km/jam)", min_value=10.0, max_value=100.0, value=35.0)
std_speed_kmh = st.sidebar.number_input("Standar Deviasi Kecepatan (km/jam)", min_value=0.0, max_value=40.0, value=6.0)
mean_unload_per_box = st.sidebar.number_input("Waktu Bongkar Muat per Box (menit)", min_value=0.1, max_value=30.0, value=1.5)
target_max_hours = st.sidebar.number_input("Batas Jam Kerja Operasional (jam)", min_value=1.0, max_value=24.0, value=8.0)

# -------------------------------
# Sidebar: Input Lokasi & 5 Produk
# -------------------------------
st.sidebar.header("📦 Data Lokasi & Pesanan 5 Produk")
input_method = st.sidebar.radio(
    "Metode Input Data",
    ["Data Sampel PT SKI (Siap Pakai)", "Excel / CSV Upload", "Manual Entry"],
)

user_locations = []
depot_indices = []

if input_method == "Data Sampel PT SKI (Siap Pakai)":
    df_sample = pd.read_csv(io.StringIO(SAMPLE_CSV_DATA))
    user_locations, depot_indices, _ = parse_dataframe_to_locations(df_sample)
    st.sidebar.success(f"Memuat {len(user_locations)} titik sampel PT Sarana Karya Industri (Total 82 Box).")
    st.sidebar.download_button(
        label="📥 Unduh Data Sampel (.csv)",
        data=SAMPLE_CSV_DATA.encode("utf-8"),
        file_name="data_distribusi_pt_ski.csv",
        mime="text/csv",
    )

elif input_method == "Manual Entry":
    col_add, col_rem = st.sidebar.columns(2)
    if col_add.button("➕ Tambah Titik"):
        st.session_state.num_locations += 1
    if col_rem.button("➖ Kurangi Titik") and st.session_state.num_locations > 2:
        st.session_state.num_locations -= 1

    for i in range(st.session_state.num_locations):
        loc_id = i + 1
        default_type = 1 if i == 0 else 0
        with st.sidebar.expander(f"📍 Titik {loc_id}", expanded=(i < 2)):
            loc_type = st.selectbox(
                "Tipe Lokasi", ["delivery point", "depot"], index=default_type, key=f"type_{loc_id}"
            )
            loc_name = st.text_input(
                "Nama Lokasi",
                value="Depot PT SKI" if loc_type == "depot" else f"Pelanggan {i}",
                key=f"name_{loc_id}",
            )
            c_lat, c_lon = st.columns(2)
            lat = c_lat.number_input("Latitude", value=-6.308450, format="%.6f", key=f"lat_{loc_id}")
            lon = c_lon.number_input("Longitude", value=106.901250, format="%.6f", key=f"lon_{loc_id}")

            if loc_type == "delivery point":
                pouch_pcs = st.number_input("Pouch (pcs | 2.000/box)", min_value=0, value=0, step=500, key=f"pouch_{loc_id}")
                label_pcs = st.number_input("Label (pcs | 5.000/roll, 20 roll/box)", min_value=0, value=0, step=5000, key=f"label_{loc_id}")
                ribbon_roll = st.number_input("Ribbon (roll | 20 roll/box)", min_value=0, value=0, step=5, key=f"ribbon_{loc_id}")
                pkg_pcs = st.number_input("Box Packaging (pcs | 5.000/box)", min_value=0, value=0, step=1000, key=f"pkg_{loc_id}")
                hw_unit = st.number_input("Hardware (unit | 1 unit/box)", min_value=0, value=0, step=1, key=f"hw_{loc_id}")

                total_box, breakdown = convert_products_to_box(
                    pouch_pcs, label_pcs, ribbon_roll, pkg_pcs, hw_unit
                )
                st.info(f"Konversi Muatan: **{total_box} Box**")
            else:
                pouch_pcs = label_pcs = ribbon_roll = pkg_pcs = hw_unit = 0
                total_box, breakdown = convert_products_to_box()
                depot_indices.append(i)
                st.caption("Depot memiliki permintaan 0 box.")

            user_locations.append(
                {
                    "name": loc_name,
                    "coords": (lat, lon),
                    "pouch_pcs": pouch_pcs,
                    "label_pcs": label_pcs,
                    "ribbon_roll": ribbon_roll,
                    "packaging_pcs": pkg_pcs,
                    "hardware_unit": hw_unit,
                    "demand_box": total_box,
                    "breakdown": breakdown,
                }
            )
else:
    st.sidebar.download_button(
        label="📥 Download Template CSV",
        data=SAMPLE_CSV_DATA.encode("utf-8"),
        file_name="template_cvrp_pt_ski.csv",
        mime="text/csv",
    )

    uploaded_file = st.sidebar.file_uploader("Upload File (.xlsx, .xls, .csv)", type=["xlsx", "xls", "csv"])
    if uploaded_file is not None:
        try:
            df_up = pd.read_csv(uploaded_file) if uploaded_file.name.endswith(".csv") else pd.read_excel(uploaded_file)
            user_locations, depot_indices, err_msg = parse_dataframe_to_locations(df_up)
            if err_msg:
                st.sidebar.error(err_msg)
                user_locations = []
            else:
                st.sidebar.success(f"Berhasil memuat {len(user_locations)} titik lokasi!")
        except Exception as e:
            st.sidebar.error(f"Gagal membaca file: {e}")

# -------------------------------
# Eksekusi Optimasi & Simulasi
# -------------------------------
if st.button("🚀 Jalankan Optimasi CVRP & Simulasi (As-Is vs To-Be)", type="primary"):
    if not user_locations:
        st.error("Data lokasi masih kosong. Silakan pilih data sampel, unggah file, atau isi manual.")
        st.stop()

    if not depot_indices:
        st.error("Minimal harus ada 1 titik dengan tipe 'depot'.")
        st.stop()

    primary_depot = depot_indices[0]
    sorted_locs = [user_locations[primary_depot]] + [
        loc for idx, loc in enumerate(user_locations) if idx != primary_depot
    ]

    demands_box = [0 if idx == 0 else loc["demand_box"] for idx, loc in enumerate(sorted_locs)]
    address_list = [loc["name"] for loc in sorted_locs]

    is_valid, msg = validate_fleet_and_demand(demands_box, vehicle_capacities, address_list)
    if not is_valid:
        st.error(msg)
        st.stop()

    if any(lat == 0.0 or lon == 0.0 for lat, lon in [loc["coords"] for loc in sorted_locs]):
        st.error("Koordinat tidak valid (0.0, 0.0). Periksa kembali Latitude dan Longitude.")
        st.stop()

    service_times = [0 if idx == 0 else math.ceil(demands_box[idx] * mean_unload_per_box) for idx in range(len(sorted_locs))]

    data = {
        "address_list": address_list,
        "raw_coords": [loc["coords"] for loc in sorted_locs],
        "demands": demands_box,
        "vehicle_capacities": vehicle_capacities,
        "num_vehicles": num_vehicles,
        "depot": 0,
        "depot_start": parse_time_to_minutes(depot_start_str),
        "service_times": service_times,
        "fuel_cost_per_km": fuel_cost_per_km,
        "driver_cost_per_vehicle": driver_cost_per_vehicle,
    }

    with st.spinner("Menghitung matriks jarak, rute As-Is, optimasi CVRP, dan simulasi Monte Carlo..."):
        data = get_osrm_matrices(data)
        saving_df = compute_saving_matrix(data["distance_matrix"], address_list)
        asis_res = generate_asis_routes(data)
        cvrp_res = solve_cvrp(data)

    if cvrp_res is None:
        st.error("Solusi CVRP tidak ditemukan. Coba tambah jumlah armada atau perbesar kapasitas kendaraan.")
        st.stop()

    mc_asis = run_monte_carlo_simulation(
        asis_res["route_results"],
        data,
        n_replications=n_replications,
        mean_speed_kmh=mean_speed_kmh,
        std_speed_kmh=std_speed_kmh,
        mean_unload_per_box_min=mean_unload_per_box,
        target_max_hours=target_max_hours,
    )
    mc_tobe = run_monte_carlo_simulation(
        cvrp_res["route_results"],
        data,
        n_replications=n_replications,
        mean_speed_kmh=mean_speed_kmh,
        std_speed_kmh=std_speed_kmh,
        mean_unload_per_box_min=mean_unload_per_box,
        target_max_hours=target_max_hours,
    )

    conv_rows = []
    for idx, loc in enumerate(sorted_locs):
        brk = loc["breakdown"]
        conv_rows.append(
            {
                "Titik": "Depot" if idx == 0 else f"Pelanggan {idx}",
                "Nama Lokasi": loc["name"],
                "Pouch (pcs)": loc["pouch_pcs"],
                "Box Pouch": brk["Box Pouch"],
                "Label (pcs)": loc["label_pcs"],
                "Label (Roll)": brk["Label (Roll)"],
                "Box Label": brk["Box Label"],
                "Ribbon (roll)": loc["ribbon_roll"],
                "Box Ribbon": brk["Box Ribbon"],
                "Packaging (pcs)": loc["packaging_pcs"],
                "Box Packaging": brk["Box Packaging"],
                "Hardware (unit)": loc["hardware_unit"],
                "Box Hardware": brk["Box Hardware"],
                "Total Muatan (Box)": loc["demand_box"],
            }
        )

    st.session_state.opt_data = data
    st.session_state.asis_result = asis_res
    st.session_state.cvrp_result = cvrp_res
    st.session_state.saving_df = saving_df
    st.session_state.product_breakdown_df = pd.DataFrame(conv_rows)
    st.session_state.mc_asis = mc_asis
    st.session_state.mc_tobe = mc_tobe

# -------------------------------
# Tampilan Hasil
# -------------------------------
if st.session_state.cvrp_result and st.session_state.asis_result:
    data = st.session_state.opt_data
    asis_res = st.session_state.asis_result
    cvrp_res = st.session_state.cvrp_result
    tobe_routes = cvrp_res["route_results"]
    asis_routes = asis_res["route_results"]

    dist_asis = asis_res["total_distance_km"]
    dist_tobe = cvrp_res["total_distance_km"]
    dist_saving_pct = ((dist_asis - dist_tobe) / dist_asis * 100) if dist_asis > 0 else 0.0

    cost_asis = sum(r["Total Cost"] for r in asis_routes)
    cost_tobe = sum(r["Total Cost"] for r in tobe_routes)
    cost_saving = cost_asis - cost_tobe

    total_boxes = sum(r["Delivered Boxes"] for r in tobe_routes)
    active_cap_tobe = sum(r["Vehicle Capacity (Box)"] for r in tobe_routes)
    util_tobe = (total_boxes / active_cap_tobe * 100) if active_cap_tobe > 0 else 0.0

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Jarak Eksisting (As-Is)", f"{dist_asis:.2f} km")
    k2.metric("Jarak Optimal CVRP (To-Be)", f"{dist_tobe:.2f} km", f"-{dist_saving_pct:.2f}% jarak")
    k3.metric("Total Muatan Terkirim", f"{total_boxes} Box")
    k4.metric("Utilisasi Armada Aktif", f"{util_tobe:.1f}%", f"{cvrp_res['active_vehicles']} dari {data['num_vehicles']} armada")
    k5.metric("Biaya Operasional (To-Be)", f"Rp {cost_tobe:,.0f}", f"Hemat Rp {cost_saving:,.0f}")

    tab1, tab2, tab3 = st.tabs(
        [
            "📊 1. Perbandingan As-Is vs To-Be & Peta (Analisa Rantai Pasok)",
            "🧮 2. Konversi Produk, Saving Matrix & Jadwal Rute (Penelitian Operasional)",
            "🎲 3. Simulasi Stokastik Monte Carlo (Simulasi Sistem)",
        ]
    )

    with tab1:
        st.subheader("🗺️ Visualisasi Peta Jaringan Distribusi")
        map_mode = st.radio(
            "Pilih Skenario Rute pada Peta:",
            ["Rute Optimal CVRP (To-Be)", "Rute Eksisting Otomatis (As-Is)"],
            horizontal=True,
        )
        fallback_coord = data["raw_coords"][0]
        if map_mode == "Rute Optimal CVRP (To-Be)":
            st_folium(create_route_map(tobe_routes, fallback_coord[0], fallback_coord[1], is_asis=False), width=1100, height=480)
        else:
            st_folium(create_route_map(asis_routes, fallback_coord[0], fallback_coord[1], is_asis=True), width=1100, height=480)

        col_t1, col_t2 = st.columns(2)
        with col_t1:
            st.markdown("#### Ringkasan Armada — Rute Optimal CVRP (To-Be)")
            df_tobe_sum = pd.DataFrame(tobe_routes)[
                ["Vehicle", "Route", "Distance (km)", "Delivered Boxes", "Vehicle Capacity (Box)", "Utilization (%)", "Total Cost"]
            ]
            st.dataframe(df_tobe_sum, use_container_width=True)

        with col_t2:
            st.markdown("#### Ringkasan Armada — Rute Eksisting Otomatis (As-Is)")
            df_asis_sum = pd.DataFrame(asis_routes)[
                ["Vehicle", "Route", "Distance (km)", "Delivered Boxes", "Vehicle Capacity (Box)", "Utilization (%)", "Total Cost"]
            ]
            st.dataframe(df_asis_sum, use_container_width=True)

    with tab2:
        st.subheader("📦 Tabel Konversi Pesanan 5 Produk ke Satuan Box")
        st.dataframe(st.session_state.product_breakdown_df, use_container_width=True)

        st.subheader("📐 Matriks Penghematan Jarak (Clarke-Wright Saving Matrix)")
        if not st.session_state.saving_df.empty:
            st.dataframe(st.session_state.saving_df, use_container_width=True)

        st.subheader("📋 Urutan Kunjungan Detail per Armada (To-Be)")
        for route in tobe_routes:
            with st.expander(
                f"Armada {route['Vehicle']} — {route['Route']} ({route['Delivered Boxes']}/{route['Vehicle Capacity (Box)']} Box)",
                expanded=True,
            ):
                stop_df = pd.DataFrame(route["Schedule"])[
                    ["Location", "Stop Type", "Time", "Demand", "Service_Minutes", "Latitude", "Longitude"]
                ]
                st.dataframe(stop_df, use_container_width=True)
                st.download_button(
                    label=f"📥 Download Jadwal Armada {route['Vehicle']} (CSV)",
                    data=stop_df.to_csv(index=False).encode("utf-8"),
                    file_name=f"jadwal_armada_{route['Vehicle']}_cvrp.csv",
                    mime="text/csv",
                    key=f"dl_v_{route['Vehicle']}",
                )

    with tab3:
        st.subheader(f"🎲 Hasil Eksperimen Simulasi Stokastik ({n_replications} Replikasi)")
        mc_asis = st.session_state.mc_asis
        mc_tobe = st.session_state.mc_tobe

        if mc_asis and mc_tobe:
            comp_mc = pd.DataFrame(
                {
                    "Indikator Kinerja": [
                        "Rata-rata Delivery Lead Time (menit)",
                        "Standar Deviasi Lead Time (menit)",
                        "Lead Time Minimum (menit)",
                        "Lead Time Maksimum (menit)",
                        f"Probabilitas Selesai <= {target_max_hours} Jam (%)",
                    ],
                    "Skenario Eksisting (As-Is)": [
                        mc_asis["Mean Lead Time (menit)"],
                        mc_asis["Std Dev (menit)"],
                        mc_asis["Min Lead Time (menit)"],
                        mc_asis["Max Lead Time (menit)"],
                        mc_asis["Probabilitas Tepat Waktu (%)"],
                    ],
                    "Skenario Usulan CVRP (To-Be)": [
                        mc_tobe["Mean Lead Time (menit)"],
                        mc_tobe["Std Dev (menit)"],
                        mc_tobe["Min Lead Time (menit)"],
                        mc_tobe["Max Lead Time (menit)"],
                        mc_tobe["Probabilitas Tepat Waktu (%)"],
                    ],
                }
            )
            st.dataframe(comp_mc, use_container_width=True)

            st.markdown("#### Grafik Perbandingan Delivery Lead Time Antar-Replikasi (Menit)")
            chart_df = pd.DataFrame(
                {
                    "As-Is (Eksisting)": mc_asis["Replications"],
                    "To-Be (Optimal CVRP)": mc_tobe["Replications"],
                }
            )
            st.line_chart(chart_df)

# -------------------------------
# WATERMARK FOOTER
# -------------------------------
st.markdown("---")
st.markdown(
    """
    <div style='text-align: center; color: #888888; font-size: 0.85rem; line-height: 1.6; padding: 10px 0;'>
        Property of Elementary Industrial Laboratory of Industrial Engineering<br>
        <span style='font-size: 0.8rem; color: #aaaaaa;'>
            Made by: Daniel Delbert Ardielry, Alfin Kholid Baihaqi, Gilbert Sonang Mangappu Tua T
        </span>
    </div>
    """,
    unsafe_allow_html=True,
)