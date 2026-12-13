import math
import numpy as np
import pandas as pd
from ortools.constraint_solver import routing_enums_pb2
from ortools.constraint_solver import pywrapcp

# Konstanta konversi 5 jenis produk PT Sarana Karya Industri ke satuan seragam (1 Box)
BOX_CONVERSION = {
    "pouch_pcs_per_box": 2000,
    "label_pcs_per_roll": 5000,
    "label_roll_per_box": 20,       # 20 roll x 5.000 pcs = 100.000 pcs/box
    "ribbon_roll_per_box": 20,
    "packaging_pcs_per_box": 5000,
    "hardware_unit_per_box": 1,
}


def convert_products_to_box(
    pouch_pcs=0,
    label_pcs=0,
    ribbon_roll=0,
    packaging_pcs=0,
    hardware_unit=0,
):
    """Mengonversi pesanan 5 jenis produk menjadi satuan muat seragam (Box)."""
    box_pouch = math.ceil(max(0, pouch_pcs) / BOX_CONVERSION["pouch_pcs_per_box"])
    roll_label = math.ceil(max(0, label_pcs) / BOX_CONVERSION["label_pcs_per_roll"])
    box_label = math.ceil(roll_label / BOX_CONVERSION["label_roll_per_box"])
    box_ribbon = math.ceil(max(0, ribbon_roll) / BOX_CONVERSION["ribbon_roll_per_box"])
    box_packaging = math.ceil(max(0, packaging_pcs) / BOX_CONVERSION["packaging_pcs_per_box"])
    box_hardware = math.ceil(max(0, hardware_unit) / BOX_CONVERSION["hardware_unit_per_box"])

    total_box = box_pouch + box_label + box_ribbon + box_packaging + box_hardware
    breakdown = {
        "Box Pouch": box_pouch,
        "Label (Roll)": roll_label,
        "Box Label": box_label,
        "Box Ribbon": box_ribbon,
        "Box Packaging": box_packaging,
        "Box Hardware": box_hardware,
        "Total Box": total_box,
    }
    return total_box, breakdown


def validate_fleet_and_demand(demands, vehicle_capacities, address_list):
    """Validasi kelayakan kapasitas total dan kapasitas per titik sebelum optimasi."""
    total_demand = sum(demands)
    total_capacity = sum(vehicle_capacities)
    max_capacity = max(vehicle_capacities)

    if total_demand <= 0:
        return False, "Total permintaan seluruh pelanggan adalah 0 box. Isi jumlah pesanan produk terlebih dahulu."

    if total_demand > total_capacity:
        shortage = total_demand - total_capacity
        return False, (
            f"Kapasitas armada tidak mencukupi! Total muatan = {total_demand} box, "
            f"sedangkan total kapasitas {len(vehicle_capacities)} kendaraan = {total_capacity} box "
            f"(kurang {shortage} box). Tambah jumlah kendaraan atau perbesar kapasitasnya."
        )

    for idx, q in enumerate(demands):
        if q > max_capacity:
            return False, (
                f"Permintaan di '{address_list[idx]}' ({q} box) melebihi kapasitas "
                f"kendaraan terbesar ({max_capacity} box)."
            )

    return True, "Valid"


def compute_saving_matrix(distance_matrix, address_list):
    """Menghitung matriks penghematan Clarke-Wright S(i,j) = d(0,i) + d(0,j) - d(i,j)."""
    n = len(address_list)
    rows = []
    for i in range(1, n):
        for j in range(i + 1, n):
            d_0i = distance_matrix[0][i]
            d_0j = distance_matrix[0][j]
            d_ij = distance_matrix[i][j]
            s_ij = d_0i + d_0j - d_ij
            rows.append(
                {
                    "Pelanggan i": address_list[i],
                    "Pelanggan j": address_list[j],
                    "Jarak Depot-i (km)": round(d_0i / 1000, 2),
                    "Jarak Depot-j (km)": round(d_0j / 1000, 2),
                    "Jarak i-j (km)": round(d_ij / 1000, 2),
                    "Saving S_ij (km)": round(s_ij / 1000, 2),
                }
            )
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values(by="Saving S_ij (km)", ascending=False).reset_index(drop=True)


def _build_route_record(
    display_vehicle_id,
    original_vehicle_id,
    node_indices,
    data,
    capacity,
):
    """Menyusun struktur data standar untuk satu rute kendaraan (dipakai oleh As-Is dan To-Be)."""
    depot = data["depot"]
    depot_start = data.get("depot_start", 480)  # Default 08:00 (480 menit)
    dist_matrix = data["distance_matrix"]
    time_matrix = data["time_matrix"]
    demands = data["demands"]
    service_times = data["service_times"]

    route_distance_m = 0
    route_load = 0
    current_time_rel = 0
    route_nodes = []
    route_schedule = []

    for step_idx, node_idx in enumerate(node_indices):
        if step_idx > 0:
            prev_idx = node_indices[step_idx - 1]
            route_distance_m += dist_matrix[prev_idx][node_idx]
            current_time_rel += time_matrix[prev_idx][node_idx]

        demand_here = int(demands[node_idx]) if node_idx != depot else 0
        route_load += demand_here

        abs_arrival = depot_start + current_time_rel
        if step_idx == 0:
            stop_type = "Depot"
        elif step_idx == len(node_indices) - 1:
            stop_type = "Return to Depot"
        elif node_idx == depot:
            stop_type = "Reload Depot"
        else:
            stop_type = "Delivery"

        route_nodes.append(data["address_list"][node_idx])
        route_schedule.append(
            {
                "Location": data["address_list"][node_idx],
                "Time": f"{(abs_arrival // 60) % 24:02d}:{abs_arrival % 60:02d}",
                "Arrival_Minutes": current_time_rel,
                "Demand": demand_here,
                "Service_Minutes": int(service_times[node_idx]) if node_idx != depot else 0,
                "Latitude": data["raw_coords"][node_idx][0],
                "Longitude": data["raw_coords"][node_idx][1],
                "Stop Type": stop_type,
            }
        )

        if node_idx != depot:
            current_time_rel += int(service_times[node_idx])

    distance_km = route_distance_m / 1000.0
    fuel_cost = distance_km * data["fuel_cost_per_km"]
    driver_cost = data["driver_cost_per_vehicle"]
    total_cost = fuel_cost + driver_cost
    utilization = round((route_load / capacity) * 100, 1) if capacity > 0 else 0.0

    return {
        "Vehicle": display_vehicle_id,
        "Original Vehicle ID": original_vehicle_id,
        "Route": " -> ".join(route_nodes),
        "Distance (km)": round(distance_km, 2),
        "Delivered Boxes": route_load,
        "Vehicle Capacity (Box)": capacity,
        "Utilization (%)": utilization,
        "Fuel Cost": round(fuel_cost, 2),
        "Driver Cost": round(driver_cost, 2),
        "Total Cost": round(total_cost, 2),
        "Total Time (mins)": current_time_rel,
        "Return Time": f"{((depot_start + current_time_rel) // 60) % 24:02d}:{(depot_start + current_time_rel) % 60:02d}",
        "Schedule": route_schedule,
        "Node Indices": node_indices,
        "Coordinates": [data["raw_coords"][i] for i in node_indices],
    }


def generate_asis_routes(data):
    """
    Menghitung skenario As-Is secara otomatis berdasarkan urutan pesanan masuk
    dan alokasi kapasitas berurutan (tanpa optimasi jarak tempuh).
    """
    depot = data["depot"]
    num_vehicles = data["num_vehicles"]
    capacities = data["vehicle_capacities"]
    demands = data["demands"]
    n_nodes = len(data["address_list"])

    vehicle_nodes = [[depot] for _ in range(num_vehicles)]
    vehicle_loads = [0 for _ in range(num_vehicles)]
    current_v = 0

    for cust_idx in range(1, n_nodes):
        q = int(demands[cust_idx])
        if q == 0:
            continue

        assigned = False
        for offset in range(num_vehicles):
            v_idx = (current_v + offset) % num_vehicles
            if vehicle_loads[v_idx] + q <= capacities[v_idx]:
                vehicle_nodes[v_idx].append(cust_idx)
                vehicle_loads[v_idx] += q
                current_v = v_idx
                assigned = True
                break

        if not assigned:
            largest_v = int(np.argmax(capacities))
            if vehicle_nodes[largest_v][-1] != depot:
                vehicle_nodes[largest_v].append(depot)
            vehicle_nodes[largest_v].append(cust_idx)
            vehicle_loads[largest_v] += q

    route_results = []
    display_id = 0
    for v_idx in range(num_vehicles):
        if len(vehicle_nodes[v_idx]) > 1:
            vehicle_nodes[v_idx].append(depot)
            display_id += 1
            rec = _build_route_record(
                display_vehicle_id=display_id,
                original_vehicle_id=v_idx + 1,
                node_indices=vehicle_nodes[v_idx],
                data=data,
                capacity=capacities[v_idx],
            )
            route_results.append(rec)

    total_distance_km = round(sum(r["Distance (km)"] for r in route_results), 2)
    return {
        "route_results": route_results,
        "total_distance_km": total_distance_km,
        "active_vehicles": len(route_results),
    }


def solve_cvrp(data):
    """Otak Optimasi CVRP (To-Be) dengan jumlah kendaraan dinamis dan kapasitas Box."""
    depot = data["depot"]
    num_vehicles = data["num_vehicles"]
    capacities = data["vehicle_capacities"]

    manager = pywrapcp.RoutingIndexManager(
        len(data["distance_matrix"]),
        num_vehicles,
        depot,
    )
    routing = pywrapcp.RoutingModel(manager)

    def distance_callback(from_index, to_index):
        from_node = manager.IndexToNode(from_index)
        to_node = manager.IndexToNode(to_index)
        return int(data["distance_matrix"][from_node][to_node])

    distance_callback_index = routing.RegisterTransitCallback(distance_callback)
    routing.SetArcCostEvaluatorOfAllVehicles(distance_callback_index)

    def demand_callback(from_index):
        from_node = manager.IndexToNode(from_index)
        return int(data["demands"][from_node])

    demand_callback_index = routing.RegisterUnaryTransitCallback(demand_callback)
    routing.AddDimensionWithVehicleCapacity(
        demand_callback_index,
        0,
        capacities,
        True,
        "Capacity",
    )

    search_parameters = pywrapcp.DefaultRoutingSearchParameters()
    search_parameters.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.SAVINGS
    search_parameters.local_search_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    search_parameters.time_limit.seconds = 8

    solution = routing.SolveWithParameters(search_parameters)
    if solution is None:
        return None

    route_results = []
    display_id = 0

    for vehicle_id in range(num_vehicles):
        index = routing.Start(vehicle_id)
        node_indices = []
        route_load = 0

        while not routing.IsEnd(index):
            node_idx = manager.IndexToNode(index)
            node_indices.append(node_idx)
            route_load += int(data["demands"][node_idx])
            index = solution.Value(routing.NextVar(index))

        end_node = manager.IndexToNode(index)
        node_indices.append(end_node)

        if route_load > 0:
            display_id += 1
            rec = _build_route_record(
                display_vehicle_id=display_id,
                original_vehicle_id=vehicle_id + 1,
                node_indices=node_indices,
                data=data,
                capacity=capacities[vehicle_id],
            )
            route_results.append(rec)

    total_distance_km = round(sum(r["Distance (km)"] for r in route_results), 2)
    return {
        "route_results": route_results,
        "total_distance_km": total_distance_km,
        "active_vehicles": len(route_results),
    }


def run_monte_carlo_simulation(
    routes,
    data,
    n_replications=500,
    mean_speed_kmh=35.0,
    std_speed_kmh=6.0,
    mean_unload_per_box_min=1.5,
    std_unload_per_box_min=0.3,
    target_max_hours=8.0,
):
    """
    Simulasi Stokastik Monte Carlo untuk menguji keandalan Delivery Lead Time
    terhadap variabilitas kecepatan jalan dan durasi bongkar muat per box.
    """
    if not routes:
        return None

    rng = np.random.default_rng(seed=42)
    dist_matrix = data["distance_matrix"]
    demands = data["demands"]
    depot = data["depot"]
    target_max_min = target_max_hours * 60.0

    replication_makespans = []

    for _ in range(n_replications):
        vehicle_times = []
        for route in routes:
            node_indices = route["Node Indices"]
            total_min = 0.0
            for step in range(len(node_indices) - 1):
                u = node_indices[step]
                v = node_indices[step + 1]
                jarak_km = dist_matrix[u][v] / 1000.0

                speed = max(10.0, rng.normal(mean_speed_kmh, std_speed_kmh))
                travel_min = (jarak_km / speed) * 60.0

                unload_min = 0.0
                if v != depot:
                    boxes = demands[v]
                    rate = max(0.3, rng.normal(mean_unload_per_box_min, std_unload_per_box_min))
                    unload_min = boxes * rate

                total_min += travel_min + unload_min
            vehicle_times.append(total_min)

        replication_makespans.append(max(vehicle_times) if vehicle_times else 0.0)

    arr = np.array(replication_makespans)
    on_time_prob = float(np.mean(arr <= target_max_min) * 100.0)

    return {
        "Mean Lead Time (menit)": round(float(np.mean(arr)), 2),
        "Std Dev (menit)": round(float(np.std(arr)), 2),
        "Min Lead Time (menit)": round(float(np.min(arr)), 2),
        "Max Lead Time (menit)": round(float(np.max(arr)), 2),
        "Probabilitas Tepat Waktu (%)": round(on_time_prob, 1),
        "Replications": replication_makespans,
    }