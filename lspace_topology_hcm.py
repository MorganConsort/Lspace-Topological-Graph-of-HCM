#!/usr/bin/env python3
# role: shebang to allow direct execution

"""
L-space topological analysis for HCMC bus sample data (route JSONs).
Outputs Top-10 most traversed stops in the format analogous to Tables 1-4 in Huynh & Barthelemy (2021).
"""
# role: module docstring describing script purpose

import os
# role: import os for file discovery
import glob
# role: import glob to find route*.json files
import json
# role: import json to parse route files
import math
# role: import math for haversine computations
import networkx as nx
# role: import networkx for graph creation and Dijkstra
import pandas as pd
# role: import pandas to tabulate and print results
import numpy as np
# role: numpy for numeric ops
import matplotlib.pyplot as plt
# role: matplotlib for plotting top stops on map
from collections import defaultdict
# role: defaultdict to aggregate counts conveniently

# ---------- Configuration ----------
# role: configuration header for defaults and thresholds
AVG_BUS_SPEED_KMH = 20.0
# role: default assumed average bus speed in km/h when route travel-time is not provided
AVG_BUS_SPEED_MPS = AVG_BUS_SPEED_KMH * 1000.0 / 3600.0
# role: convert km/h to m/s
WALK_SPEED_MPS = 1.3
# role: walking speed used to decide walk-time for pairs within walk threshold
WALK_DISTANCE_THRESHOLD_M = 300.0
# role: maximum walk distance threshold in meters (300 m in the paper)
TOP_K = 10
# role: number of top stops to print (10)

# ---------- Utilities ----------
# role: utilities for distance/time calculations and data handling
def haversine_m(lat1, lon1, lat2, lon2):
    # role: compute great-circle distance in meters between two lat/lon points
    R = 6371000.0
    # role: Earth radius in meters
    phi1 = math.radians(lat1)
    # role: convert lat1 to radians
    phi2 = math.radians(lat2)
    # role: convert lat2 to radians
    dphi = math.radians(lat2 - lat1)
    # role: delta phi in radians
    dlambda = math.radians(lon2 - lon1)
    # role: delta lambda in radians
    a = math.sin(dphi/2.0)**2 + math.cos(phi1)*math.cos(phi2)*math.sin(dlambda/2.0)**2
    # role: haversine formula intermediate a
    c = 2*math.atan2(math.sqrt(a), math.sqrt(1-a))
    # role: haversine central angle
    return R*c
    # role: return distance in meters

def safe_load_json(path):
    # role: loads a json file and returns parsed content
    with open(path, 'r', encoding='utf-8') as f:
        # role: open file with utf-8
        return json.load(f)
        # role: return parsed JSON

# ---------- Data loading ----------
# role: discover route json files in current directory (or /mnt/data)
search_paths = ['route*.json', '*/route*.json', '/mnt/data/route*.json']
# role: candidate glob patterns to locate uploaded JSONs
files = []
# role: start with empty file list
for pattern in search_paths:
    # role: iterate search patterns
    found = glob.glob(pattern)
    # role: glob the pattern
    files.extend(found)
    # role: append found paths

# role: deduplicate and keep only actual json files
files = sorted(set([f for f in files if f.lower().endswith('.json')]))
# role: keep unique json files ending with .json

if not files:
    # role: error if no route json files found
    raise FileNotFoundError("No route JSON files found in current directory or /mnt/data. Place route*.json files here.")

print(f"Found route JSON files: {files}")
# role: print discovered JSON filenames

# role: parse route files and assemble routes list
routes = []
# role: container for each route's station sequence (list of dicts)
for fp in files:
    # role: for each discovered JSON file
    try:
        data = safe_load_json(fp)
        # role: load JSON content
    except Exception as e:
        # role: if loading fails, skip that file and continue
        print(f"Warning: failed to load {fp}: {e}")
        continue
    # role: data might be array of stops or a route-info object; support both
    if isinstance(data, list):
        # role: file looks like routeX.json (list of stop dicts)
        routes.append({'file': fp, 'stops': data})
        # role: append route stop sequence
    elif isinstance(data, dict) and 'timeTableIn' in data or 'routeId' in data:
        # role: maybe route_info.json; we can store but skip for now
        print(f"Loaded route info (not stop list) from {fp}; skipping for L-space build.")
        # role: info JSON loaded but we need stop sequences, so skip here
    else:
        # role: unexpected format
        print(f"Skipping {fp}: unrecognized JSON structure.")
        # role: skip unknown JSON formats

if not routes:
    # role: ensure we actually loaded route stop lists
    raise RuntimeError("No route stop-list JSONs loaded. Provide route*.json (list of station objects).")

# ---------- Build L-space directed graph ----------
# role: create NetworkX DiGraph for L-space
G = nx.DiGraph()
# role: NetworkX directed graph object

# role: map StationId -> (lat, lon, name)
station_meta = {}
# role: collect metadata for nodes

# role: accumulate edge travel times for averaging if multiple routes share the same directed link
edge_travel_samples = defaultdict(list)
# role: dict keyed by (u,v) collecting travel_time samples (seconds)
edge_distance_samples = defaultdict(list)
# role: dict keyed by (u,v) collecting distances (meters)

for route in routes:
    # role: loop through each route object
    stops = route['stops']
    # role: this should be a list of station dicts with StationId, Lat, Lng, StationName, StationOrder
    # sort by StationOrder in case
    stops_sorted = sorted(stops, key=lambda s: s.get('StationOrder', 0))
    # role: ensure direction/sequence by StationOrder
    for s in stops_sorted:
        sid = s.get('StationId')
        # role: station id
        lat = s.get('Lat')
        # role: latitude
        lon = s.get('Lng')
        # role: longitude
        name = s.get('StationName', f"stop_{sid}")
        # role: name with default
        if sid is None or lat is None or lon is None:
            # role: skip malformed station entries
            continue
        # role: store metadata (last write wins but should be same)
        station_meta[sid] = {'lat': float(lat), 'lon': float(lon), 'name': name}
        # role: preserve station metadata

    # role: create directed links between consecutive stops (L-space definition)
    for a, b in zip(stops_sorted, stops_sorted[1:]):
        # role: iterate consecutive pairs
        u = a.get('StationId')
        # role: source station id
        v = b.get('StationId')
        # role: target station id
        if u is None or v is None or u == v:
            # role: skip invalid pairs
            continue
        # role: compute metric distance between nodes
        lat1, lon1 = float(a['Lat']), float(a['Lng'])
        lat2, lon2 = float(b['Lat']), float(b['Lng'])
        d_m = haversine_m(lat1, lon1, lat2, lon2)
        # role: great-circle distance in meters
        # role: estimate travel time using average bus speed
        travel_time_s = d_m / max(AVG_BUS_SPEED_MPS, 1e-6)
        # role: travel time in seconds (avoid division by zero)
        edge_distance_samples[(u, v)].append(d_m)
        # role: add distance sample for averaging
        edge_travel_samples[(u, v)].append(travel_time_s)
        # role: add travel time sample for averaging

# role: after collecting samples, create edges with averaged weights
for (u, v), dlist in edge_distance_samples.items():
    # role: iterate each unique directed edge candidate
    avg_d = float(np.mean(dlist))
    # role: average distance in meters
    avg_t = float(np.mean(edge_travel_samples[(u, v)]))
    # role: average travel time in seconds
    # role: add nodes if not present
    if u not in G:
        mu = station_meta.get(u, {})
        G.add_node(u, name=mu.get('name', str(u)), lat=mu.get('lat'), lon=mu.get('lon'))
        # role: add node u with metadata
    if v not in G:
        mv = station_meta.get(v, {})
        G.add_node(v, name=mv.get('name', str(v)), lat=mv.get('lat'), lon=mv.get('lon'))
        # role: add node v with metadata
    # role: if edge exists already, we will store averaged attributes (take min travel time as safe measure)
    if G.has_edge(u, v):
        # role: if duplicate edge already created, update by averaging
        prev_t = G[u][v].get('travel_time_s')
        # role: previous travel time
        # take average of previous and current
        new_t = float((prev_t + avg_t) / 2.0)
        # role: new averaged travel time
        G[u][v]['travel_time_s'] = new_t
        # role: set attribute
        G[u][v]['distance_m'] = float((G[u][v].get('distance_m', avg_d) + avg_d)/2.0)
        # role: update average distance
    else:
        # role: add edge with attributes
        G.add_edge(u, v, travel_time_s=avg_t, distance_m=avg_d)
        # role: edge added with travel time and distance

print(f"Built L-space directed graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
# role: print basic graph stats

# ---------- All-pairs shortest path (Dijkstra) ----------
# role: compute shortest paths (by travel_time_s) for all ordered stop pairs
nodes = list(G.nodes())
# role: list of node ids in graph
n_nodes = len(nodes)
# role: number of nodes
total_ordered_pairs = n_nodes * (n_nodes - 1)
# role: total number of ordered node pairs (exclude identical pairs)
print(f"Computing shortest paths for {n_nodes} nodes -> {total_ordered_pairs} ordered pairs. This may take time.")
# role: warn about potentially heavy computation

# role: cache pairwise geodesic distances for walk threshold check
coords = {nid: (G.nodes[nid].get('lat'), G.nodes[nid].get('lon')) for nid in nodes}
# role: map node id to (lat, lon)
pair_geo_cache = {}
# role: cache for pairwise distances in meters

def geo_dist_m(u, v):
    # role: compute or fetch geodesic distance between u and v
    if (u, v) in pair_geo_cache:
        # role: return cached
        return pair_geo_cache[(u, v)]
    lat1, lon1 = coords[u]
    lat2, lon2 = coords[v]
    if lat1 is None or lat2 is None:
        # role: missing coords -> return large
        d = float('inf')
    else:
        d = haversine_m(lat1, lon1, lat2, lon2)
    pair_geo_cache[(u, v)] = d
    # role: cache value
    pair_geo_cache[(v, u)] = d
    # role: symmetric cache
    return d
    # role: return geodesic distance

# role: initialize pass-through counters for each node
pass_counts = defaultdict(int)
# role: counts how many ordered pairs' shortest path passes through node (excluding endpoints)

# role: compute shortest paths from each source using Dijkstra (single-source repeated)
for i, src in enumerate(nodes):
    # role: iterate each source node
    # compute lengths and predecessors
    try:
        lengths, paths = nx.single_source_dijkstra(G, source=src, weight='travel_time_s')
        # role: compute shortest path lengths and paths to all reachable nodes
    except Exception as e:
        print(f"Warning: Dijkstra failed for source {src}: {e}")
        continue
    # role: iterate targets
    for tgt, path in paths.items():
        # role: for each reachable target path
        if tgt == src:
            # role: skip trivial same-node pair
            continue
        # role: skip pairs within walking threshold (paper excluded walk pairs from PD/PAD and counted separately)
        gd = geo_dist_m(src, tgt)
        # role: get geodesic distance
        if gd <= WALK_DISTANCE_THRESHOLD_M:
            # role: consider walking as better and do not include this pair in path counting through stops
            # In the study they excluded walking pairs from PD/PAD; for pass-through metric they also excluded walking pairs.
            continue
        # role: path is list of nodes [src, ..., tgt]
        # we count intermediate nodes only (nodes strictly between src and tgt)
        if len(path) <= 2:
            # role: direct neighbors (no intermediate stops)
            continue
        # role: iterate intermediate nodes and increment pass-through count
        for internal in path[1:-1]:
            pass_counts[internal] += 1
            # role: increment for internal node

    # role: progress indicator occasionally
    if (i+1) % 50 == 0 or (i+1) == n_nodes:
        print(f"Processed {i+1}/{n_nodes} sources")

# ---------- Normalize and produce top-k tables ----------
# role: compute fraction of ordered pairs that pass each stop
frac = {}
# role: dictionary stop -> fraction
for nid in nodes:
    count = pass_counts.get(nid, 0)
    # role: get count (0 if missing)
    frac[nid] = (count / total_ordered_pairs) * 100.0  # percentage
    # role: fraction in percent of ordered pairs

# role: prepare pandas DataFrame with stop metadata, counts, and percent
rows = []
# role: rows accumulator
for nid in nodes:
    meta = G.nodes[nid]
    rows.append({
        'stop_id': nid,
        'stop_name': meta.get('name'),
        'lat': meta.get('lat'),
        'lon': meta.get('lon'),
        'passing_count': int(pass_counts.get(nid, 0)),
        'passing_pct': float(frac.get(nid, 0.0))
    })
    # role: append row with metadata and metrics

df = pd.DataFrame(rows)
# role: build DataFrame
df_sorted = df.sort_values('passing_pct', ascending=False).reset_index(drop=True)
# role: sort DataFrame descending by passing percentage

top10 = df_sorted.head(TOP_K).copy()
# role: take top K stops

# role: Format similar to Tables 1-4 in the paper:
def print_table_like(df_top, title):
    # role: print a pandas DataFrame in a friendly table format with percentage rounded like the paper
    print(f"\n{title}\n" + "-"*len(title))
    # role: header
    out = df_top[['stop_id','stop_name','passing_pct']].copy()
    # role: select columns
    out['passing_pct'] = out['passing_pct'].map(lambda x: f"{x:.2f}%")
    # role: format percentage
    print(out.to_string(index=False))
    # role: print table content

# role: In L-space (topological) the result is static — therefore Tables for departure times 07:00, 12:00, 17:00 will be identical.
# role: print 4 tables to match the study layout (1-3 correspond to departure times; 4 is topological)
print_table_like(top10, "Table 1: Percentage of stop pairs passing 10 most traversed bus stops at departure time 07:00 (L-space result)")
# role: print Table 1
print_table_like(top10, "Table 2: Percentage of stop pairs passing 10 most traversed bus stops at departure time 12:00 (L-space result)")
# role: print Table 2
print_table_like(top10, "Table 3: Percentage of stop pairs passing 10 most traversed bus stops at departure time 17:00 (L-space result)")
# role: print Table 3
print_table_like(top10, "Table 4: Percentage of stop pairs passing 10 most traversed bus stops in topological network (L-space)")
# role: print Table 4 (topological)

# ---------- Save numeric CSVs for the four tables ----------
# role: save the top10 table as CSV for reproducibility
out_csv = "top10_most_traversed_stops_topology.csv"
# role: output CSV filename
top10.to_csv(out_csv, index=False)
# role: write CSV to disk
print(f"\nSaved top-10 table CSV to: {out_csv}")
# role: user feedback on saved file

# ---------- Plotting top stops on lat/lon plane ----------
# role: produce a simple scatter map of all stops and highlight top-10
plt.figure(figsize=(8,8))
# role: create new matplotlib figure
all_lons = df['lon'].astype(float)
# role: get all longitudes
all_lats = df['lat'].astype(float)
# role: get all latitudes
plt.scatter(all_lons, all_lats, s=10, alpha=0.4, label='stops')
# role: scatter all stops (small dots)
plt.scatter(top10['lon'].astype(float), top10['lat'].astype(float), s=60, marker='*', label='top10', zorder=5)
# role: highlight top10 stops as stars
for _, r in top10.iterrows():
    plt.text(r['lon'], r['lat'], str(int(r['stop_id'])), fontsize=8, zorder=6)
    # role: label top stops with their IDs
plt.xlabel('Longitude')
# role: x-axis label
plt.ylabel('Latitude')
# role: y-axis label
plt.title('Top 10 most traversed stops (L-space directed graph)')
# role: set title
plt.legend()
# role: add legend
plt.grid(True, linestyle=':', alpha=0.3)
# role: add grid for readability
out_png = "top_stops_map.png"
# role: output map filename
plt.savefig(out_png, dpi=200, bbox_inches='tight')
# role: save figure
print(f"Saved top stops map to: {out_png}")
# role: print path to image
plt.close()
# role: close figure
