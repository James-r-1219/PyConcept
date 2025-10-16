"""
PyConcept Test Script
Used for line-by-line testing and debugging of package functionalities.

Functionality Overview:
1. Fetch concept data from OpenAlex.
2. Build temporal networks.
3. Calculate dynamic metrics.
4. Detect concept burst points.
5. Predict burst probabilities.
6. Analyze causal relationships.
7. Analyze community evolution.
8. Visualize results.
"""

import sys
from pathlib import Path

# Get current working directory and add project path to system path
project_root = Path.cwd().parent  # Assumes project root is the parent directory of current directory
sys.path.append(str(project_root))
print(f"Project root directory: {project_root}")

# Import PyConcept modules
try:
    from pyConcept.basic.data_fetch import OpenAlexDataFetcher
    from pyConcept.basic.temporal_network import TemporalNetworkBuilder
    from pyConcept.basic.temporal_metrics import DynamicMetricsBuilder
    from pyConcept.basic.burst_detection import BurstConceptAnalyzer
    from pyConcept.basic.burst_prediction import BurstConceptPredictor
    from pyConcept.basic.community_analysis import DynamicCommunityAnalyzer
    from pyConcept.basic.granger_causality import GrangerCausalityAnalyzer

    print("PyConcept modules imported successfully!")
except ImportError as e:
    print(f"Failed to import PyConcept modules: {e}")
    sys.exit(1)

# =============================================================================
# Configuration Parameters
# =============================================================================

# Concept ID configuration - Using Systemic Lupus Erythematosus (SLE) as the test concept
CONCEPT_ID = "https://openalex.org/C2776912625"  # SLE Concept ID
START_DATE = "2005-01-01"  # Start date for data
END_DATE = "2025-09-30"    # End date for data
MAX_RECORDS = 99999        # Maximum number of records (use small data for testing)
OUTPUT_DIR = project_root / "test_results"  # Output directory
OUTPUT_DIR.mkdir(exist_ok=True)  # Create output directory if it doesn't exist

# =============================================================================
# Step 1: Data Acquisition and Preprocessing
# =============================================================================

print("\n" + "="*50)
print("Step 1: Fetching Concept Data...")
print("="*50)

# Initialize data fetcher
fetcher = OpenAlexDataFetcher()
# Update concept cache (ensure latest concept data)
fetcher.update_concept_cache()

# Fetch data from OpenAlex
data = fetcher.fetch_data(
    concept_id=CONCEPT_ID,              # Target concept ID
    from_publication_date=START_DATE,   # Start date
    to_publication_date=END_DATE,       # End date
    max_records=MAX_RECORDS             # Maximum records
)

print(f"Fetched {len(data)} records.")
print(f"Data preview:\n{data.head(2)}")  # Display first 2 rows of data

# Data save and load test
fetcher.save_data(data, OUTPUT_DIR)     # Save data to file
data = fetcher.load_data(OUTPUT_DIR)    # Load data from file
print(fetcher.describe_data(data))      # Display data description

# =============================================================================
# Step 2: Temporal Network Construction
# =============================================================================

print("\n" + "="*50)
print("Step 2: Building Temporal Networks...")
print("="*50)

# Initialize temporal network builder
network_builder = TemporalNetworkBuilder()
# Build temporal networks (6-month time window)
networks = network_builder.build_temporal_networks(data, window_size=6)

# Save and load network data
network_builder.save_networks(networks, output_dir=OUTPUT_DIR)
networks = network_builder.load_networks(OUTPUT_DIR)
# Display network description
print(network_builder.describe_temporal_networks(networks, data, window_size=6))

# =============================================================================
# Step 3: Dynamic Metrics Calculation
# =============================================================================

print("\n" + "="*50)
print("Step 3: Calculating Dynamic Metrics...")
print("="*50)

# Initialize dynamic metrics builder
analyzer1 = DynamicMetricsBuilder()
# Build dynamic metrics (including node centrality, community partitions, etc.)
metrics = analyzer1.build_dynamic_metrics(networks)

# Save and load metrics data
analyzer1.save_metrics(metrics['metrics'], metrics['additional_results'], output_dir=OUTPUT_DIR)
metrics = analyzer1.load_metrics(OUTPUT_DIR)

# Get top nodes at a specific time point (sorted by weighted degree)
top_nodes = analyzer1.get_top_nodes_by_metric(
    metrics['metrics'],                          # Metrics data
    metric_name='node_weighted_degree',          # Metric name: weighted degree
    time_point='2015-09-30 00:00:00',            # Time point
    n=10                                         # Top 10 nodes
)

# =============================================================================
# Step 4: Burst Point Detection
# =============================================================================

print("\n" + "="*50)
print("Step 4: Detecting Concept Burst Points...")
print("="*50)

# Initialize burst point analyzer (set minimum time series length)
analyzer = BurstConceptAnalyzer(min_series_length=6)

# 4.1 Build global differential distribution model (for identifying abnormal growth)
global_model = analyzer.build_global_diff_model(
    metrics=metrics['metrics'],                  # Metrics data
    target_metric='node_weighted_degree',        # Target metric: weighted degree
    remove_extreme=True,                         # Remove extreme values
    extreme_threshold=0.001                      # Extreme value threshold
)

# 4.2 Detect burst points
burst_results = analyzer.detect_burst_points(
    metrics=metrics['metrics'],                  # Metrics data
    target_metric='node_weighted_degree',        # Target metric
    significance_level=0.1,                      # Significance level (10%)
    platform_window=5,                           # Plateau window size
    min_platform_stability=0.3,                  # Minimum plateau stability threshold
    min_final_value=200                          # Minimum final value threshold
)

# 4.3 Get list of nodes with detected bursts
burst_nodes_dict = burst_results['burst_results']
# Filter nodes that have burst points (number of burst points > 0)
meaningful_nodes = [(node, len(bursts)) for node, bursts in burst_nodes_dict.items() if bursts]
# Sort by number of burst points in descending order
meaningful_nodes_sorted = sorted(meaningful_nodes, key=lambda x: x[1], reverse=True)

# 4.4 Select target node for detailed analysis (choose the node with most burst points)
target_node = meaningful_nodes_sorted[1][0] if len(meaningful_nodes_sorted) > 1 else meaningful_nodes_sorted[0][0]
print(f"\nSelected node {target_node} for detailed analysis.")

# View burst point details for this node
node_bursts = burst_nodes_dict[target_node]
print(f"Burst point details for node {target_node}:")
for i, burst in enumerate(node_bursts):
    print(f"Burst Point {i + 1}:")
    print(f"  Time: {burst['burst_time']}")              # Burst time
    print(f"  Relative Increase: {burst['relative_increase']:.2%}") # Relative increase rate
    print(f"  Platform Stability: {burst['platform_stability']:.3f}") # Platform stability

# 4.5 Save temporary data
analyzer.save_temp_data(output_dir=OUTPUT_DIR)

# 4.6 Export burst point results to file
export_df = analyzer.export_burst_results(
    burst_results=burst_results,    # Burst results
    metrics=metrics['metrics'],     # Metrics data
    output_dir=OUTPUT_DIR           # Output directory
)

# 4.7 Plot burst point analysis
analyzer.plot_burst_analysis(
    node=target_node,                               # Target node
    metrics_list=['node_weighted_degree', 'node_betweenness', 'participation_coefficient'], # Metrics to plot
    metrics=metrics['metrics'],                     # Metrics data
    burst_results=burst_results,                    # Burst results
    output_dir=OUTPUT_DIR                           # Output directory
)

# =============================================================================
# Step 5: Burst Probability Prediction
# =============================================================================

print("\n" + "="*50)
print("Step 5: Predicting Burst Probabilities...")
print("="*50)

# Initialize burst predictor
predictor = BurstConceptPredictor()

# 5.1 Prepare training data (feature engineering)
X, y = predictor.prepare_training_data(
    networks,              # Temporal network data
    metrics['metrics'],    # Dynamic metrics
    burst_results,         # Burst detection results
    min_history_length=8,  # Minimum history length
    short_window=3,        # Short-term window size
    long_window=8          # Long-term window size
)

# 5.2 Train prediction model
training_results = predictor.train_model(
    X, y,                           # Features and target variables
    test_size=0.3,                  # Test set proportion
    model_type='random_forest',     # Model type: Random Forest
    n_folds=5                       # Number of cross-validation folds
)

# 5.3 Predict burst probabilities
target_nodes = metrics['metrics']['node_weighted_degree'].index[3]  # Select the 4th node for prediction
predictions = predictor.predict_burst_probability(
    networks,              # Temporal networks
    metrics['metrics'],    # Dynamic metrics
    burst_results,         # Burst results
    target_nodes=target_nodes,     # Target nodes
    short_window=3,                # Short-term window
    long_window=8,                 # Long-term window
    min_history_length=8           # Minimum history length
)

# 5.4 Save the trained model
predictor.save_model(OUTPUT_DIR)

# =============================================================================
# Step 6: Granger Causality Analysis
# =============================================================================

print("\n" + "="*50)
print("Step 6: Analyzing Causal Relationships...")
print("="*50)

# Initialize Granger causality analyzer
granger_analyzer = GrangerCausalityAnalyzer(
    max_lag=6,              # Maximum lag order
    significance_level=0.01  # Significance level (1%)
)

# Extract node list from burst nodes
node_list = [node for node, count in meaningful_nodes]

# 6.1 Analyze causal relationships between burst points
causality_results = granger_analyzer.analyze_causality_network(
    metrics['metrics'],      # Dynamic metrics data
    burst_nodes=node_list,   # List of burst nodes
    metric='node_weighted_degree'  # Metric used
)

# 6.2 Identify significant causal relationships
causal_relationships = granger_analyzer.identify_causal_relationships(causality_results)

# 6.3 Export full causal relationships table
full_table = granger_analyzer.export_causal_relationships_table(
    causal_relationships,    # Causal relationship results
    output_dir=OUTPUT_DIR    # Output directory
)

# 6.4 Define a list of burst concepts of interest (concept ID and name mapping)
burst_concepts_list = [
    ('https://openalex.org/C2777209026', 'Inflammasome'),
    ('https://openalex.org/C145059251', 'microRNA'),
    ('https://openalex.org/C2775941666', 'Overlap syndrome'),
    ('https://openalex.org/C127561419', 'Downregulation and upregulation'),
    ('https://openalex.org/C20518536', 'Microvesicles'),
    ('https://openalex.org/C2779613421', 'Macrophage activation syndrome'),
    ('https://openalex.org/C46111723', 'Proteomics'),
    ('https://openalex.org/C20518536', 'Microvesicles'),
    ('https://openalex.org/C2777385706', 'Autoimmune hemolytic anemia'),
    ('https://openalex.org/C20518536', 'Microvesicles'),
]

# 6.5 Extract causal relationship results for specific nodes
filtered_table = granger_analyzer.extract_causal_relationships_for_nodes(
    causal_relationships,    # Causal relationship results
    node_list=[node_id for node_id, _ in burst_concepts_list],  # List of nodes of interest (IDs only)
    output_dir=OUTPUT_DIR    # Output directory
)

# 6.6 Visualize causal network
granger_analyzer.visualize_causal_network(
    causal_relationships,                    # Causal relationship data
    output_file="causal_network.html",       # Output filename
    title="Burst Point Granger Causality Network"  # Chart title
)

# 6.7 Describe causal network characteristics
description = granger_analyzer.describe_causal_relationships(causal_relationships)
print(description)

# =============================================================================
# Step 7: Community Evolution Analysis
# =============================================================================

print("\n" + "="*50)
print("Step 7: Analyzing Community Evolution...")
print("="*50)

# Initialize community analyzer
analyzer2 = DynamicCommunityAnalyzer()

# Get community partition data from metrics results
community_partitions = metrics['additional_results']['community_partitions']

# Extract node IDs from the burst concepts list
node_id_list_for_community = [node[0] for node in burst_concepts_list]


# 7.1 Build community evolution network
evolution_network = analyzer2.build_community_evolution_network(community_partitions)

# 7.2 Analyze community feature metrics
# Note: For analyze_communities, the node_list should contain the actual node IDs used in the network,
# which are expected to be tuples like ('ID', 'Name') if a MultiIndex is used.
# If your 'node_weighted_degree' index is just the ID strings, then `node_list` can be simple strings.
# Assuming here that `node_list` should be the actual indices of `metrics['metrics']`
# We'll use the original `node_list` from the `meaningful_nodes` for consistency with how metrics are indexed.
comm_metrics = analyzer2.analyze_communities(networks, community_partitions)

# 7.3 Get community evolution trajectory for nodes
# The `node_list` passed here should be the actual node keys from your `metrics` DataFrames,
# which appear to be tuples `(concept_id, concept_name)` based on your `get_top_nodes_by_metric` usage.
# Let's reconstruct it using the actual keys if possible, or use the original node_list for simplicity.
# For demonstration, we'll use a sample of node keys from the metrics DataFrame's index.
# It's important that these keys match the format in `node_trajectories`.
sample_nodes_for_trajectory = list(metrics['metrics']['node_weighted_degree'].index[:5]) # Take first 5 nodes as example

nodes_trajectory = analyzer2.get_trajectory_for_nodes(sample_nodes_for_trajectory, community_partitions)


# 7.4 Get detailed evolution data for a single node
# Ensure `node` is in the correct format for `get_node_community_evolution`
# Based on your `get_top_nodes_by_metric` and `_extract_features`, node IDs seem to be `('ID', 'Name')` tuples.
# Let's use `target_node` from Step 4 as an example, which is already in the correct tuple format.
node_for_evolution_analysis = target_node # Example node from burst detection

evolution_data = analyzer2.get_node_community_evolution(node_for_evolution_analysis, community_partitions)


# 7.5 Generate node community features table
# The `node_list` for this function expects `List[Tuple[str, str]]`.
# `burst_concepts_list` is already in this format.
df = analyzer2.generate_node_community_features_table(
    node_list=burst_concepts_list,      # Node list
    community_features=comm_metrics,    # Community feature metrics
    node_trajectories=nodes_trajectory, # Node trajectory data
    output_dir=OUTPUT_DIR               # Output directory
)

# 7.6 Visualize node's community evolution
if "evolution_subgraph" in evolution_data and evolution_data["evolution_subgraph"].number_of_nodes() > 0:
    analyzer2.visualize_node_community_evolution(
        evolution_data["evolution_subgraph"],  # Evolution subgraph data
        output_file=f"{OUTPUT_DIR}/community_evolution_{node_for_evolution_analysis[1]}.html"  # Output filename
    )
else:
    print(f"No sufficient evolution data to visualize for node {node_for_evolution_analysis[1]}.")


print("\n" + "="*50)
print("All analysis steps completed!")
print(f"Results saved to: {OUTPUT_DIR}")
print("="*50)
