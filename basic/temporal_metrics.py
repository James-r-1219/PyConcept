import networkx as nx
from datetime import datetime
from typing import Any, Optional
from pathlib import Path
import pickle
import community as community_louvain
from pathos.multiprocessing import ProcessingPool
import pandas as pd
from collections import defaultdict
from typing import Dict
from tqdm import tqdm
import time
from typing import List, Tuple


class DynamicMetricsBuilder:
    def __init__(self, min_count: int = 0, n_workers: Optional[int] = None):
        """
        Dynamic metrics builder.

        Args:
            min_count: Minimum occurrence threshold for concepts.
            n_workers: Number of parallel worker processes.
        """
        self.min_count = min_count
        self.n_workers = n_workers or min(10, (ProcessingPool().ncpus - 1) if ProcessingPool().ncpus > 1 else 1)
        # print(self.n_workers)

    def build_dynamic_metrics(
            self,
            networks: Dict[datetime, nx.Graph],
            output_dir: Optional[Path] = None
    ) -> Dict[str, Any]:
        """
        Builds dynamic metric matrices based on temporal window networks.

        Args:
            networks: Dictionary of temporal window networks {time_point: network_graph}.
            output_dir: Output directory (optional).

        Returns:
            A dictionary containing all dynamic metrics.
        """
        # Get all time points and nodes
        time_points = sorted(networks.keys())
        all_nodes = set()
        for graph in networks.values():
            all_nodes.update(graph.nodes())
        all_nodes = list(all_nodes)

        # Initialize metric matrices - adding clustering coefficient and eigenvector centrality
        metrics = {
            # Node metrics
            'node_weight': pd.DataFrame(index=all_nodes, columns=time_points),
            'node_degree': pd.DataFrame(index=all_nodes, columns=time_points),
            'node_weighted_degree': pd.DataFrame(index=all_nodes, columns=time_points),
            'node_betweenness': pd.DataFrame(index=all_nodes, columns=time_points),
            'node_closeness': pd.DataFrame(index=all_nodes, columns=time_points),
            'node_clustering_coefficient': pd.DataFrame(index=all_nodes, columns=time_points),
            'node_eigenvector_centrality': pd.DataFrame(index=all_nodes, columns=time_points),
            'participation_coefficient': pd.DataFrame(index=all_nodes, columns=time_points),
            'bridging_coefficient': pd.DataFrame(index=all_nodes, columns=time_points),
            # 'node_constraint': pd.DataFrame(index=all_nodes, columns=time_points),  # New constraint coefficient matrix

            # Edge metrics
            'edge_weight': pd.DataFrame(index=self._get_all_edges(networks), columns=time_points),

            # Core-periphery metrics
            'core_periphery': pd.DataFrame(index=all_nodes, columns=time_points),

            # Overall network metrics
            'network_density': pd.DataFrame(index=['density'], columns=time_points),
            'network_components': pd.DataFrame(index=['components'], columns=time_points),
        }

        # Store additional results for each time point
        additional_results = {
            'community_partitions': {},
            'core_analysis': {}
        }

        # Prepare data for parallel processing
        tasks = [(time_point, networks[time_point]) for time_point in time_points]

        # Process in parallel using pathos
        with ProcessingPool(processes=self.n_workers) as pool:
            results = list(tqdm(
                pool.imap(self._process_time_point, tasks),
                total=len(tasks),
                desc="Calculating dynamic metrics in parallel"
            ))

        # Collect parallel computation results
        print("Integrating parallel computation results...")
        for time_point, result in zip(time_points, results):
            (
                node_metrics, node_weights, edge_weights,
                partition, community_stats, participation_coeffs, bridging_coeffs,
                core_analysis, network_density, network_components
            ) = result

            # Update node metrics
            for metric_name, values in node_metrics.items():
                for node, value in values.items():
                    if node in metrics[metric_name].index:
                        metrics[metric_name].loc[node, time_point] = value

            # Update node weights
            for node, weight in node_weights.items():
                if node in metrics['node_weight'].index:
                    metrics['node_weight'].loc[node, time_point] = weight

            # Update edge weights
            for edge, weight in edge_weights.items():
                if edge in metrics['edge_weight'].index:
                    metrics['edge_weight'].loc[edge, time_point] = weight

            # Update community metrics
            additional_results['community_partitions'][time_point] = partition

            # Update participation and bridging coefficients
            for node, score in participation_coeffs.items():
                if node in metrics['participation_coefficient'].index:
                    metrics['participation_coefficient'].loc[node, time_point] = score

            for node, score in bridging_coeffs.items():
                if node in metrics['bridging_coefficient'].index:
                    metrics['bridging_coefficient'].loc[node, time_point] = score

            # Update core-periphery metrics
            additional_results['core_analysis'][time_point] = core_analysis

            # Save k-core values
            for node, k_core_value in core_analysis['core_numbers'].items():
                if node in metrics['core_periphery'].index:
                    metrics['core_periphery'].loc[node, time_point] = k_core_value

            # Update overall network metrics
            metrics['network_density'].loc['density', time_point] = network_density
            metrics['network_components'].loc['components', time_point] = network_components

        # Add node names (if available)
        if all_nodes:
            for df_name in ['node_weight', 'node_degree', 'node_weighted_degree', 'node_betweenness',
                            'node_closeness', 'node_eigenvector_centrality', 'node_clustering_coefficient',
                            'participation_coefficient', 'bridging_coefficient', 'core_periphery']:
                names = [networks[time_points[-1]].nodes[node].get('name', node) for node in all_nodes]
                metrics[df_name]['name'] = names
                metrics[df_name].set_index('name', append=True, inplace=True)


        # Save results
        if output_dir:
            self.save_metrics(metrics, additional_results, output_dir)

        return {
            'metrics': metrics,
            'additional_results': additional_results
        }

    def _process_time_point(self, task: Tuple[datetime, nx.Graph]) -> Tuple:
        """Calculates metrics for a single time point (with time logging)."""
        time_point, graph = task
        n_nodes = len(graph.nodes())
        sample_size = self._determine_sample_size(n_nodes)

        # print(f"\n{'=' * 50}")
        # print(f"Starting processing for time point: {time_point}")
        # print(f"Network info: {len(graph.nodes())} nodes, {len(graph.edges())} edges")
        # print(f"Betweenness centrality sample size: {sample_size if sample_size is not None else 'full calculation'}")

        start_time = time.time()
        step_times = {}

        # Calculate node metrics
        node_start = time.time()
        node_metrics = self._compute_node_metrics(graph)
        step_times['node_metrics'] = time.time() - node_start
        # print(f"Node metrics: {step_times['node_metrics']:.2f}s")

        # Calculate node weights (node size)
        weight_start = time.time()
        node_weights = {node: graph.nodes[node].get('size', 1) for node in graph.nodes()}
        step_times['node_weights'] = time.time() - weight_start
        # print(f"Node weights: {step_times['node_weights']:.2f}s")

        # Calculate edge metrics
        edge_start = time.time()
        edge_weights = {f"{u}||{v}": data['weight'] for u, v, data in graph.edges(data=True)}
        step_times['edge_weights'] = time.time() - edge_start
        # print(f"Edge weights: {step_times['edge_weights']:.2f}s")

        # Calculate community metrics
        community_start = time.time()
        partition, community_stats = self._compute_community_metrics(graph)
        step_times['community_metrics'] = time.time() - community_start
        # print(f"Community metrics: {step_times['community_metrics']:.2f}s")

        # Calculate participation and bridging coefficients
        pc_bc_start = time.time()
        participation_coeffs = self._compute_participation_coefficient(graph, partition)
        bridging_coeffs = self._compute_bridging_coefficient(graph, partition)
        step_times['pc_bc_metrics'] = time.time() - pc_bc_start
        # print(f"Participation and bridging coefficients: {step_times['pc_bc_metrics']:.2f}s")

        # Calculate core-periphery metrics
        core_start = time.time()
        core_analysis = self._compute_core_periphery_metrics(graph)
        step_times['core_metrics'] = time.time() - core_start
        # print(f"Core-periphery metrics: {step_times['core_metrics']:.2f}s")

        # Calculate overall network metrics
        network_start = time.time()
        network_density = nx.density(graph)
        network_components = nx.number_connected_components(graph)
        step_times['network_metrics'] = time.time() - network_start
        # print(f"Network metrics: {step_times['network_metrics']:.2f}s")

        # Output time for each step
        total_time = time.time() - start_time
        # print(f"\nTime point {time_point} calculation complete - Total time: {total_time:.2f}s")

        return (
            node_metrics, node_weights, edge_weights,
            partition, community_stats, participation_coeffs, bridging_coeffs,
            core_analysis, network_density, network_components
        )

    def _get_all_edges(self, networks: Dict[datetime, nx.Graph]) -> List[str]:
        """Gets all edges present across all time points."""
        all_edges = set()
        for graph in networks.values():
            for u, v in graph.edges():
                all_edges.add(f"{u}||{v}")
        return list(all_edges)

    def _compute_node_metrics(self, graph: nx.Graph) -> Dict[str, Dict]:
        """Calculates node metrics (with time logging)."""
        metrics = {}
        step_times = {}
        n_nodes = len(graph.nodes())

        # Basic metrics - Degree centrality
        start_time = time.time()
        metrics['node_degree'] = dict(graph.degree())
        step_times['degree'] = time.time() - start_time
        # print(f"  - Degree centrality: {step_times['degree']:.2f}s")

        # Weighted degree centrality
        start_time = time.time()
        metrics['node_weighted_degree'] = {
            n: sum(data['weight'] for _, _, data in graph.edges(n, data=True))
            for n in graph.nodes()
        }
        step_times['weighted_degree'] = time.time() - start_time
        # print(f"  - Weighted degree centrality: {step_times['weighted_degree']:.2f}s")

        # Centrality metrics (using approximate algorithms)
        sample_size = self._determine_sample_size(n_nodes)

        # Betweenness centrality
        start_time = time.time()
        if sample_size is None:
            metrics['node_betweenness'] = nx.betweenness_centrality(graph, weight='weight')
        else:
            metrics['node_betweenness'] = nx.betweenness_centrality(
                graph, weight='weight', k=sample_size
            )
        step_times['betweenness'] = time.time() - start_time
        # print(f"  - Betweenness centrality: {step_times['betweenness']:.2f}s")

        # Closeness centrality
        start_time = time.time()
        metrics['node_closeness'] = nx.closeness_centrality(graph)
        step_times['closeness'] = time.time() - start_time
        # print(f"  - Closeness centrality: {step_times['closeness']:.2f}s")

        # Clustering coefficient - New
        start_time = time.time()
        metrics['node_clustering_coefficient'] = nx.clustering(graph, weight='weight')
        step_times['clustering'] = time.time() - start_time
        # print(f"  - Clustering coefficient: {step_times['clustering']:.2f}s")

        # Eigenvector centrality - New
        start_time = time.time()
        metrics['node_eigenvector_centrality'] = nx.eigenvector_centrality(graph, weight='weight', max_iter=1000)
        step_times['eigenvector'] = time.time() - start_time
        # print(f"  - Eigenvector centrality: {step_times['eigenvector']:.2f}s")

        # Output total time for node metrics
        # print(f"Total time for node metrics: {sum(step_times.values()):.2f}s")
        return metrics

    def _compute_community_metrics(self, graph: nx.Graph) -> Tuple[Dict, Dict]:
        """Calculates community metrics."""
        # Community detection
        partition = community_louvain.best_partition(graph, weight='weight')

        # Community statistics
        community_sizes = defaultdict(int)
        for node, comm_id in partition.items():
            community_sizes[comm_id] += 1

        return partition, dict(community_sizes)

    def _compute_participation_coefficient(self, graph: nx.Graph, partition: Dict) -> Dict:
        """Calculates the participation coefficient."""
        pc = {}
        all_communities = set(partition.values())

        for node in graph.nodes():
            # Get total connection strength (weighted degree) of the node
            total_strength = sum(data.get('weight', 1.0) for _, _, data in graph.edges(node, data=True))

            if total_strength == 0:
                pc[node] = 0
                continue

            # Calculate connection strength of the node with each community
            comm_strength = defaultdict(float)
            for neighbor in graph.neighbors(node):
                neighbor_comm = partition.get(neighbor, -1)
                weight = graph[node][neighbor].get('weight', 1.0)
                comm_strength[neighbor_comm] += weight

            # Calculate participation coefficient
            sum_sq = 0
            for comm in all_communities:
                strength_ratio = comm_strength.get(comm, 0) / total_strength
                sum_sq += strength_ratio ** 2

            pc[node] = 1 - sum_sq

        return pc

    def _compute_bridging_coefficient(self, graph: nx.Graph, partition: Dict) -> Dict:
        """Calculates the bridging coefficient."""
        bc = {}

        for node in graph.nodes():
            node_comm = partition.get(node, -1)

            # Calculate total external connection strength of the node
            external_strength = 0
            comm_strength = defaultdict(float)

            for neighbor in graph.neighbors(node):
                neighbor_comm = partition.get(neighbor, -1)
                if neighbor_comm != node_comm:  # Only consider external communities
                    weight = graph[node][neighbor].get('weight', 1.0)
                    comm_strength[neighbor_comm] += weight
                    external_strength += 1

            if external_strength == 0:
                bc[node] = 0
                continue

            # Calculate bridging coefficient
            sum_sq = 0
            for strength in comm_strength.values():
                strength_ratio = strength / external_strength
                sum_sq += strength_ratio ** 2

            bc[node] = 1 - sum_sq

        return bc

    def _compute_core_periphery_metrics(self, graph: nx.Graph) -> Dict:
        """Calculates core-periphery metrics."""
        # Perform k-core decomposition
        try:
            core_numbers = nx.core_number(graph)
        except:
            return {'error': 'k-core decomposition failed'}

        # Determine maximum core number
        max_core = max(core_numbers.values()) if core_numbers else 0

        # Define core layer thresholds
        core_threshold = max(1, max_core - 1)  # Highest or second highest layer
        semi_core_threshold = max(1, max_core // 2)  # Middle layer

        # Layer nodes
        core_nodes = []
        semi_core_nodes = []
        periphery_nodes = []
        node_levels = {}

        for node, k in core_numbers.items():
            if k >= core_threshold:
                core_nodes.append(node)
                node_levels[node] = 2  # Core layer
            elif k >= semi_core_threshold:
                semi_core_nodes.append(node)
                node_levels[node] = 1  # Semi-periphery layer
            else:
                periphery_nodes.append(node)
                node_levels[node] = 0  # Periphery layer

        # Calculate layered metrics
        core_size = len(core_nodes)
        semi_core_size = len(semi_core_nodes)
        periphery_size = len(periphery_nodes)
        total_nodes = core_size + semi_core_size + periphery_size

        # Calculate density for each layer
        core_density = nx.density(graph.subgraph(core_nodes)) if core_size > 1 else 0
        semi_core_density = nx.density(graph.subgraph(semi_core_nodes)) if semi_core_size > 1 else 0
        periphery_density = nx.density(graph.subgraph(periphery_nodes)) if periphery_size > 1 else 0

        return {
            'max_core': max_core,
            'core_nodes': core_nodes,
            'semi_core_nodes': semi_core_nodes,
            'periphery_nodes': periphery_nodes,
            'node_levels': node_levels,
            'core_size': core_size,
            'semi_core_size': semi_core_size,
            'periphery_size': periphery_size,
            'core_proportion': core_size / total_nodes,
            'core_density': core_density,
            'semi_core_density': semi_core_density,
            'periphery_density': periphery_density,
            'core_numbers': core_numbers,  # Add k-core value for each node
        }

    def _determine_sample_size(self, n_nodes: int) -> int:
        """Determines sample size based on network scale."""
        if n_nodes <= 100:
            return None  # Full calculation
        elif n_nodes <= 500:
            return min(200, max(50, n_nodes // 5))
        else:
            return min(500, max(100, n_nodes // 10))

    def save_metrics(
            self,
            metrics: Dict[str, pd.DataFrame],
            additional_results: Dict,
            output_dir: Path,
            filename: str = "dynamic_metrics.pkl"
    ) -> Path:
        """
        Saves dynamic metric results (all to a single pkl file).

        Args:
            metrics: Dictionary of metric DataFrames.
            additional_results: Dictionary of additional results.
            output_dir: Output directory.
            filename: Filename.

        Returns:
            The path to the saved file.
        """
        output_dir.mkdir(parents=True, exist_ok=True)
        file_path = output_dir / filename

        # Prepare data to save
        data_to_save = {
            'metrics': metrics,
            'additional_results': additional_results
        }

        # Save to a single pkl file
        with open(file_path, 'wb') as f:
            pickle.dump(data_to_save, f)

        print(f"Dynamic metric results saved to {file_path}")
        return file_path

    @staticmethod
    def load_metrics(
            input_dir: Path,
            filename: str = "dynamic_metrics.pkl"
    ) -> Dict[str, Any]:
        """
        Loads dynamic metric results (from a single pkl file).

        Args:
            input_dir: Input directory.
            filename: Filename.

        Returns:
            Loaded dictionary of dynamic metric results.
        """
        file_path = input_dir / filename

        if not file_path.exists():
            raise FileNotFoundError(f"File {file_path} not found.")

        with open(file_path, 'rb') as f:
            loaded_data = pickle.load(f)

        print(f"Dynamic metric results loaded from {file_path}")
        return loaded_data

    def get_top_nodes_by_metric(
            self,
            metrics: Dict[str, pd.DataFrame],
            metric_name: str,
            time_point: str,  # String format time point
            n: int = 10,
            ascending: bool = False
    ) -> pd.DataFrame:
        """
        Gets the top nodes sorted by a specified metric (single-level index version).

        Args:
            metrics: Dictionary of dynamic metrics.
            metric_name: Name of the metric (e.g., 'node_weighted_degree').
            time_point: Time point (string format, e.g., '2023-01-01').
            n: Number of top nodes to return.
            ascending: Whether to sort in ascending order (default is descending).

        Returns:
            A DataFrame containing node IDs and metric values.
        """
        # Check if metric exists
        if metric_name not in metrics:
            available_metrics = list(metrics.keys())
            raise ValueError(f"Metric '{metric_name}' not found in the provided metrics dictionary. Available metrics: {available_metrics}")

        # Get the metric matrix
        metric_df = metrics[metric_name]

        # Convert text time point to datetime object
        try:
            # Attempt to parse as datetime object
            dt_time_point = pd.to_datetime(time_point)
        except Exception as e:
            raise ValueError(f"Could not parse time point '{time_point}': {e}")

        # Check if time point exists
        if dt_time_point not in metric_df.columns:
            # Try to find the closest time point
            available_times = [str(col) for col in metric_df.columns]
            closest_time = min(metric_df.columns, key=lambda x: abs(x - dt_time_point))
            print(f"Warning: Time point {time_point} does not exist in metric '{metric_name}'. Available time points: {available_times}")
            print(f"Using the closest time point: {closest_time}")
            dt_time_point = closest_time

        # Extract data for the specified time point
        time_series = metric_df[dt_time_point]

        # Create result DataFrame
        result = pd.DataFrame({
            'node_id': time_series.index,
            'metric_value': time_series.values
        })

        # Sort
        result = result.sort_values(by='metric_value', ascending=ascending)

        # Get top n nodes
        top_nodes = result.head(n).copy()

        # Add time point information
        top_nodes['time_point'] = str(dt_time_point)

        # Reset index
        top_nodes.reset_index(drop=True, inplace=True)

        return top_nodes
