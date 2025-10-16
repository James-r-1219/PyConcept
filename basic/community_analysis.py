import networkx as nx
import numpy as np
from collections import defaultdict, deque
from typing import Dict, List, Tuple, Any, Set, Optional
from datetime import datetime
from pathlib import Path
import pandas as pd
import community as community_louvain
import pickle
from tqdm import tqdm
from pyvis.network import Network

class DynamicCommunityAnalyzer:
    def __init__(self):
        """
        Dynamic community analyzer.
        No longer binds network and community partition data during initialization.
        """
        # Initialize storage structures
        self.community_features = {}
        self.node_trajectories = defaultdict(dict)
        self.evolution_net = None


    def build_community_evolution_network(
            self,
            community_partitions: Dict[datetime, Dict[str, int]],
            jaccard_threshold: float = 0.2
    ) -> nx.DiGraph:
        """
        Builds a community evolution network (based on Jaccard similarity).

        Args:
            community_partitions: Community partition for each time point {time_point: {node: community_ID}}.
            jaccard_threshold: Jaccard similarity threshold.

        Returns:
            A directed graph of community evolution.
        """
        evolution_net = nx.DiGraph()
        time_points = sorted(community_partitions.keys())
        community_info = {}  # Stores community information for each time point {time_point: {community_ID: set_of_nodes}}

        # Collect community information
        for time_point, partition in community_partitions.items():
            communities = defaultdict(set)
            for node, comm_id in partition.items():
                communities[comm_id].add(node)
            community_info[time_point] = communities

            # Add nodes to the evolution network
            for comm_id, nodes in communities.items():
                node_id = f"{time_point.strftime('%Y-%m')}_c{comm_id}"
                evolution_net.add_node(
                    node_id,
                    time=time_point,
                    community_id=comm_id,
                    size=len(nodes),
                    nodes=nodes
                )

        # Add edges (based on Jaccard similarity)
        for i in range(len(time_points) - 1):
            t1 = time_points[i]
            t2 = time_points[i + 1]
            comms_t1 = community_info[t1]
            comms_t2 = community_info[t2]

            for comm_id1, nodes1 in comms_t1.items():
                node_id1 = f"{t1.strftime('%Y-%m')}_c{comm_id1}"
                for comm_id2, nodes2 in comms_t2.items():
                    node_id2 = f"{t2.strftime('%Y-%m')}_c{comm_id2}"
                    intersection = len(nodes1 & nodes2)
                    union = len(nodes1 | nodes2)
                    jaccard = intersection / union if union > 0 else 0

                    if jaccard >= jaccard_threshold:
                        evolution_net.add_edge(
                            node_id1, node_id2,
                            weight=jaccard,
                            intersection=intersection,
                            source_size=len(nodes1),
                            target_size=len(nodes2)
                        )

        self.evolution_net = evolution_net
        return evolution_net

    def analyze_communities(
            self,
            networks: Dict[datetime, nx.Graph],
            community_partitions: Dict[datetime, Dict[str, int]]
    ) -> Dict[datetime, Dict[int, Dict]]:
        """
        Analyzes community features and node trajectories (calculating weighted degree independently).

        Args:
            networks: Dictionary of temporal window networks {time_point: network_graph}.
            community_partitions: Community partition for each time point {time_point: {node: community_ID}}.

        Returns:
            A dictionary of community features {time_point: {community_ID: feature_dictionary}}.
        """
        time_points = sorted(networks.keys())

        # Analyze community features for each time point
        for time_point in tqdm(time_points, desc="Analyzing time points"):
            self.community_features[time_point] = {}
            partition = community_partitions[time_point]
            graph = networks[time_point]

            # Calculate overall network modularity
            overall_modularity = community_louvain.modularity(partition, graph, weight='weight')

            # Group nodes by community
            communities = defaultdict(set)
            for node, comm_id in partition.items():
                communities[comm_id].add(node)
                self.node_trajectories[node][time_point] = comm_id

            # Analyze each community
            for comm_id, nodes in communities.items():
                # Extract community subgraph
                subgraph = graph.subgraph(nodes)

                # Calculate weighted degree within the subgraph
                w_degrees = []
                for node in nodes:
                    # Calculate weighted degree of the node in the subgraph
                    w_degree = subgraph.degree(node, weight='weight')
                    w_degrees.append((node, w_degree))

                # Sort by weighted degree
                w_degrees.sort(key=lambda x: x[1], reverse=True)

                # Get the top three core nodes, and retrieve node names from the network graph
                core_nodes = []
                for i in range(min(3, len(w_degrees))):
                    node_id = w_degrees[i][0]
                    # Get node name from the network graph
                    node_name = graph.nodes[node_id].get('name', node_id) if node_id in graph.nodes else node_id

                    core_nodes.append({
                        'node': node_name,  # Use node name
                        'node_id': node_id,  # Keep original node ID
                        'weighted_degree': w_degrees[i][1]
                    })

                # Calculate internal community features
                features = {
                    'size': len(nodes),
                    'node_list': list(nodes),
                    'core_nodes': core_nodes,  # Add core nodes (converted to names)
                    'internal_density': nx.density(subgraph),
                    'average_degree': np.mean([d for n, d in subgraph.degree()]) if len(nodes) > 0 else 0,
                    'average_weighted_degree': np.mean([d for n, d in subgraph.degree(weight='weight')]) if len(
                        nodes) > 0 else 0,
                    'cohesion': self._compute_community_cohesion(subgraph),
                    'isolation': self._compute_community_isolation(graph, subgraph, nodes),
                    'core_periphery_structure': self._analyze_core_periphery(subgraph),
                    'clustering_coefficient': self._compute_community_clustering(subgraph),
                    'path_metrics': self._compute_community_path_metrics(subgraph),
                    'overall_modularity': overall_modularity
                }

                self.community_features[time_point][comm_id] = features

        return self.community_features

    def _get_node_trajectory(
            self,
            node: str,
            community_partitions: Optional[Dict[datetime, Dict[str, int]]] = None
    ) -> List[Tuple[datetime, int]]:
        """
        Retrieves the community trajectory for a single node (as a time-sorted list).

        Args:
            node: Node ID.
            community_partitions: Optional. Community partition for each time point. If None, uses internally stored trajectories.

        Returns:
            A time-sorted list of community trajectories [(time_point, community_ID)].
        """
        # Get trajectory in original dictionary format
        if community_partitions is not None:
            trajectory_dict = {}
            for time_point, partition in community_partitions.items():
                if node in partition:
                    trajectory_dict[time_point] = partition[node]
        else:
            # Use internally stored trajectories
            trajectory_dict = self.node_trajectories.get(node, {})

        # Convert to a time-sorted list
        sorted_trajectory = sorted(
            [(time_point, comm_id) for time_point, comm_id in trajectory_dict.items()],
            key=lambda x: x[0]  # Sort by time point
        )

        return sorted_trajectory

    def get_trajectory_for_nodes(
            self,
            nodes: List[str],
            community_partitions: Optional[Dict[datetime, Dict[str, int]]] = None
    ) -> Dict[str, List[Tuple[datetime, int]]]:
        """
        Retrieves community trajectories for multiple nodes (as time-sorted lists).

        Args:
            nodes: List of node IDs.
            community_partitions: Optional. Community partition for each time point. If None, uses internally stored trajectories.

        Returns:
            Dictionary: {node_ID: [(time_point, community_ID)]}.
        """
        trajectories = {}
        for node in nodes:
            trajectories[node] = self._get_node_trajectory(node, community_partitions)
        return trajectories

    def get_community_trajectory(
            self,
            time_point: datetime,
            comm_id: int
    ) -> Dict[datetime, List[Dict]]:
        """
        Retrieves the evolution trajectory of a specific community (based on the community evolution network).
        Returns a list of all associated community features for each time point.

        Args:
            time_point: Starting time point.
            comm_id: Starting community ID.

        Returns:
            Dictionary: {time_point: [community_feature1, community_feature2, ...]}.
        """
        if self.evolution_net is None:
            raise ValueError("Community evolution network must be built first.")

        start_node_id = f"{time_point.strftime('%Y-%m')}_c{comm_id}"
        if start_node_id not in self.evolution_net:
            return {}

        # Use BFS to traverse the evolution network and collect all nodes
        visited = set()
        queue = deque([start_node_id])
        trajectory = defaultdict(list)

        while queue:
            current_node_id = queue.popleft()
            if current_node_id in visited:
                continue
            visited.add(current_node_id)

            # Parse node ID
            node_time_str, comm_str = current_node_id.split('_c')
            node_time = datetime.strptime(node_time_str, '%Y-%m')
            node_comm_id = int(comm_str)

            # Get features and add to trajectory
            if node_time in self.community_features and node_comm_id in self.community_features[node_time]:
                features = self.community_features[node_time][node_comm_id]
                trajectory[node_time].append(features)

            # Add successors
            for successor in self.evolution_net.successors(current_node_id):
                if successor not in visited:
                    queue.append(successor)

        return dict(trajectory)

    # Helper methods remain unchanged
    def _compute_community_cohesion(self, subgraph: nx.Graph) -> float:
        """Calculates community cohesion."""
        if subgraph.number_of_nodes() < 2:
            return 0
        return nx.density(subgraph)

    def _compute_community_isolation(self, full_graph: nx.Graph, subgraph: nx.Graph, nodes: Set) -> float:
        """Calculates community isolation (ratio of internal to external connections)."""
        internal_edges = subgraph.number_of_edges()

        # Calculate number of connections between the community and external nodes
        external_edges = 0
        for node in nodes:
            for neighbor in full_graph.neighbors(node):
                if neighbor not in nodes:
                    external_edges += 1

        total_edges = internal_edges + external_edges
        if total_edges == 0:
            return 0

        return internal_edges / total_edges


    def _analyze_core_periphery(self, subgraph: nx.Graph) -> Dict:
        """
        Analyzes the core-periphery structure within a community.
        Based on the provided _compute_core_periphery_metrics function.
        """
        if subgraph.number_of_nodes() == 0:
            return {}

        try:
            # Perform k-core decomposition
            core_numbers = nx.core_number(subgraph)
        except:
            return {'error': 'k-core decomposition failed'}

        if not core_numbers:
            return {}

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
        core_density = nx.density(subgraph.subgraph(core_nodes)) if core_size > 1 else 0
        semi_core_density = nx.density(subgraph.subgraph(semi_core_nodes)) if semi_core_size > 1 else 0
        periphery_density = nx.density(subgraph.subgraph(periphery_nodes)) if periphery_size > 1 else 0

        return {
            'max_core': max_core,
            'core_nodes': core_nodes,
            'semi_core_nodes': semi_core_nodes,
            'periphery_nodes': periphery_nodes,
            'node_levels': node_levels,
            'core_size': core_size,
            'semi_core_size': semi_core_size,
            'periphery_size': periphery_size,
            'core_proportion': core_size / total_nodes if total_nodes > 0 else 0,
            'core_density': core_density,
            'semi_core_density': semi_core_density,
            'periphery_density': periphery_density
        }

    def _compute_community_clustering(self, subgraph: nx.Graph) -> float:
        """
        Calculates the average clustering coefficient of a community.

        Args:
            subgraph: Community subgraph.

        Returns:
            Average clustering coefficient.
        """
        if subgraph.number_of_nodes() < 2:
            return 0

        try:
            return nx.average_clustering(subgraph, weight='weight')
        except:
            return 0

    def _compute_community_path_metrics(self, subgraph: nx.Graph) -> Dict:
        """
        Calculates path-related metrics for a community.

        Args:
            subgraph: Community subgraph.

        Returns:
            A dictionary containing path metrics.
        """
        if subgraph.number_of_nodes() < 2:
            return {'diameter': 0, 'avg_path_length': 0, 'is_connected': False}

        # Check connectivity
        is_connected = nx.is_connected(subgraph)

        if not is_connected:
            # If not connected, calculate metrics for the largest connected component
            largest_cc = max(nx.connected_components(subgraph), key=len)
            largest_subgraph = subgraph.subgraph(largest_cc)

            if len(largest_cc) < 2:
                return {'diameter': 0, 'avg_path_length': 0, 'is_connected': False}

            try:
                diameter = nx.diameter(largest_subgraph)
                avg_path_length = nx.average_shortest_path_length(largest_subgraph)
                return {
                    'diameter': diameter,
                    'avg_path_length': avg_path_length,
                    'is_connected': False,
                    'largest_component_size': len(largest_cc)
                }
            except:
                return {'diameter': 0, 'avg_path_length': 0, 'is_connected': False}
        else:
            # If connected, calculate metrics for the entire subgraph
            try:
                diameter = nx.diameter(subgraph)
                avg_path_length = nx.average_shortest_path_length(subgraph)
                return {
                    'diameter': diameter,
                    'avg_path_length': avg_path_length,
                    'is_connected': True
                }
            except:
                return {'diameter': 0, 'avg_path_length': 0, 'is_connected': True}

    def get_node_community_evolution(
            self,
            node: str,
            community_partitions: Optional[Dict[datetime, Dict[str, int]]] = None,
            jaccard_threshold: float = 0.2
    ) -> Dict[str, Any]:
        """
        Retrieves the community evolution trajectory and network involving a node.

        Args:
            node: Node ID.
            community_partitions: Optional. Community partition for each time point. If None, uses internally stored trajectories.
            jaccard_threshold: Jaccard similarity threshold for building the evolution network.

        Returns:
            A dictionary containing the node's community evolution information.
        """
        # Get the node's community trajectory
        node_trajectory = self._get_node_trajectory(node, community_partitions)

        if not node_trajectory:
            print({"error": f"Node {node} has no community trajectory data."})
            return {"error": f"Node {node} has no community trajectory data."} # Return error immediately

        # Extract all (time_point, community_ID) pairs involving the node
        node_communities = set()
        for time_point, comm_id in node_trajectory:
            node_communities.add((time_point, comm_id))

        # Build community evolution network (if not already built)
        if self.evolution_net is None and community_partitions is not None:
            self.build_community_evolution_network(community_partitions, jaccard_threshold)

        if self.evolution_net is None:
            print({"error": "Failed to build community evolution network."})
            return {"error": "Failed to build community evolution network."} # Return error immediately

        # Collect all relevant community evolution nodes
        evolution_nodes = set()
        evolution_edges = set()

        # For each community involving the node, find all related nodes in the evolution network
        for time_point, comm_id in node_communities:
            node_id = f"{time_point.strftime('%Y-%m')}_c{comm_id}"

            if node_id not in self.evolution_net:
                continue

            # Use BFS to collect all related nodes (evolving forward)
            visited = set()
            queue = deque([node_id])

            while queue:
                current_node = queue.popleft()
                if current_node in visited:
                    continue
                visited.add(current_node)

                # Add to the set of evolution nodes
                evolution_nodes.add(current_node)

                # Add all outgoing edges (evolving forward)
                for successor in self.evolution_net.successors(current_node):
                    edge_data = self.evolution_net[current_node][successor]
                    evolution_edges.add((current_node, successor, edge_data['weight']))
                    if successor not in visited:
                        queue.append(successor)

        # Create the evolution subgraph
        evolution_subgraph = nx.DiGraph()

        # Add nodes
        for node_id in evolution_nodes:
            node_data = self.evolution_net.nodes[node_id]
            evolution_subgraph.add_node(
                node_id,
                time=node_data['time'],
                community_id=node_data['community_id'],
                size=node_data['size'],
                nodes=node_data['nodes'],
                is_node_community=node_id in [f"{t.strftime('%Y-%m')}_c{c}" for t, c in node_communities]
            )

        # Add edges
        for source, target, weight in evolution_edges:
            evolution_subgraph.add_edge(source, target, weight=weight)

        return {
            "node_trajectory": node_trajectory,
            "evolution_subgraph": evolution_subgraph,
            "node_communities": node_communities
        }

    def visualize_node_community_evolution(
            self,
            evolution_subgraph: nx.DiGraph,
            output_file: str = "community_evolution.html"
    ) -> None:
        """
        Visualizes the node's community evolution network.

        Args:
            evolution_subgraph: Community evolution subgraph (from get_node_community_evolution).
            output_file: Output HTML filename.
        """
        try:
            # Create network
            net = Network(height="800px", width="100%", directed=True, notebook=False)
            net.force_atlas_2based(gravity=-50)

            # Add nodes
            for node_id, node_data in evolution_subgraph.nodes(data=True):
                # Determine node color (red indicates communities the node belonged to)
                color = "red" if node_data.get('is_node_community', False) else "blue"

                # Determine node size (based on community size)
                size = max(10, min(50, node_data['size']))

                # Create node label
                time_str = node_data['time'].strftime('%Y-%m')
                label = f"Community {node_data['community_id']}\nTime: {time_str}\nSize: {node_data['size']}"

                # Add node
                net.add_node(
                    node_id,
                    label=label,
                    size=size,
                    color=color,
                    title=label
                )

            # Add edges
            for source, target, edge_data in evolution_subgraph.edges(data=True):
                # Determine edge width (based on Jaccard similarity)
                weight = edge_data.get('weight', 0.5)
                width = max(1, min(10, int(weight * 10)))

                # Create edge label
                label = f"Similarity: {weight:.2f}\nIntersection: {edge_data.get('intersection', 0)} nodes"

                # Add edge
                net.add_edge(
                    source,
                    target,
                    width=width,
                    title=label,
                    label=label
                )

            # Set layout options
            net.set_options("""
            {
              "physics": {
                "barnesHut": {
                  "gravitationalConstant": -2000,
                  "centralGravity": 0.3,
                  "springLength": 95,
                  "springConstant": 0.04,
                  "damping": 0.09,
                  "avoidOverlap": 0.1
                },
                "minVelocity": 0.75,
                "solver": "barnesHut"
              }
            }
            """)

            # Save visualization
            net.save_graph(output_file)
            print(f"Community evolution network visualization saved to {output_file}")

        except ImportError:
            print("Please install the pyvis library: pip install pyvis")
        except Exception as e:
            print(f"Error during visualization: {e}")
            import traceback
            traceback.print_exc()

    def generate_node_community_features_table(
            self,
            node_list: List[Tuple[str, str]],
            community_features: Dict[datetime, Dict[int, Dict]],
            node_trajectories: Dict[str, List[Tuple[datetime, int]]],
            output_dir: Optional[Path] = None,
            filename: str = "node_community_features.csv"
    ) -> pd.DataFrame:
        """
        Generates a time-series table of community features for multiple nodes.

        Args:
            node_list: List of nodes [(node_id, node_name)].
            community_features: Dictionary of community features {time_point: {community_ID: feature_dictionary}}.
            node_trajectories: Dictionary of node community trajectories {node_id: [(time_point, community_ID)]}.
            output_dir: Output directory (optional).
            filename: Filename (optional).

        Returns:
            A DataFrame containing community features for all nodes.
        """
        # Prepare data list
        feature_data = []

        # Iterate through all nodes
        for node_id, node_name in node_list:
            # Get the community trajectory for this node
            if node_id not in node_trajectories:
                print(f"Node {node_id} has no community trajectory data.")
                continue

            node_trajectory = node_trajectories[node_id]

            # Iterate through the node's community trajectory
            for time_point, comm_id in node_trajectory:
                # Check if community feature data exists for this time point
                if time_point not in community_features:
                    continue

                # Check if feature data exists for this community
                if comm_id not in community_features[time_point]:
                    continue

                # Get community features
                features = community_features[time_point][comm_id]

                # Create row data (modified as requested)
                row_data = {
                    'node_id': node_id,  # Add node ID
                    'node_name': node_name,  # Add node name
                    'time_point': time_point,  # Time point
                    'community_id': comm_id  # Community ID
                }

                # Add core features
                row_data['size'] = features['size']
                row_data['internal_density'] = features['internal_density']
                row_data['average_degree'] = features['average_degree']
                row_data['average_weighted_degree'] = features['average_weighted_degree']
                row_data['cohesion'] = features['cohesion']
                row_data['isolation'] = features['isolation']
                row_data['clustering_coefficient'] = features['clustering_coefficient']
                row_data['overall_modularity'] = features['overall_modularity']

                # Add path metrics
                path_metrics = features['path_metrics']
                row_data['diameter'] = path_metrics.get('diameter', np.nan)
                row_data['avg_path_length'] = path_metrics.get('avg_path_length', np.nan)
                row_data['is_connected'] = path_metrics.get('is_connected', False)

                # Add core-periphery structure
                core_periphery = features['core_periphery_structure']
                row_data['max_core'] = core_periphery.get('max_core', np.nan)
                row_data['core_size'] = core_periphery.get('core_size', np.nan)
                row_data['semi_core_size'] = core_periphery.get('semi_core_size', np.nan)
                row_data['periphery_size'] = core_periphery.get('periphery_size', np.nan)
                row_data['core_proportion'] = core_periphery.get('core_proportion', np.nan)
                row_data['core_density'] = core_periphery.get('core_density', np.nan)

                # Add core node information
                core_nodes = features['core_nodes']
                for i, core_node in enumerate(core_nodes[:3]):  # Up to 3 core nodes
                    row_data[f'core_node_{i + 1}'] = core_node['node']
                    row_data[f'core_node_{i + 1}_w_degree'] = core_node['weighted_degree']

                # Check if the node is among the core nodes
                is_core_node = any(core_node['node'] == node_id for core_node in core_nodes)
                row_data['is_core_node'] = is_core_node

                feature_data.append(row_data)

        # Create DataFrame
        if not feature_data:
            print("No available community feature data.")
            return pd.DataFrame()

        df = pd.DataFrame(feature_data)

        # Sort by node ID and time
        df = df.sort_values(['node_id', 'time_point'])

        # Save to CSV (if output directory is specified)
        if output_dir:
            output_dir.mkdir(parents=True, exist_ok=True)
            csv_path = output_dir / filename
            df.to_csv(csv_path, index=False)
            print(f"Node community features table saved to {csv_path}")

        return df


    def save_community_evolution_network(
            self,
            output_dir: Path,
            filename: str = "community_evolution_network.pkl"
    ) -> Path:
        """
        Saves the community evolution network separately.

        Args:
            output_dir: Output directory.
            filename: Filename.

        Returns:
            The path to the saved file.
        """
        output_dir.mkdir(parents=True, exist_ok=True)
        file_path = output_dir / filename

        if self.evolution_net is not None:
            # Save network using pickle
            with open(file_path, 'wb') as f:
                pickle.dump(self.evolution_net, f)
            print(f"Community evolution network saved to {file_path}")
        else:
            print("Warning: No community evolution network to save.")

        return file_path

    def load_community_evolution_network(
            self,
            input_dir: Path,
            filename: str = "community_evolution_network.pkl"
    ) -> Optional[nx.DiGraph]:
        """
        Loads the community evolution network separately.

        Args:
            input_dir: Input directory.
            filename: Filename.

        Returns:
            The loaded community evolution network.
        """
        file_path = input_dir / filename

        if file_path.exists():
            with open(file_path, 'rb') as f:
                self.evolution_net = pickle.load(f)
            print(f"Community evolution network loaded from {file_path}")
        else:
            print(f"Warning: File {file_path} not found.")
            self.evolution_net = None

        return self.evolution_net

    def save_community_features(
            self,
            output_dir: Path,
            filename: str = "community_features.pkl"
    ) -> Path:
        """
        Saves community feature data separately.

        Args:
            output_dir: Output directory.
            filename: Filename.

        Returns:
            The path to the saved file.
        """
        output_dir.mkdir(parents=True, exist_ok=True)
        file_path = output_dir / filename

        data_to_save = {
            'community_features': self.community_features,
            'node_trajectories': dict(self.node_trajectories)  # Convert defaultdict to regular dict
        }

        with open(file_path, 'wb') as f:
            pickle.dump(data_to_save, f)

        print(f"Community feature data saved to {file_path}")
        return file_path

    def load_community_features(
            self,
            input_dir: Path,
            filename: str = "community_features.pkl"
    ) -> Dict[str, Any]:
        """
        Loads community feature data separately.

        Args:
            input_dir: Input directory.
            filename: Filename.

        Returns:
            Loaded dictionary of community feature data.
        """
        file_path = input_dir / filename

        if file_path.exists():
            with open(file_path, 'rb') as f:
                loaded_data = pickle.load(f)

            self.community_features = loaded_data.get('community_features', {})
            self.node_trajectories = defaultdict(dict, loaded_data.get('node_trajectories', {}))

            print(f"Community feature data loaded from {file_path}")
        else:
            print(f"Warning: File {file_path} not found.")
            loaded_data = {}

        return loaded_data
