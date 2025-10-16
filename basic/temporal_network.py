from datetime import datetime, timedelta
from pathlib import Path
import pickle
from typing import List, Dict, Tuple
from dateutil.relativedelta import relativedelta
from pathos.multiprocessing import ProcessPool
from collections import defaultdict, Counter
import pandas as pd
import networkx as nx
from tqdm import tqdm


def _process_chunk(
        chunk: pd.DataFrame,
        frequent_concepts: List[str]
) -> Dict[Tuple[str, str], int]:
    """
    Processes a single data chunk, calculating concept co-occurrence relationships.
    (Content remains unchanged from original)
    """
    cooccurrence_counts = Counter()
    for _, row in chunk.iterrows():
        concept_ids = [
            c['id'] for c in row['concepts']
            if c['id'] in frequent_concepts
        ]
        for i in range(len(concept_ids)):
            for j in range(i + 1, len(concept_ids)):
                pair = tuple(sorted([concept_ids[i], concept_ids[j]]))
                cooccurrence_counts[pair] += 1
    return cooccurrence_counts


def _calculate_cooccurrence_parallel(
        df: pd.DataFrame,
        frequent_concepts: List[str],
        n_workers: int
) -> Dict[Tuple[str, str], int]:
    """
    Calculates concept co-occurrence relationships in parallel using pathos.
    """
    # Prepare data chunks
    chunk_size = max(10, len(df) // (n_workers * 1))
    chunks = [
        df.iloc[i:i + chunk_size]
        for i in range(0, len(df), chunk_size)
    ]

    # Use pathos' ProcessPool
    cooccurrence_counts = defaultdict(int)

    # Create a processing function adapter
    def process_wrapper(args):
        chunk, concepts = args
        return _process_chunk(chunk, concepts)

    # Prepare list of tasks
    tasks = [(chunk, frequent_concepts) for chunk in chunks]

    with ProcessPool(nodes=n_workers) as pool:
        # Use imap for ordered results (or uimap for unordered)
        results = pool.uimap(process_wrapper, tasks)

        # Use tqdm to show progress
        for chunk_counts in tqdm(results, total=len(chunks), desc="Processing data chunks", disable=True):
            for pair, count in chunk_counts.items():
                cooccurrence_counts[pair] += count

    return cooccurrence_counts


def build_research_concept_network(
        df: pd.DataFrame,
        min_count: int = 0,
        n_workers: int = None,
        all_nodes: List = None
) -> nx.Graph:
    """
    Builds a concept co-occurrence network (optimized with pathos parallel processing).
    """
    G = nx.Graph()
    if n_workers is None:
        n_workers = max(1, ProcessPool().ncpus - 1)

    all_concepts = [c for _, row in df.iterrows() for c in row['concepts']]
    concepts_df = pd.DataFrame(all_concepts)
    concept_counts = concepts_df.groupby('id').size()

    if all_nodes is not None:
        frequent_concepts_from_data = concept_counts[concept_counts > min_count].index.tolist()
        frequent_concepts = list(set(all_nodes) & set(frequent_concepts_from_data))
    else:
        frequent_concepts = concept_counts[concept_counts > min_count].index.tolist()

    concept_info = concepts_df.groupby('id').first()[['name', 'level']]

    for concept_id in frequent_concepts:
        G.add_node(
            concept_id,
            type='research_concept',
            name=concept_info.loc[concept_id, 'name'],
            size=concept_counts[concept_id],
            level=concept_info.loc[concept_id].get('level', 3)
        )

    # Use the pathos version of parallel calculation
    cooccurrence_counts = _calculate_cooccurrence_parallel(
        df, frequent_concepts, n_workers
    )

    for (c1, c2), weight in cooccurrence_counts.items():
        if c1 in G and c2 in G:
            G.add_edge(c1, c2, weight=weight, type='cooccurrence')

    return G


class TemporalNetworkBuilder:
    def __init__(self, min_count: int = 0):
        """
        Temporal window network builder.

        Args:
            min_count: Minimum occurrence threshold for concepts.
        """
        self.min_count = min_count

    def build_temporal_networks(
            self,
            df: pd.DataFrame,
            window_size: int = 3,
            cumulative: bool = True,
            output_dir: Path = None
    ) -> Dict[datetime, nx.Graph]:
        """
        Builds temporal window networks (optimized version).
        - Uses incremental network updates in cumulative mode for improved performance.

        Args:
            df: DataFrame containing concept data.
            window_size: Size of the time window (in months).
            cumulative: Whether to use cumulative windows (True: 1-3, 1-6; False: 1-3, 4-6).
            output_dir: Output directory (optional).

        Returns:
            A dictionary of temporal networks {end_time: network_graph}.
        """
        # Ensure date format is correct
        df['date'] = pd.to_datetime(df['date'])
        df = df.sort_values('date')

        # Determine time range
        min_date = df['date'].min()
        max_date = df['date'].max()

        # Generate time window endpoints
        windows = self._generate_time_windows(min_date, max_date, window_size, cumulative)

        # Get all nodes (using the full dataset)
        full_network = build_research_concept_network(df, min_count=self.min_count)
        all_nodes = list(full_network.nodes())

        # Build networks
        networks = {}
        cumulative_data = pd.DataFrame()
        cumulative_graph = nx.Graph()  # Cumulative network

        for window_start, window_end in tqdm(windows, desc="Building temporal window networks"):
            # Get window data
            if cumulative:
                # Get new data
                if cumulative_data.empty:
                    window_df = df[df['date'] <= window_end]
                else:
                    last_date = cumulative_data['date'].max()
                    window_df = df[(df['date'] >= last_date) & (df['date'] <= window_end)]
            else:
                window_df = df[(df['date'] >= window_start) & (df['date'] <= window_end)]

            # Build network
            if cumulative and not cumulative_data.empty:
                # Incrementally update network
                new_network = build_research_concept_network(
                    window_df,
                    min_count=0,  # Do not filter nodes
                    all_nodes=all_nodes
                )
                cumulative_graph = self._update_graph_incrementally(cumulative_graph, new_network)
                network = cumulative_graph
            else:
                # Build network from scratch
                network = build_research_concept_network(
                    window_df,
                    min_count=0,  # Do not filter nodes
                    all_nodes=all_nodes
                )
                if cumulative:
                    cumulative_graph = network.copy()

            networks[window_end] = network

            # Update cumulative data
            if cumulative:
                cumulative_data = pd.concat([cumulative_data, window_df])

        # Save results
        if output_dir:
            self.save_networks(networks, output_dir)

        return networks

    def _update_graph_incrementally(
            self,
            cumulative_graph: nx.Graph,
            new_graph: nx.Graph
    ) -> nx.Graph:
        """
        Incrementally updates the network graph.

        Args:
            cumulative_graph: The cumulative network graph.
            new_graph: The network graph built from new data.

        Returns:
            The updated network graph.
        """
        updated_graph = cumulative_graph.copy()

        # Add new nodes
        updated_graph.add_nodes_from(new_graph.nodes(data=True))

        # Add new edges or update weights of existing edges
        for u, v, data in new_graph.edges(data=True):
            if updated_graph.has_edge(u, v):
                # Increase weight
                updated_graph[u][v]['weight'] += data.get('weight', 1)
            else:
                updated_graph.add_edge(u, v, **data)

        # Update node size (occurrence count)
        for node in new_graph.nodes():
            if 'size' in new_graph.nodes[node]:
                if node in updated_graph:
                    # Increase occurrence count
                    updated_graph.nodes[node]['size'] += new_graph.nodes[node]['size']
                else:
                    # Add size for new nodes
                    updated_graph.nodes[node]['size'] = new_graph.nodes[node]['size']

        return updated_graph

    def _generate_time_windows(
            self,
            min_date: datetime,
            max_date: datetime,
            window_size: int,
            cumulative: bool
    ) -> List[Tuple[datetime, datetime]]:
        """Generates a list of time windows."""
        windows = []
        current = min_date.replace(day=1) # Pointer

        while current <= max_date:
            # Calculate window start time
            if cumulative:
                window_start = min_date
            else:
                window_start = current

            # Calculate window end time
            window_end = current + relativedelta(months=window_size) - timedelta(days=1)

            # Ensure window end time does not exceed max_date
            if window_end > max_date:
                window_end = max_date

            windows.append((window_start, window_end))

            # Move current pointer to the start of the next window
            current = window_end + timedelta(days=1)

        return windows

    def save_networks(
            self,
            networks: Dict[datetime, nx.Graph],
            output_dir: Path,
            filename: str = "temporal_networks.pkl"
    ) -> Path:
        """
        Saves the temporal window networks.

        Args:
            networks: Dictionary of temporal window networks.
            output_dir: Output directory.
            filename: Filename.

        Returns:
            The path to the saved file.
        """
        output_dir.mkdir(parents=True, exist_ok=True)
        file_path = output_dir / filename
        with open(file_path, 'wb') as f:
            pickle.dump(networks, f)
        print(f"Temporal networks saved to {file_path}")
        return file_path

    @staticmethod
    def load_networks(
            input_dir: Path,
            filename: str = "temporal_networks.pkl"
    ) -> Dict[datetime, nx.Graph]:
        """
        Loads the temporal window networks.

        Args:
            input_dir: Input directory.
            filename: Filename.

        Returns:
            Loaded dictionary of temporal window networks.
        """
        file_path = input_dir / filename
        with open(file_path, 'rb') as f:
            networks = pickle.load(f)
        print(f"Temporal networks loaded from {file_path}")
        return networks

    def describe_temporal_networks(
            self,
            networks: Dict[datetime, nx.Graph],
            df: pd.DataFrame,
            window_size: int = 3,
            cumulative: bool = True
    ) -> pd.DataFrame:
        """
        Describes basic statistical information of temporal window networks,
        including the number of articles used.

        Args:
            networks: Dictionary of temporal window networks.
            df: Original data DataFrame.
            window_size: Size of the time window (in months).
            cumulative: Whether to use cumulative windows.

        Returns:
            A DataFrame containing network statistics.
        """
        # Ensure date format is correct
        df['date'] = pd.to_datetime(df['date'])
        df = df.sort_values('date')

        # Prepare data
        data = []

        # Sort by time point
        time_points = sorted(networks.keys())

        for time_point in tqdm(time_points, desc="Calculating network statistics"):
            graph = networks[time_point]

            # Calculate basic statistics
            n_nodes = graph.number_of_nodes()
            n_edges = graph.number_of_edges()
            n_components = nx.number_connected_components(graph)
            density = nx.density(graph)
            avg_degree = sum(dict(graph.degree()).values()) / n_nodes if n_nodes > 0 else 0

            # Calculate the number of articles used in this time window
            n_articles = self._count_articles_in_window(df, time_point, window_size, cumulative)

            # Add to data list
            data.append({
                'time_point': time_point,
                'n_nodes': n_nodes,
                'n_edges': n_edges,
                'n_components': n_components,
                'density': density,
                'avg_degree': avg_degree,
                'n_articles': n_articles
            })

        # Create DataFrame
        df_stats = pd.DataFrame(data)

        # Set time point as index
        df_stats.set_index('time_point', inplace=True)

        return df_stats

    def _count_articles_in_window(
            self,
            df: pd.DataFrame,
            window_end: datetime,
            window_size: int,
            cumulative: bool
    ) -> int:
        """
        Counts the number of articles in a specified time window.

        Args:
            df: Original data DataFrame.
            window_end: End time of the window.
            window_size: Size of the time window (in months).
            cumulative: Whether to use cumulative windows.

        Returns:
            The number of articles.
        """
        # Determine time range
        if cumulative:
            # Cumulative window: from earliest time to the end of the current window
            window_df = df[df['date'] <= window_end]
        else:
            # Non-cumulative window: calculate window start time
            window_start = window_end - relativedelta(months=window_size)
            window_df = df[(df['date'] >= window_start) & (df['date'] <= window_end)]

        return len(window_df)
