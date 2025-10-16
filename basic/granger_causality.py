from pathlib import Path
import pandas as pd
import numpy as np
from pyvis.network import Network
from statsmodels.tsa.stattools import grangercausalitytests, adfuller, kpss
from typing import Dict, List, Optional
from itertools import combinations
from tqdm import tqdm


class GrangerCausalityAnalyzer:
    def __init__(self, max_lag: int = 3, significance_level: float = 0.05):
        """
        Initializes the Granger causality analyzer.

        Args:
            max_lag: Maximum lag order.
            significance_level: Significance level.
        """
        self.max_lag = max_lag
        self.significance_level = significance_level

    def perform_granger_causality_test(self, ts1: pd.Series, ts2: pd.Series) -> Dict:
        """
        Performs the Granger causality test (KPSS error fixed version).

        Args:
            ts1: The first time series.
            ts2: The second time series.

        Returns:
            A dictionary containing the test results.
        """
        # Ensure time series are aligned
        aligned_ts = pd.concat([ts1, ts2], axis=1).dropna()

        # Check for sufficient data points
        if len(aligned_ts) < self.max_lag * 2:
            print("Time series length should not be less than max_lag * 2.")
            return {
                'ts1->ts2': {'p_value': np.nan, 'significant': False},
                'ts2->ts1': {'p_value': np.nan, 'significant': False}
            }

        # Check if time series are valid (no NaN or infinity)
        if aligned_ts.isnull().values.any() or np.isinf(aligned_ts.values).any():
            print("Time series contains NaN or infinity values.")
            return {
                'ts1->ts2': {'p_value': np.nan, 'significant': False},
                'ts2->ts1': {'p_value': np.nan, 'significant': False}
            }

        # Check time series stationarity
        try:
            # Calculate dynamic threshold for filtering KPSS/ADF
            threshold1 = self._adaptive_threshold(aligned_ts.iloc[:, 0], self.max_lag)
            threshold2 = self._adaptive_threshold(aligned_ts.iloc[:, 1], self.max_lag)
            min_threshold = max(threshold1, threshold2)

            # Check time series stationarity
            if len(aligned_ts) < min_threshold:
                # Use KPSS test for short series
                p_value1 = self._safe_kpss(aligned_ts.iloc[:, 0])
                p_value2 = self._safe_kpss(aligned_ts.iloc[:, 1])
            else:
                # Use ADF test for long series
                p_value1 = adfuller(aligned_ts.iloc[:, 0])[1]
                p_value2 = adfuller(aligned_ts.iloc[:, 1])[1]
        except Exception as e:
            print(f"Stationarity test failed: {e}")
            return {
                'ts1->ts2': {'p_value': np.nan, 'significant': False},
                'ts2->ts1': {'p_value': np.nan, 'significant': False}
            }

        # If not stationary, perform differencing
        if p_value1 > 0.05 or p_value2 > 0.05:
            diff_ts = aligned_ts.diff().dropna()
            if len(diff_ts) < self.max_lag * 2:
                return {
                    'ts1->ts2': {'p_value': np.nan, 'significant': False},
                    'ts2->ts1': {'p_value': np.nan, 'significant': False}
                }
            aligned_ts = diff_ts

        # Perform Granger causality test
        results = {}

        # Direction 1: ts1 -> ts2
        try:
            test_result = grangercausalitytests(
                aligned_ts[[aligned_ts.columns[1], aligned_ts.columns[0]]],
                maxlag=self.max_lag,
                verbose=False
            )
            # Take the minimum p-value
            p_values = [test_result[lag][0]['ssr_ftest'][1] for lag in range(1, self.max_lag + 1)]
            min_p_value = min(p_values)
            results['ts1->ts2'] = {
                'p_value': min_p_value,
                'significant': min_p_value < self.significance_level
            }
        except Exception as e:
            results['ts1->ts2'] = {'p_value': np.nan, 'significant': False}

        # Direction 2: ts2 -> ts1
        try:
            test_result = grangercausalitytests(
                aligned_ts[[aligned_ts.columns[0], aligned_ts.columns[1]]],
                maxlag=self.max_lag,
                verbose=False
            )
            p_values = [test_result[lag][0]['ssr_ftest'][1] for lag in range(1, self.max_lag + 1)]
            min_p_value = min(p_values)
            results['ts2->ts1'] = {
                'p_value': min_p_value,
                'significant': min_p_value < self.significance_level
            }
        except Exception as e:
            results['ts2->ts1'] = {'p_value': np.nan, 'significant': False}

        return results

    def _safe_kpss(self, series: pd.Series) -> float:
        """
        Safe KPSS test implementation.

        Args:
            series: Time series.

        Returns:
            P-value (returns 1.0 if it fails).
        """
        try:
            # Check if series is long enough
            if len(series) < 3:
                return 1.0  # Series too short, assume non-stationary

            # Check if series variance is zero
            if series.var() < 1e-10:
                return 1.0  # Zero variance, assume non-stationary

            # Perform KPSS test
            return kpss(series, regression='c')[1]
        except Exception as e:
            print(f"KPSS test failed: {e}")
            return 1.0  # Assume non-stationary on failure

    def analyze_causality_network(
            self,
            matrics: Dict[str, pd.DataFrame],
            burst_nodes: List[str],
            metric: str = 'node_weighted_degree'
    ) -> pd.DataFrame:
        """
        Performs Granger causality analysis on a time series matrix (for burst nodes).

        Args:
            matrics: Dictionary of time series matrices.
            burst_nodes: List of burst nodes.
            metric: Name of the metric to use.

        Returns:
            A DataFrame containing the causality analysis results.
        """
        # Get the matrix for the specified metric
        matrix = matrics.get(metric)
        if matrix is None:
            raise ValueError(f"Matrix for metric {metric} not found.")

        # Ensure data type is numeric
        numeric_matrix = matrix.apply(pd.to_numeric, errors='coerce')

        print(f"Performing Granger causality analysis for {len(burst_nodes)} burst nodes...")

        # Prepare concept pairs
        concept_pairs = list(combinations(burst_nodes, 2))

        # Store results
        causality_results = []

        # Use tqdm to show progress
        for pair in tqdm(concept_pairs, desc="Granger Causality Test"):
            concept1, concept2 = pair
            ts1 = numeric_matrix.loc[concept1]
            ts2 = numeric_matrix.loc[concept2]

            # Perform Granger test
            results = self.perform_granger_causality_test(ts1, ts2)

            causality_results.append({
                'concept1': concept1,
                'concept2': concept2,
                'p_value_1to2': results['ts1->ts2']['p_value'],
                'significant_1to2': results['ts1->ts2']['significant'],
                'p_value_2to1': results['ts2->ts1']['p_value'],
                'significant_2to1': results['ts2->ts1']['significant']
            })

        # Create results DataFrame
        results_df = pd.DataFrame(causality_results)

        # Add concept names
        node_degree_matrix = matrics.get('node_degree')
        if node_degree_matrix is not None:
            # Ensure we have a name column
            if 'name' in node_degree_matrix.columns:
                name_map = node_degree_matrix['name'].to_dict()
                results_df['concept1_name'] = results_df['concept1'].map(name_map)
                results_df['concept2_name'] = results_df['concept2'].map(name_map)
            else:
                # If no name column, use node ID as name
                results_df['concept1_name'] = results_df['concept1']
                results_df['concept2_name'] = results_df['concept2']
        else:
            # If no node degree matrix, use node ID as name
            results_df['concept1_name'] = results_df['concept1']
            results_df['concept2_name'] = results_df['concept2']

        return results_df

    def identify_causal_relationships(self, results_df: pd.DataFrame) -> Dict[str, List]:
        """
        Identifies significant causal relationships.

        Args:
            results_df: DataFrame of causality analysis results.

        Returns:
            A dictionary containing causal relationships.
        """
        # One-way causal relationships
        one_way_causal = results_df[
            (results_df['significant_1to2'] & ~results_df['significant_2to1']) |
            (results_df['significant_2to1'] & ~results_df['significant_1to2'])
            ]

        # Two-way causal relationships
        two_way_causal = results_df[
            results_df['significant_1to2'] & results_df['significant_2to1']
            ]

        # Organize results
        causal_relationships = {
            'one_way': [],
            'two_way': []
        }

        # Process one-way causal relationships
        for _, row in one_way_causal.iterrows():
            if row['significant_1to2']:
                causal_relationships['one_way'].append({
                    'cause': row['concept1_name'],
                    'effect': row['concept2_name'],
                    'p_value': row['p_value_1to2']
                })
            else:
                causal_relationships['one_way'].append({
                    'cause': row['concept2_name'],
                    'effect': row['concept1_name'],
                    'p_value': row['p_value_2to1']
                })

        # Process two-way causal relationships
        for _, row in two_way_causal.iterrows():
            causal_relationships['two_way'].append({
                'concept1': row['concept1_name'],
                'concept2': row['concept2_name'],
                'p_value_1to2': row['p_value_1to2'],
                'p_value_2to1': row['p_value_2to1']
            })

        return causal_relationships

    def _adaptive_threshold(self, series: pd.Series, max_lag: int) -> int:
        """
        More advanced adaptive threshold calculation method.
        """
        # Basic requirement: 2 times the maximum lag order
        base_threshold = 2 * max_lag

        # Calculate time series characteristics
        n = len(series)
        mean_val = series.mean()
        std_dev = series.std()
        autocorr = series.autocorr(lag=1)

        if std_dev > mean_val:
            # High volatility series require more data points
            return max(30, base_threshold)

        if abs(autocorr) > 0.5:
            # High autocorrelation series require more data points
            return max(25, base_threshold)

        # Default threshold
        return max(20, base_threshold)

    def export_causal_relationships_table(
            self,
            causal_relationships: Dict[str, List],
            output_dir: Path,
            filename: str = "causal_relationships.csv"
    ) -> pd.DataFrame:
        """
        Exports causality analysis results as a table.

        Args:
            causal_relationships: Dictionary of causal relationships.
            output_dir: Output directory.
            filename: Filename.

        Returns:
            A DataFrame containing all causal relationships.
        """
        output_dir.mkdir(parents=True, exist_ok=True)

        # Prepare data list
        all_relations = []

        # Process one-way relationships
        for rel in causal_relationships.get('one_way', []):
            all_relations.append({
                'type': 'one_way',
                'source': rel['cause'],
                'target': rel['effect'],
                'p_value': rel['p_value'],
                'direction': f"{rel['cause']} → {rel['effect']}"
            })

        # Process two-way relationships
        for rel in causal_relationships.get('two_way', []):
            all_relations.append({
                'type': 'two_way',
                'source': rel['concept1'],
                'target': rel['concept2'],
                'p_value': (rel['p_value_1to2'] + rel['p_value_2to1']) / 2,  # Average p-value
                'direction': f"{rel['concept1']} ↔ {rel['concept2']}"
            })

        # Create DataFrame
        if not all_relations:
            print("No causal relationships to export.")
            return pd.DataFrame()

        df = pd.DataFrame(all_relations)

        # Save to CSV
        csv_path = output_dir / filename
        df.to_csv(csv_path, index=False)
        print(f"Causal relationships table saved to {csv_path}")

        return df

    def extract_causal_relationships_for_nodes(
            self,
            causal_relationships: Dict[str, List],
            node_list: List[str],
            output_dir: Optional[Path] = None,
            filename: str = "filtered_causal_relationships.csv"
    ) -> pd.DataFrame:
        """
        Extracts causality analysis results related to specified nodes.

        Args:
            causal_relationships: Dictionary of causal relationships.
            node_list: List of nodes.
            output_dir: Output directory (optional).
            filename: Filename (optional).

        Returns:
            A DataFrame containing filtered causal relationships.
        """
        # Prepare data list
        filtered_relations = []

        # Process one-way relationships
        for rel in causal_relationships.get('one_way', []):
            if rel['cause'] in node_list or rel['effect'] in node_list:
                filtered_relations.append({
                    'type': 'one_way',
                    'source': rel['cause'],
                    'target': rel['effect'],
                    'p_value': rel['p_value'],
                    'direction': f"{rel['cause']} → {rel['effect']}",
                    'involvement': 'source' if rel['cause'] in node_list else 'target'
                })

        # Process two-way relationships
        for rel in causal_relationships.get('two_way', []):
            if rel['concept1'] in node_list or rel['concept2'] in node_list:
                filtered_relations.append({
                    'type': 'two_way',
                    'source': rel['concept1'],
                    'target': rel['concept2'],
                    'p_value': (rel['p_value_1to2'] + rel['p_value_2to1']) / 2,  # Average p-value
                    'direction': f"{rel['concept1']} ↔ {rel['concept2']}",
                    'involvement': 'both' if rel['concept1'] in node_list and rel['concept2'] in node_list else 'single'
                })

        # Create DataFrame
        if not filtered_relations:
            print(f"No causal relationships found related to the specified nodes.")
            return pd.DataFrame()

        df = pd.DataFrame(filtered_relations)

        # Sort by p-value
        df = df.sort_values('p_value')

        # Save to CSV (if output directory is specified)
        if output_dir:
            output_dir.mkdir(parents=True, exist_ok=True)
            csv_path = output_dir / filename
            df.to_csv(csv_path, index=False)
            print(f"Filtered causal relationships table saved to {csv_path}")

        return df

    def visualize_causal_network(
            self,
            causal_relationships: Dict[str, List],
            output_file: str = "causal_network.html",
            title: str = "Causal Relationship Network",
            static_layout: bool = True
    ) -> None:
        """
        Visualizes the causal relationship network (with optional fully static layout).

        Args:
            causal_relationships: Dictionary of causal relationships.
            output_file: Output HTML file path.
            title: Title of the network graph.
            static_layout: Whether to use a fully static layout (no physics engine).
        """
        try:
            # Create network
            net = Network(height="800px", width="100%", directed=True, notebook=True, cdn_resources='in_line')

            # If static layout is enabled, completely disable the physics engine
            if static_layout:
                net.set_options("""
                {
                  "physics": {
                    "enabled": false
                  },
                  "layout": {
                    "improvedLayout": true
                  }
                }
                """)
            else:
                # Otherwise, use optimized physics engine parameters
                net.set_options("""
                {
                  "physics": {
                    "barnesHut": {
                      "gravitationalConstant": -5000,
                      "centralGravity": 0.1,
                      "springLength": 100,
                      "springConstant": 0.01,
                      "damping": 0.2,
                      "avoidOverlap": 0.5
                    },
                    "minVelocity": 0.1,
                    "solver": "barnesHut",
                    "stabilization": {
                      "enabled": true,
                      "iterations": 1000,
                      "updateInterval": 25,
                      "onlyDynamicEdges": false,
                      "fit": true
                    }
                  }
                }
                """)

            # Collect all concepts
            concepts = set()
            for rel in causal_relationships.get('one_way', []):
                concepts.add(rel['cause'])
                concepts.add(rel['effect'])
            for rel in causal_relationships.get('two_way', []):
                concepts.add(rel['concept1'])
                concepts.add(rel['concept2'])

            # Add nodes
            for concept in concepts:
                if isinstance(concept, tuple):
                    # Handle tuple ID
                    node_id = str(concept)
                    label = f"{concept[0]}-{concept[1]}"
                else:
                    node_id = str(concept)
                    label = str(concept)
                net.add_node(node_id, label=label, title=label, size=20)

            # Add one-way causal relationships
            for rel in causal_relationships.get('one_way', []):
                cause = rel['cause']
                effect = rel['effect']
                # Convert ID
                cause_id = str(cause) if not isinstance(cause, tuple) else str(cause)
                effect_id = str(effect) if not isinstance(effect, tuple) else str(effect)

                # Set color and width based on p-value
                p_value = rel['p_value']
                if p_value < 0.01:
                    color = "#FF0000"  # Red for strong significance
                    width = 5
                elif p_value < 0.05:
                    color = "#FF6600"  # Orange for significance
                    width = 3
                else:
                    color = "#FFCC00"  # Yellow for marginal significance
                    width = 2

                net.add_edge(
                    cause_id,
                    effect_id,
                    title=f"p-value: {p_value:.4f}",
                    color=color,
                    width=width,
                    arrows="to"
                )

            # Add two-way causal relationships
            for rel in causal_relationships.get('two_way', []):
                concept1 = rel['concept1']
                concept2 = rel['concept2']
                concept1_id = str(concept1) if not isinstance(concept1, tuple) else str(concept1)
                concept2_id = str(concept2) if not isinstance(concept2, tuple) else str(concept2)

                # Calculate average p-value
                avg_p_value = (rel['p_value_1to2'] + rel['p_value_2to1']) / 2

                # Set color and width based on p-value
                if avg_p_value < 0.01:
                    color = "#00FF00"  # Green for strong significance
                    width = 5
                elif avg_p_value < 0.05:
                    color = "#00CC00"  # Dark green for significance
                    width = 3
                else:
                    color = "#00AA00"  # Light green for marginal significance
                    width = 2

                net.add_edge(
                    concept1_id,
                    concept2_id,
                    title=f"1->2 p-value: {rel['p_value_1to2']:.4f}\n2->1 p-value: {rel['p_value_2to1']:.4f}",
                    color=color,
                    width=width,
                    arrows="to, from"  # Bidirectional arrows
                )

            # Add legend
            net.add_node("legend_one_way", label="One-way Causality", color="#FF0000", size=10, physics=False, x=-500,
                         y=-300)
            net.add_node("legend_two_way", label="Two-way Causality", color="#00FF00", size=10, physics=False, x=-500,
                         y=-250)
            net.add_node("legend_p_lt_0.01", label="p < 0.01", color="#000000", size=10, physics=False, x=-500, y=-200)
            net.add_node("legend_p_lt_0.05", label="p < 0.05", color="#000000", size=10, physics=False, x=-500, y=-150)
            net.add_node("legend_p_ge_0.05", label="p >= 0.05", color="#000000", size=10, physics=False, x=-500, y=-100)

            # Save visualization - Use UTF-8 encoding to avoid character issues
            try:
                # Generate HTML directly and save
                html = net.generate_html()
                with open(output_file, 'w', encoding='utf-8') as f:
                    f.write(html)
            except Exception as e:
                print(f"Save failed: {e}")
                # Try binary write
                try:
                    html = net.generate_html()
                    with open(output_file, 'wb') as f:
                        f.write(html.encode('utf-8'))
                except Exception as e2:
                    print(f"Binary save also failed: {e2}")
                    # Finally try with error ignore
                    try:
                        html = net.generate_html()
                        with open(output_file, 'w', encoding='utf-8', errors='ignore') as f:
                            f.write(html)
                    except Exception as e3:
                        print(f"Final save failed: {e3}")

            print(f"Causal network visualization saved to {output_file}")

        except ImportError:
            print("Please install the pyvis library: pip install pyvis")
        except Exception as e:
            print(f"Error during visualization: {e}")
            import traceback
            traceback.print_exc()


    def describe_causal_relationships(self, causal_relationships: Dict[str, List]) -> str:
        """
        Provides an overview description of the causality analysis results (simplified version).

        Args:
            causal_relationships: Dictionary of causal relationships, containing 'one_way' and 'two_way' keys.

        Returns:
            A string containing statistical information.
        """
        # Count the number of various relationships
        one_way_count = len(causal_relationships.get('one_way', []))
        two_way_count = len(causal_relationships.get('two_way', []))
        total_significant = one_way_count + two_way_count

        # Collect all involved concept nodes
        all_nodes = set()

        # Process nodes in one-way relationships
        for rel in causal_relationships.get('one_way', []):
            all_nodes.add(rel['cause'])
            all_nodes.add(rel['effect'])

        # Process nodes in two-way relationships
        for rel in causal_relationships.get('two_way', []):
            all_nodes.add(rel['concept1'])
            all_nodes.add(rel['concept2'])

        # Construct the results description
        description = f"• Total significant causal relationships found: {total_significant}\n"
        description += f"  - One-way causal relationships: {one_way_count}\n"
        description += f"  - Two-way causal relationships: {two_way_count}\n"
        description += f"• Total concept nodes involved: {len(all_nodes)}"

        return description
