from datetime import datetime
import networkx as nx
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Any, Optional
from pathlib import Path
from tqdm import tqdm
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import train_test_split, GridSearchCV, KFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
import pickle
import warnings

warnings.filterwarnings('ignore')


class BurstConceptPredictor:
    def __init__(self):
        """
        Initializes the burst prediction model.
        """
        self.model = None
        self.scaler = StandardScaler()
        self.feature_names = [
            'weighted_degree', 'betweenness', 'eigenvector_centrality',
            'clustering', 'bridging_coefficient', 'momentum_ratio',
            'z_score', 'acceleration', 'neighbor_burst_history_ratio',
            'k_core', 'autocorrelation_lag1'
        ]

    def prepare_training_data(
            self,
            networks: Dict[datetime, nx.Graph],
            metrics: Dict[str, pd.DataFrame],
            burst_results: Dict[str, Any],
            min_history_length: int = 8,
            short_window: int = 3,
            long_window: int = 8
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Prepares training data.

        Args:
            networks: Dictionary of temporal window networks.
            metrics: Dictionary of dynamic metrics.
            burst_results: Burst detection results.
            min_history_length: Minimum required history length.
            short_window: Short-term window size.
            long_window: Long-term window size.

        Returns:
            Feature matrix and label vector.
        """
        # Get all burst nodes and their burst time points
        burst_nodes_info = self._extract_burst_nodes_info(burst_results, metrics)

        # Prepare features and labels
        X, y = [], []
        time_points = sorted(networks.keys())

        print("Preparing training data...")

        # Process burst nodes (positive samples)
        valid_burst_samples = []
        for node, burst_times in tqdm(burst_nodes_info.items(), desc="Processing burst nodes"):
            for burst_time in burst_times:
                # Find the position of the burst time point in the time series
                burst_idx = time_points.index(burst_time)

                # Ensure sufficient historical data
                if burst_idx < min_history_length:
                    continue

                # Check if the node has enough non-zero data before the burst
                w_degree_series = metrics['node_weighted_degree'].loc[node, time_points[:burst_idx]]
                non_zero_count = (w_degree_series > 0).sum()

                if non_zero_count >= min_history_length - 1:
                    # Extract features (using time points before the burst)
                    features = self._extract_features(
                        networks, metrics, burst_nodes_info, node, burst_idx, time_points,
                        short_window, long_window, min_history_length
                    )

                    if features:
                        X.append(features)
                        y.append(1)  # Positive sample (burst)
                        valid_burst_samples.append((node, burst_time))

        # Calculate the number of valid burst samples
        n_valid_bursts = len(valid_burst_samples)
        print(f"Number of valid burst samples: {n_valid_bursts}")

        # Add negative samples (non-bursting nodes), twice the number of burst samples
        X_neg, y_neg = self._prepare_negative_samples(
            networks, metrics, burst_nodes_info, time_points,
            min_history_length, short_window, long_window,
            n_neg_samples=n_valid_bursts * 2  # Specify number of negative samples
        )

        X.extend(X_neg)
        y.extend(y_neg)

        print(f"Total number of samples: {len(X)} (Positive samples: {n_valid_bursts}, Negative samples: {len(y_neg)})")

        return np.array(X), np.array(y)

    def _extract_burst_nodes_info(
            self,
            burst_results: Dict[str, Any],
            metrics: Dict[str, pd.DataFrame]
    ) -> Dict[str, List[datetime]]:
        """
        Extracts burst node information (adapted for the new burst detection result format).

        Args:
            burst_results: Dictionary of burst detection results.
            metrics: Dictionary of dynamic metrics.

        Returns:
            Dictionary: {node: [list_of_burst_time_points]}.
        """
        burst_nodes_info = {}

        # Extract information from the new burst detection result format
        burst_points_dict = burst_results['burst_results']

        for node, bursts in burst_points_dict.items():
            burst_times = []
            for burst in bursts:
                # Get burst time
                burst_time = burst['burst_time']
                burst_times.append(burst_time)

            if burst_times:
                burst_nodes_info[node] = burst_times

        return burst_nodes_info

    def _extract_features(
            self,
            networks: Dict[datetime, nx.Graph],
            metrics: Dict[str, pd.DataFrame],
            burst_nodes_info: Dict[str, List[datetime]],
            node: str,
            burst_idx: int,
            time_points: List[datetime],
            short_window: int,
            long_window: int,
            min_history_length: int
    ) -> Optional[List[float]]:
        """
        Extracts features for a single node.

        Args:
            networks: Dictionary of temporal window networks.
            metrics: Dictionary of dynamic metrics.
            burst_nodes_info: Dictionary of burst node information {node: [list_of_burst_time_points]}.
            node: Node name.
            burst_idx: Index of the burst time point.
            time_points: List of all time points.
            short_window: Short-term window size.
            long_window: Long-term window size.
            min_history_length: Minimum required history length.

        Returns:
            Feature vector, or None if insufficient history.
        """
        # Get historical time points
        history_start = max(0, burst_idx - min_history_length)
        history_points = time_points[history_start:burst_idx]

        if len(history_points) < min_history_length:
            return None

        features = []

        # 1. Topological position features (5)
        # Use topological features from the time point before the burst
        current_time = time_points[burst_idx - 1]

        # Weighted degree centrality
        w_degree = metrics['node_weighted_degree'].loc[node, current_time]
        features.append(w_degree)

        # Betweenness centrality
        betweenness = metrics['node_betweenness'].loc[node, current_time]
        features.append(betweenness)

        # Eigenvector centrality
        eigenvector = metrics['node_eigenvector_centrality'].loc[node, current_time]
        features.append(eigenvector)

        # Clustering coefficient (previously 'constraint coefficient' in comment)
        clustering = metrics['node_clustering_coefficient'].loc[node, current_time]
        features.append(clustering)

        # Bridging coefficient
        bridging = metrics['bridging_coefficient'].loc[node, current_time]
        features.append(bridging)

        # 2. Time series features (3)
        # Get weighted degree time series
        w_degree_series = metrics['node_weighted_degree'].loc[node, history_points]

        # Momentum ratio: short-term mean / long-term mean
        short_mean = w_degree_series.iloc[-short_window:].mean()
        long_mean = w_degree_series.iloc[-long_window:].mean()
        momentum_ratio = short_mean / long_mean if long_mean > 0 else 0
        features.append(momentum_ratio)

        # Z-score anomaly: (current value - historical mean) / historical standard deviation
        historical_mean = w_degree_series.mean()
        historical_std = w_degree_series.std()
        z_score = (w_degree_series.iloc[-1] - historical_mean) / historical_std if historical_std > 0 else 0
        features.append(z_score)

        # Acceleration: second-order difference of weighted degree
        if len(w_degree_series) >= 3:
            diffs = np.diff(w_degree_series.iloc[-3:])
            acceleration = diffs[1] - diffs[0] if len(diffs) > 1 else 0
        else:
            acceleration = 0
        features.append(acceleration)

        # 3. Neighbor state features (1) - Neighbor burst history ratio
        # The node ID in `burst_nodes_info` keys is expected to be a tuple `(node_id, node_name)`
        # Here, `node` is the full tuple ID, `node[0]` is the actual node_id string
        neighbor_burst_history_ratio = self._compute_neighbor_burst_history_ratio(
            networks, burst_nodes_info, node[0], current_time, time_points[:burst_idx]
        )
        features.append(neighbor_burst_history_ratio)

        # 4. New feature: K-core number (directly from metrics)
        k_core = metrics['core_periphery'].loc[node, current_time]
        features.append(k_core)

        # 5. New feature: Autocorrelation lag 1
        autocorrelation_lag1 = self._compute_autocorrelation_lag1(w_degree_series)
        features.append(autocorrelation_lag1)

        return features

    def _compute_neighbor_burst_history_ratio(
            self,
            networks: Dict[datetime, nx.Graph],
            burst_nodes_info: Dict[Tuple[str, str], List[datetime]],  # Key is (node_id, node_name)
            node: str,  # Node identifier is node_id
            current_time: datetime,
            historical_times: List[datetime],
            lookback_period: int = 5
    ) -> float:
        """
        Calculates the ratio of neighbors with burst history.

        Args:
            networks: Dictionary of temporal window networks.
            burst_nodes_info: Dictionary of burst node information {(node_id, node_name): [list_of_burst_time_points]}.
            node: Node identifier (node_id).
            current_time: Current time point.
            historical_times: List of historical time points.
            lookback_period: Size of the lookback window.

        Returns:
            The ratio of neighbors with burst history.
        """
        # Get the graph for the current time point
        current_graph = networks[current_time]

        # Get all neighbors of the node
        neighbors = list(current_graph.neighbors(node))
        if not neighbors:
            return 0.0

        # Determine the lookback time range
        if len(historical_times) <= lookback_period:
            lookback_times = historical_times
        else:
            lookback_times = historical_times[-lookback_period:]

        # If no lookback time points, return 0
        if not lookback_times:
            return 0.0

        # Create a mapping from node_id to list of burst times
        node_id_to_burst_times = {}
        for (node_id, node_name), times in burst_nodes_info.items():
            node_id_to_burst_times[node_id] = times

        # Count the number of neighbors that have burst during the lookback period
        burst_neighbors_count = 0

        for neighbor in neighbors:
            # Check if this neighbor has burst records
            if neighbor not in node_id_to_burst_times:
                continue  # This neighbor has never burst

            # Get all burst time points for this neighbor
            neighbor_burst_times = node_id_to_burst_times[neighbor]

            # Check for a burst within the lookback period
            has_burst_in_lookback = any(
                burst_time in lookback_times for burst_time in neighbor_burst_times
            )

            if has_burst_in_lookback:
                burst_neighbors_count += 1

        return burst_neighbors_count / len(neighbors)

    def _compute_autocorrelation_lag1(
            self,
            series: pd.Series
    ) -> float:
        """
        Calculates autocorrelation with lag 1.

        Args:
            series: Time series.

        Returns:
            Autocorrelation lag 1 value (returns 0 if cannot be calculated).
        """
        if len(series) < 2:
            return 0.0

        try:
            # Calculate lag 1 autocorrelation
            autocorr = series.autocorr(lag=1)

            # Check for NaN
            if pd.isna(autocorr):
                return 0.0

            return autocorr
        except:
            return 0.0

    def _prepare_negative_samples(
            self,
            networks: Dict[datetime, nx.Graph],
            metrics: Dict[str, pd.DataFrame],
            burst_nodes_info: Dict[str, List[datetime]],
            time_points: List[datetime],
            min_history_length: int,
            short_window: int,
            long_window: int,
            n_neg_samples: Optional[int] = None
    ) -> Tuple[List[List[float]], List[int]]:
        """
        Prepares negative samples (non-bursting nodes).

        Args:
            networks: Dictionary of temporal window networks.
            metrics: Dictionary of dynamic metrics.
            burst_nodes_info: Dictionary of burst node information {node: [list_of_burst_time_points]}.
            time_points: List of all time points.
            min_history_length: Minimum required history length.
            short_window: Short-term window size.
            long_window: Long-term window size.
            n_neg_samples: Number of negative samples (if None, automatically calculated).

        Returns:
            Negative sample features and labels.
        """
        X_neg, y_neg = [], []

        # Get all nodes (node names are tuples)
        all_nodes = list(metrics['node_weighted_degree'].index)

        # Get list of burst nodes (keys are node name tuples)
        burst_nodes = list(burst_nodes_info.keys())

        # Create list of non-bursting nodes
        non_burst_nodes = [node for node in all_nodes if node not in burst_nodes]

        # If no non-bursting nodes, return empty lists directly
        if not non_burst_nodes:
            return [], []

        # If number of negative samples is not specified, use default
        if n_neg_samples is None:
            n_neg_samples = min(len(non_burst_nodes), len(burst_nodes) * 2)
        else:
            # Ensure not to exceed the number of available non-bursting nodes
            n_neg_samples = min(n_neg_samples, len(non_burst_nodes))

        print(f"Preparing {n_neg_samples} negative samples...")

        # Collect all possible negative samples
        potential_neg_samples = []

        for node in non_burst_nodes:
            # Check if node has enough non-zero data
            w_degree_series = metrics['node_weighted_degree'].loc[node]
            non_zero_mask = w_degree_series > 0

            # Find the position after the first non-zero data point
            first_non_zero_idx = non_zero_mask.idxmax() if non_zero_mask.any() else None

            if first_non_zero_idx is None:
                continue  # Skip all-zero nodes

            first_non_zero_pos = time_points.index(first_non_zero_idx)

            # Determine available time point range
            available_start = first_non_zero_pos + min_history_length - 1
            if available_start >= len(time_points):
                continue  # Not enough time points

            # Collect all available time points
            for time_idx in range(available_start, len(time_points)):
                # Check if there is enough non-zero data before this time point
                window_start = max(0, time_idx - min_history_length + 1)
                window_series = w_degree_series.iloc[window_start:time_idx + 1]
                non_zero_count = (window_series > 0).sum()

                if non_zero_count >= min_history_length - 1:
                    potential_neg_samples.append((node, time_idx))

        # Randomly select negative samples
        if not potential_neg_samples:
            return [], []

        # If the required number of negative samples is greater than available, use all available samples
        n_samples = min(n_neg_samples, len(potential_neg_samples))
        sampled_indices = np.random.choice(
            range(len(potential_neg_samples)),
            size=n_samples,
            replace=False
        )

        sampled_samples = [potential_neg_samples[i] for i in sampled_indices]

        print(f"Processing negative sample data...")
        for node, time_idx in tqdm(sampled_samples, desc="Processing non-bursting nodes"):
            # Extract features
            features = self._extract_features(
                networks, metrics, burst_nodes_info, node, time_idx, time_points,
                short_window, long_window, min_history_length
            )

            if features:
                X_neg.append(features)
                y_neg.append(0)  # Negative sample (non-burst)

        return X_neg, y_neg

    def train_model(
            self,
            X: np.ndarray,
            y: np.ndarray,
            test_size: float = 0.3,
            model_type: str = 'random_forest',
            n_folds: int = 5,
            random_state: int = 42
    ) -> Dict[str, Any]:
        """
        Trains the burst prediction model.

        Args:
            X: Feature matrix.
            y: Label vector.
            test_size: Proportion of the dataset to include in the test split.
            model_type: Type of model ('random_forest' or 'gradient_boosting').
            n_folds: Number of cross-validation folds.
            random_state: Random seed.

        Returns:
            A dictionary of training results.
        """
        # Split training and test sets
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )

        # Standardize features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)

        # Select model
        if model_type == 'random_forest':
            model = RandomForestClassifier(random_state=random_state)
            param_grid = {
                'n_estimators': [100, 200],
                'max_depth': [None, 10, 20],
                'min_samples_split': [2, 5],
                'min_samples_leaf': [1, 2]
            }
        elif model_type == 'gradient_boosting':
            model = GradientBoostingClassifier(random_state=random_state)
            param_grid = {
                'n_estimators': [100, 200],
                'learning_rate': [0.01, 0.1],
                'max_depth': [3, 5],
                'subsample': [0.8, 1.0]
            }
        else:
            raise ValueError("Unsupported model type.")

        # Use standard K-fold cross-validation
        cv = KFold(n_splits=n_folds, shuffle=True, random_state=random_state)

        # Grid search to optimize hyperparameters
        grid_search = GridSearchCV(
            model, param_grid, cv=cv, scoring='f1', n_jobs=-1, verbose=1
        )

        print("Training model and optimizing hyperparameters...")
        grid_search.fit(X_train_scaled, y_train)

        # Get the best model
        self.model = grid_search.best_estimator_

        # Evaluate on the test set
        y_pred = self.model.predict(X_test_scaled)
        y_prob = self.model.predict_proba(X_test_scaled)[:, 1]

        # Calculate evaluation metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        roc_auc = roc_auc_score(y_test, y_prob)

        # Feature importance
        feature_importance = dict(zip(self.feature_names, self.model.feature_importances_))

        return {
            'best_params': grid_search.best_params_,
            'best_score': grid_search.best_score_,
            'test_accuracy': accuracy,
            'test_precision': precision,
            'test_recall': recall,
            'test_f1': f1,
            'test_roc_auc': roc_auc,
            'feature_importance': feature_importance,
            'model': self.model
        }

    def predict_burst_probability(
            self,
            networks: Dict[datetime, nx.Graph],
            metrics: Dict[str, pd.DataFrame],
            burst_results: Dict[str, Any],
            target_nodes: Optional[List[str]] = None,
            short_window: int = 3,
            long_window: int = 8,
            min_history_length: int = 8
    ) -> pd.DataFrame:
        """
        Predicts the burst probability of nodes.

        Args:
            networks: Dictionary of temporal window networks.
            metrics: Dictionary of dynamic metrics.
            burst_results: Dictionary of burst detection results.
            target_nodes: List of target nodes (if None, all nodes are predicted).
            short_window: Short-term window size.
            long_window: Long-term window size.
            min_history_length: Minimum required history length.

        Returns:
            A DataFrame containing predicted probabilities.
        """
        if self.model is None:
            raise ValueError("Model has not been trained yet; please call the train_model method first.")

        # Extract burst node information from burst_results
        burst_nodes_info = self._extract_burst_nodes_info(burst_results, metrics)

        time_points = sorted(networks.keys())
        current_time = time_points[-1]  # Use the latest time point

        # Process target_nodes parameter
        if target_nodes is None:
            target_nodes = list(metrics['node_weighted_degree'].index)
        elif not isinstance(target_nodes, list):
            # If a single node is passed, convert to a list
            target_nodes = [target_nodes]

        # Prepare prediction data
        X_pred = []
        valid_nodes = []

        print("Preparing prediction data...")
        for node in tqdm(target_nodes, desc="Processing prediction nodes"):
            # Find the position of the current time point in the time series
            current_idx = time_points.index(current_time)

            # Ensure sufficient historical data
            if current_idx < min_history_length:
                continue

            # Extract features
            features = self._extract_features(
                networks, metrics, burst_nodes_info, node, current_idx, time_points,
                short_window, long_window, min_history_length
            )

            if features:
                X_pred.append(features)
                valid_nodes.append(node)

        # If no valid nodes, return an empty DataFrame
        if not X_pred:
            return pd.DataFrame(columns=['node', 'burst_probability'])

        # Standardize features
        X_pred_scaled = self.scaler.transform(X_pred)

        # Predict probabilities
        probabilities = self.model.predict_proba(X_pred_scaled)[:, 1]

        # Create result DataFrame
        result_df = pd.DataFrame({
            'node': valid_nodes,
            'burst_probability': probabilities
        }).sort_values('burst_probability', ascending=False)

        return result_df

    def save_model(self, output_dir: Path, filename: str = "burst_predictor.pkl") -> Path:
        """
        Saves the model.

        Args:
            output_dir: Output directory.
            filename: Filename.

        Returns:
            The path to the saved file.
        """
        output_dir.mkdir(parents=True, exist_ok=True)
        file_path = output_dir / filename

        # Prepare data to save
        data_to_save = {
            'model': self.model,
            'scaler': self.scaler,
            'feature_names': self.feature_names
        }

        # Save to pkl file
        with open(file_path, 'wb') as f:
            pickle.dump(data_to_save, f)

        print(f"Model saved to {file_path}")
        return file_path

    def load_model(self, input_dir: Path, filename: str = "burst_predictor.pkl") -> None:
        """
        Loads the model.

        Args:
            input_dir: Input directory.
            filename: Filename.
        """
        file_path = input_dir / filename

        if not file_path.exists():
            raise FileNotFoundError(f"File {file_path} not found.")

        with open(file_path, 'rb') as f:
            loaded_data = pickle.load(f)

        self.model = loaded_data['model']
        self.scaler = loaded_data['scaler']
        self.feature_names = loaded_data['feature_names']

        print(f"Model loaded from {file_path}")
