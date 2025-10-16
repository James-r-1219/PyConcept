import pickle
from datetime import datetime
from typing import Dict, List, Tuple, Any, Optional
from pathlib import Path
import pandas as pd
from scipy import stats
from tqdm import tqdm
import matplotlib.dates as mdates
import warnings
import matplotlib.pyplot as plt
import numpy as np

warnings.filterwarnings('ignore')


class BurstConceptAnalyzer:
    """
    Burst point detection analyzer (based on differential distribution and plateau detection).
    Focuses on detecting burst points in step-wise growing data.
    """

    def __init__(self, min_series_length: int = 8):
        self.min_series_length = min_series_length
        self.global_diff_model = None
        self.temp_data = {}

    def build_global_diff_model(
            self,
            metrics: Dict[str, pd.DataFrame],
            target_metric: str = 'node_weighted_degree',
            remove_extreme: bool = True,
            extreme_threshold: float = 0.01,
            test_distributions: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        1. Standardizes each series and calculates its first-order difference.
        2. Integrates all series' differences into a single list, removing extreme outliers.
        3. Analyzes whether the data distribution conforms to common parametric distributions.
        4. If a parametric distribution fits well, it is used; otherwise, an empirical distribution is used.

        Args:
            metrics: Dictionary of dynamic metrics.
            target_metric: Name of the target metric.
            remove_extreme: Whether to remove extreme outliers.
            extreme_threshold: Threshold for extreme values (quantile).
            test_distributions: List of distributions to test.

        Returns:
            A dictionary containing the global differential distribution model.
        """
        if target_metric not in metrics:
            raise ValueError(f"Target metric not found: {target_metric}")

        print("Starting to build the global differential distribution model...")

        # 1. Standardize each series and calculate differences
        all_diffs = []
        matrix = metrics[target_metric]

        for node in tqdm(matrix.index, desc="Calculating standardized series differences"):
            series = matrix.loc[node].dropna()
            series = pd.to_numeric(series, errors='coerce').dropna()

            if len(series) >= self.min_series_length:
                # Standardize the series (z-score)
                if series.std() > 0:
                    standardized_series = (series - series.mean()) / series.std()
                    diffs = standardized_series.diff().dropna()
                    all_diffs.extend(diffs.values)

        if not all_diffs:
            raise ValueError("No valid differential data calculated.")

        all_diffs = np.array(all_diffs)
        print(f"Integrated {len(all_diffs)} standardized differential values.")

        # 2. Remove extreme outliers
        if remove_extreme:
            lower_bound = np.percentile(all_diffs, extreme_threshold * 100)
            upper_bound = np.percentile(all_diffs, (1 - extreme_threshold) * 100)
            filtered_diffs = all_diffs[(all_diffs >= lower_bound) & (all_diffs <= upper_bound)]
            print(f"Remaining {len(filtered_diffs)} differential values after removing extremes "
                  f"(removed {len(all_diffs) - len(filtered_diffs)} extreme values).")
        else:
            filtered_diffs = all_diffs

        # 3. Analyze data distribution
        distribution_results = self._analyze_distributions(filtered_diffs, test_distributions)

        # 4. Decide whether to use parametric or empirical distribution
        best_fit = distribution_results['best_fit']
        use_parametric = best_fit.get('good_fit', False) and best_fit['distribution'] is not None

        if use_parametric:
            print("Parametric distribution fits well; will use parametric distribution for significance testing.")
        else:
            print("Parametric distribution fit is poor; will use empirical distribution for significance testing.")
        # 5. Calculate empirical distribution quantiles (calculated regardless of method, for reference)
        empirical_quantiles = {
            'q01': np.percentile(filtered_diffs, 1),
            'q05': np.percentile(filtered_diffs, 5),
            'q95': np.percentile(filtered_diffs, 95),
            'q99': np.percentile(filtered_diffs, 99)
        }
        distribution_results['empirical_quantiles'] = empirical_quantiles

        # Save global model
        self.global_diff_model = {
            'all_diffs': all_diffs,
            'filtered_diffs': filtered_diffs,
            'distribution_analysis': distribution_results,
            'use_parametric': use_parametric,  # Flag whether to use parametric distribution
            'target_metric': target_metric,
            'build_time': datetime.now(),
            'summary_stats': {
                'n_total': len(all_diffs),
                'n_filtered': len(filtered_diffs),
                'mean': np.mean(filtered_diffs),
                'median': np.median(filtered_diffs),
                'std': np.std(filtered_diffs),
                'skewness': stats.skew(filtered_diffs),
                'kurtosis': stats.kurtosis(filtered_diffs)
            }
        }

        # self._print_distribution_summary(distribution_results, use_parametric)
        return self.global_diff_model

    def _analyze_distributions(
            self,
            data: np.ndarray,
            test_distributions: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """Analyzes whether the data conforms to common parametric distributions and outputs results for each."""
        if test_distributions is None:
            test_distributions = ['norm', 'lognorm', 't', 'gamma']

        results = {}
        # Initialize best fit as None
        best_fit = {'distribution': None, 'params': None, 'ks_statistic': float('inf'), 'p_value': 0}

        print("\n=== Distribution Fit Results ===")
        print(f"Distributions tested: {', '.join(test_distributions)}")
        print(f"Data volume: {len(data)}")
        print(
            f"Data statistics: Mean={np.mean(data):.4f}, Std Dev={np.std(data):.4f}, Skewness={stats.skew(data):.4f}, Kurtosis={stats.kurtosis(data):.4f}")

        # First, collect all well-fitting distributions
        good_fits = []

        for dist_name in test_distributions:
            try:
                if dist_name == 'norm':
                    # Normal distribution
                    params = stats.norm.fit(data)
                    ks_stat, p_value = stats.kstest(data, 'norm', args=params)
                    good_fit = p_value > 0.05
                    results['norm'] = {
                        'params': params, 'ks_statistic': ks_stat, 'p_value': p_value,
                        'good_fit': good_fit
                    }
                    print(f"\nNormal distribution fit results:")
                    print(f"  Parameters: μ={params[0]:.4f}, σ={params[1]:.4f}")
                    print(f"  KS Statistic: {ks_stat:.4f}")
                    print(f"  P-value: {p_value:.4f}")
                    print(f"  Fit quality: {'Good' if good_fit else 'Poor'}")

                    if good_fit:
                        good_fits.append(('norm', p_value, ks_stat))

                elif dist_name == 'lognorm':
                    # Log-normal distribution (data must be positive)
                    positive_data = data[data > 0]
                    if len(positive_data) > 10:
                        params = stats.lognorm.fit(positive_data)
                        ks_stat, p_value = stats.kstest(positive_data, 'lognorm', args=params)
                        good_fit = p_value > 0.05
                        results['lognorm'] = {
                            'params': params, 'ks_statistic': ks_stat, 'p_value': p_value,
                            'good_fit': good_fit
                        }
                        print(f"\nLog-normal distribution fit results:")
                        print(f"  Parameters: s={params[0]:.4f}, loc={params[1]:.4f}, scale={params[2]:.4f}")
                        print(f"  KS Statistic: {ks_stat:.4f}")
                        print(f"  P-value: {p_value:.4f}")
                        print(f"  Fit quality: {'Good' if good_fit else 'Poor'}")

                        if good_fit:
                            good_fits.append(('lognorm', p_value, ks_stat))
                    else:
                        print(f"\nLog-normal distribution: Insufficient valid data ({len(positive_data)} positive samples).")

                elif dist_name == 't':
                    # t-distribution
                    params = stats.t.fit(data)
                    ks_stat, p_value = stats.kstest(data, 't', args=params)
                    good_fit = p_value > 0.05
                    results['t'] = {
                        'params': params, 'ks_statistic': ks_stat, 'p_value': p_value,
                        'good_fit': good_fit
                    }
                    print(f"\nt-distribution fit results:")
                    print(f"  Parameters: df={params[0]:.4f}, loc={params[1]:.4f}, scale={params[2]:.4f}")
                    print(f"  KS Statistic: {ks_stat:.4f}")
                    print(f"  P-value: {p_value:.4f}")
                    print(f"  Fit quality: {'Good' if good_fit else 'Poor'}")

                    if good_fit:
                        good_fits.append(('t', p_value, ks_stat))

                elif dist_name == 'gamma':
                    # Gamma distribution (data must be positive)
                    positive_data = data[data > 0]
                    if len(positive_data) > 10:
                        params = stats.gamma.fit(positive_data)
                        ks_stat, p_value = stats.kstest(positive_data, 'gamma', args=params)
                        good_fit = p_value > 0.05
                        results['gamma'] = {
                            'params': params, 'ks_statistic': ks_stat, 'p_value': p_value,
                            'good_fit': good_fit
                        }
                        print(f"\nGamma distribution fit results:")
                        print(f"  Parameters: a={params[0]:.4f}, loc={params[1]:.4f}, scale={params[2]:.4f}")
                        print(f"  KS Statistic: {ks_stat:.4f}")
                        print(f"  P-value: {p_value:.4f}")
                        print(f"  Fit quality: {'Good' if good_fit else 'Poor'}")

                        if good_fit:
                            good_fits.append(('gamma', p_value, ks_stat))
                    else:
                        print(f"\nGamma distribution: Insufficient valid data ({len(positive_data)} positive samples).")

            except Exception as e:
                print(f"\nDistribution {dist_name} fit failed: {e}")
                continue

        # Select the best fit: prioritize the distribution with the largest p-value
        if good_fits:
            # Sort by p-value in descending order
            good_fits.sort(key=lambda x: x[1], reverse=True)
            best_dist = good_fits[0][0]
            best_p_value = good_fits[0][1]
            best_ks_stat = good_fits[0][2]

            best_fit = {
                'distribution': best_dist,
                'params': results[best_dist]['params'],
                'ks_statistic': best_ks_stat,
                'p_value': best_p_value,
                'good_fit': True
            }
        else:
            # If no well-fitting distribution is found, select the one with the largest p-value (even if not significant)
            best_p_value = 0
            best_dist = None

            for dist_name in results:
                if results[dist_name]['p_value'] > best_p_value:
                    best_p_value = results[dist_name]['p_value']
                    best_dist = dist_name

            if best_dist:
                best_fit = {
                    'distribution': best_dist,
                    'params': results[best_dist]['params'],
                    'ks_statistic': results[best_dist]['ks_statistic'],
                    'p_value': best_p_value,
                    'good_fit': False
                }

        # Print best fit results
        if best_fit['distribution']:
            print(f"\nBest fitting distribution: {best_fit['distribution']}")
            print(f"  KS Statistic: {best_fit['ks_statistic']:.4f}")
            print(f"  P-value: {best_fit['p_value']:.4f}")
            print(f"  Fit quality: {'Good' if best_fit['good_fit'] else 'Poor'}")
        else:
            print("\nNo suitable parametric distribution found.")

        return {
            'tested_distributions': results,
            'best_fit': best_fit
        }

    def detect_burst_points(
            self,
            metrics: Dict[str, pd.DataFrame],
            target_metric: str = 'node_weighted_degree',
            significance_level: float = 0.05,
            platform_window: int = 3,
            min_platform_stability: float = 0.1,
            min_final_value: Optional[float] = None,
            **kwargs
    ) -> Dict[str, Any]:
        """
        Detects burst points:
        1. Detects statistically significant growth points based on the distribution.
        2. Detects a plateau phase before and after the growth point.
        3. The first point at the intersection of the plateau and the growth point is defined as the true burst start point.

        Args:
            metrics: Dictionary of dynamic metrics.
            target_metric: Name of the target metric.
            significance_level: Significance level.
            platform_window: Window size for plateau detection.
            min_platform_stability: Minimum plateau stability.
            min_final_value: Optional minimum threshold for the last value of the series.

        Returns:
            A dictionary containing burst detection results.
        """
        if self.global_diff_model is None:
            raise ValueError("Please build the global differential distribution model first.")

        if target_metric not in metrics:
            raise ValueError(f"Target metric not found: {target_metric}")

        matrix = metrics[target_metric]
        burst_results = {}

        print(f"Starting burst point detection ({target_metric})...")
        for node in tqdm(matrix.index, desc="Node burst point detection"):
            series = matrix.loc[node].dropna()
            series = pd.to_numeric(series, errors='coerce').dropna()

            if len(series) < self.min_series_length:
                burst_results[node] = []
                continue

            # Detect burst points
            bursts = self._detect_bursts_single_series(
                series,
                significance_level=significance_level,
                platform_window=platform_window,
                min_platform_stability=min_platform_stability,
                min_final_value=min_final_value,
                **kwargs
            )
            burst_results[node] = bursts

        # Generate statistical summary
        summary = self._generate_detection_summary(burst_results, matrix)

        result = {
            'global_model': self.global_diff_model,
            'burst_results': burst_results,
            'summary_stats': summary,
            'detection_parameters': {
                'significance_level': significance_level,
                'platform_window': platform_window,
                'min_platform_stability': min_platform_stability,
                'target_metric': target_metric
            }
        }

        # Save temporary data
        self.temp_data['burst_points'] = result
        self._print_detection_summary(summary)
        return result

    def _detect_bursts_single_series(
            self,
            series: pd.Series,
            significance_level: float = 0.05,
            platform_window: int = 3,
            min_platform_stability: float = 0.1,
            min_final_value: Optional[float] = None,
            **kwargs
    ) -> List[Dict[str, Any]]:
        """Detects burst points in a single series (fixed index offset issue)."""
        # Save original series
        original_series = series.copy()
        time_index = series.index  # Original time index

        # Standardize series
        if series.std() > 0:
            standardized_series = (series - series.mean()) / series.std()
        else:
            standardized_series = series.copy()

        # Calculate first-order differences (using standardized series)
        diffs = standardized_series.diff().dropna()
        # Correction: The time points corresponding to the differenced series are from index 1 to the end of the original series
        diff_time_index = time_index[1:]

        # Check final value limit
        if min_final_value is not None:
            if original_series.iloc[-1] < min_final_value:
                return []

        # 1. Detect statistically significant growth points
        significant_growth_points = []
        for i in range(len(diffs)):
            current_time = diff_time_index[i]  # Use corrected time index
            current_diff = diffs.iloc[i]

            # Only detect positive growth
            if current_diff <= 0:
                continue

            # Statistical significance test
            is_significant = self._test_significance(current_diff, significance_level)

            if is_significant:
                significant_growth_points.append({
                    'index': i,
                    'time': current_time,
                    'diff_value': current_diff,
                    'original_index': i + 1  # Record position in original series
                })

        # 2. Detect plateau phase and determine the true burst start point
        true_burst_points = []
        for growth_point in significant_growth_points:
            i = growth_point['index']

            # Check for a plateau phase before the growth point
            platform_result = self._detect_platform_ahead(
                diffs, i, platform_window, min_platform_stability
            )

            if platform_result['is_platform']:
                # Use the index position in the original series
                burst_start_index = growth_point['original_index']

                # Calculate burst point information (using original series)
                burst_info = self._calculate_burst_metrics(
                    original_series,
                    burst_start_index,  # Use original series index
                    platform_result
                )
                true_burst_points.append(burst_info)

        return true_burst_points

    def _test_significance(
            self,
            diff_value: float,
            alpha: float = 0.05
    ) -> bool:
        """Tests the statistical significance of a differential value."""
        if self.global_diff_model is None:
            return False

        dist_analysis = self.global_diff_model['distribution_analysis']
        filtered_diffs = self.global_diff_model['filtered_diffs']
        use_parametric = self.global_diff_model.get('use_parametric', False)
        best_fit = dist_analysis.get('best_fit', {})
        dist_name = best_fit.get('distribution', 'empirical distribution')

        # Prioritize parametric distribution (if available and fits well)
        if use_parametric and best_fit.get('distribution'):
            try:
                dist_name = best_fit['distribution']
                params = best_fit['params']

                if dist_name == 'norm':
                    # Normal distribution
                    mean, std = params
                    z_score = (diff_value - mean) / std
                    p_value = 1 - stats.norm.cdf(z_score)
                    return p_value < alpha

                elif dist_name == 'lognorm':
                    # Log-normal distribution
                    shape, loc, scale = params
                    lognorm_cdf = stats.lognorm.cdf(diff_value, shape, loc, scale)
                    p_value = 1 - lognorm_cdf
                    return p_value < alpha

                elif dist_name == 't':
                    # t-distribution
                    df, loc, scale = params
                    t_score = (diff_value - loc) / scale
                    p_value = 1 - stats.t.cdf(t_score, df)
                    return p_value < alpha

                elif dist_name == 'gamma':
                    # Gamma distribution
                    a, loc, scale = params
                    gamma_cdf = stats.gamma.cdf(diff_value, a, loc, scale)
                    p_value = 1 - gamma_cdf
                    return p_value < alpha

            except Exception as e:
                print(f"Parametric distribution test failed: {e}")
                # Fallback to empirical distribution if parametric test fails
                dist_name = "empirical distribution (parametric test failed)"

        # Use empirical distribution for testing
        empirical_quantiles = dist_analysis.get('empirical_quantiles', {})
        if empirical_quantiles:
            # Select appropriate quantile based on significance level
            if alpha == 0.01:
                upper_bound = empirical_quantiles['q99']
            elif alpha == 0.05:
                upper_bound = empirical_quantiles['q95']
            else:
                # For other significance levels, dynamically calculate quantile
                upper_bound = np.percentile(filtered_diffs, (1 - alpha) * 100)

            return diff_value > upper_bound

        # Final fallback: use empirical quantile of original data
        upper_bound = np.percentile(filtered_diffs, (1 - alpha) * 100)
        print(f"Using empirical quantile of original data for testing.")
        return diff_value > upper_bound

    def _detect_platform_ahead(
            self,
            diffs: pd.Series,
            growth_index: int,
            window_size: int,
            min_stability: float
    ) -> Dict[str, Any]:
        """
        Detects a plateau phase before a growth point.

        Args:
            diffs: Differenced series.
            growth_index: Index of the growth point.
            window_size: Size of the window.
            min_stability: Minimum stability requirement (between 0-1).

        Returns:
            A dictionary indicating if a platform exists and its metrics.
        """
        if growth_index < window_size:
            return {'is_platform': False}

        # Get the window before the growth point
        start_idx = max(0, growth_index - window_size)
        platform_diffs = diffs.iloc[start_idx:growth_index]

        # Calculate platform stability metrics
        mean_growth = platform_diffs.mean()
        std_growth = platform_diffs.std()

        # Calculate Coefficient of Variation
        if abs(mean_growth) > 1e-5:  # Avoid division by zero
            cv = std_growth / abs(mean_growth)  # Coefficient of variation = standard deviation / |mean|
        else:
            cv = std_growth  # If mean is close to 0, use standard deviation directly

        # Calculate stability score (between 0-1, higher is more stable)
        stability_score = max(0, 1 - cv)

        # Use min_stability parameter to judge platform stability
        is_stable = stability_score >= min_stability

        return {
            'is_platform': is_stable,
            'stability_score': stability_score,
            'mean_growth': mean_growth,
            'std_growth': std_growth,
            'platform_start': diffs.index[start_idx],
            'platform_end': diffs.index[growth_index - 1],
            'window_size': len(platform_diffs)
        }

    def _calculate_burst_metrics(
            self,
            series: pd.Series,
            burst_index: int,
            platform_metrics: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Calculates metrics related to the burst point."""
        time_index = series.index
        burst_time = time_index[burst_index]

        # Calculate pre-window average (up to 3 points before burst)
        pre_window_size = min(3, burst_index)  # Ensure not to exceed series start
        pre_start = max(0, burst_index - pre_window_size)
        pre_values = series.iloc[pre_start:burst_index]
        pre_mean = pre_values.mean() if len(pre_values) > 0 else 0

        # Calculate post-window average (up to 3 points after burst)
        post_window_size = min(3, len(series) - burst_index - 1)  # Ensure not to exceed series end
        post_end = min(len(series), burst_index + post_window_size + 1)
        post_values = series.iloc[burst_index:post_end]
        post_mean = post_values.mean() if len(post_values) > 0 else 0

        # Relative increase
        relative_increase = (post_mean - pre_mean) / pre_mean if pre_mean > 0 else float('inf')

        return {
            'burst_time': burst_time,
            'pre_burst_mean': pre_mean,
            'post_burst_mean': post_mean,
            'relative_increase': relative_increase,
            'platform_stability': platform_metrics['stability_score'],
            'platform_mean_growth': platform_metrics['mean_growth'],
        }

    def save_temp_data(
            self,
            output_dir: Path,
            filename: str = "burst_analysis_temp.pkl"
    ) -> Path:
        """Saves temporary data."""
        output_dir.mkdir(parents=True, exist_ok=True)
        file_path = output_dir / filename

        data_to_save = {
            'global_model': self.global_diff_model,
            'temp_data': self.temp_data,
            'save_time': datetime.now()
        }

        with open(file_path, 'wb') as f:
            pickle.dump(data_to_save, f)

        print(f"Temporary data saved to {file_path}")
        return file_path

    def load_temp_data(
            self,
            input_dir: Path,
            filename: str = "burst_analysis_temp.pkl"
    ) -> Dict[str, Any]:
        """Loads temporary data."""
        file_path = input_dir / filename

        if not file_path.exists():
            raise FileNotFoundError(f"File {file_path} not found.")

        with open(file_path, 'rb') as f:
            loaded_data = pickle.load(f)

        # Restore class state
        self.global_diff_model = loaded_data.get('global_model')
        self.temp_data = loaded_data.get('temp_data', {})

        print(f"Temporary data loaded from {file_path}")
        return loaded_data

    def export_burst_results(
            self,
            burst_results: Dict[str, Any],
            metrics: Dict[str, pd.DataFrame],
            output_dir: Path,
            filename: str = "burst_points_analysis.csv"
    ) -> pd.DataFrame:
        """Exports burst point results to a CSV file (adding final weighted degree)."""
        output_dir.mkdir(parents=True, exist_ok=True)

        all_bursts = []
        burst_points_dict = burst_results['burst_results']

        # Get weighted degree metric data
        if 'node_weighted_degree' not in metrics:
            raise ValueError("Weighted degree metric data not found.")
        w_degree_df = metrics['node_weighted_degree']

        for node, bursts in burst_points_dict.items():
            # Get the final weighted degree for this node
            final_w_degree = None
            if node in w_degree_df.index:
                node_series = w_degree_df.loc[node].dropna()
                if not node_series.empty:
                    final_w_degree = node_series.iloc[-1]  # Value at the last time point

            for burst in bursts:
                burst_data = {
                    'node': node,
                    'burst_time': burst['burst_time'],
                    'pre_burst_mean': burst['pre_burst_mean'],
                    'post_burst_mean': burst['post_burst_mean'],
                    'relative_increase': burst['relative_increase'],
                    'platform_stability': burst['platform_stability'],
                    'final_weighted_degree': final_w_degree  # Add final weighted degree
                }
                all_bursts.append(burst_data)

        # Create DataFrame
        burst_df = pd.DataFrame(all_bursts)

        # Save to CSV
        csv_path = output_dir / filename
        burst_df.to_csv(csv_path, index=False)
        print(f"Burst point analysis results saved to {csv_path}")

        return burst_df

    def plot_burst_analysis(
            self,
            node: str,
            metrics_list: List[str],
            metrics: Dict[str, pd.DataFrame],
            burst_results: Dict[str, Any],
            output_dir: Optional[Path] = None,
            figsize: Tuple[int, int] = (14, 10)
    ):
        """Plot burst point analysis (fixed timestamp error, original logic)"""
        # Use only node_weighted_degree for burst detection, but can plot other metrics
        target_metric = 'node_weighted_degree'

        if target_metric not in metrics or node not in metrics[target_metric].index:
            print(f"No data found for node {node} and metric {target_metric}")
            return

        # Get burst points for this node
        burst_points_dict = burst_results['burst_results']
        node_bursts = burst_points_dict.get(node, [])

        # Create figure with appropriate spacing to avoid title overlap
        fig = plt.figure(figsize=figsize)
        gs = plt.GridSpec(len(metrics_list) + 1, 1, height_ratios=[0.05] + [1] * len(metrics_list))

        # Main title (in its own subplot to avoid overlap)
        title_ax = fig.add_subplot(gs[0])
        title_ax.set_title(f"Burst Point Analysis - Node {node}", fontsize=16, fontweight='bold', pad=20)
        title_ax.axis('off')  # Hide axes for title

        # Create subplots for each metric
        axes = []
        for i in range(len(metrics_list)):
            ax = fig.add_subplot(gs[i + 1])
            axes.append(ax)

        for i, metric in enumerate(metrics_list):
            if metric not in metrics or node not in metrics[metric].index:
                print(f"Skipping metric {metric}, data not found")
                continue

            ax = axes[i]
            ts = metrics[metric].loc[node]

            # Ensure time index is datetime type
            if not isinstance(ts.index, pd.DatetimeIndex):
                try:
                    ts.index = pd.to_datetime(ts.index)
                except:
                    print(f"Warning: Could not convert time index to datetime for metric {metric}")
                    continue

            # Plot time series
            ax.plot(ts.index, ts.values, 'b-', linewidth=2, label=f"{metric}")

            # Mark burst points (detected from node_weighted_degree)
            for burst in node_bursts:
                burst_time = burst['burst_time']

                # Ensure burst time is Timestamp type
                if not isinstance(burst_time, pd.Timestamp):
                    try:
                        burst_time = pd.to_datetime(burst_time)
                    except:
                        print(f"Warning: Could not convert burst time {burst_time} to Timestamp")
                        continue

                # Find closest time point
                time_diff = np.abs(ts.index - burst_time)
                closest_idx = time_diff.argmin()
                burst_value = ts.iloc[closest_idx]

                # Mark burst point
                ax.axvline(x=burst_time, color='red', linestyle='--', alpha=0.7)
                ax.plot(burst_time, burst_value, 'ro', markersize=8)

            # Set subplot title and labels (English)
            ax.set_title(f"{metric} - Burst Detection")
            ax.set_ylabel(metric)
            ax.grid(True)
            ax.legend()

        # Set x-axis label
        axes[-1].set_xlabel("Time")

        # Format date axis
        for ax in axes:
            ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
            ax.xaxis.set_major_locator(mdates.YearLocator())
            plt.setp(ax.xaxis.get_majorticklabels(), rotation=45)

        # Adjust layout to prevent overlap
        plt.tight_layout()
        plt.subplots_adjust(top=0.95)  # Make space for the main title

        # Save or display
        if output_dir:
            output_dir.mkdir(parents=True, exist_ok=True)
            filename = f"burst_analysis_{node[1]}.png".replace(" ", "_").replace("/", "_")
            plt.savefig(output_dir / filename, bbox_inches='tight', dpi=300)
            print(f"Chart saved to {output_dir / filename}")
            plt.close()
        else:
            plt.show()

    def _print_distribution_summary(self, distribution_results: Dict[str, Any], use_parametric: bool):
        """Prints a summary of the distribution analysis."""
        print("\n=== Distribution Analysis Results ===")
        best_fit = distribution_results['best_fit']
        empirical_quantiles = distribution_results.get('empirical_quantiles', {})

        if best_fit['distribution']:
            print(f"Best fitting distribution: {best_fit['distribution']}")
            print(f"K-S Test Statistic: {best_fit['ks_statistic']:.4f}")
            print(f"P-value: {best_fit['p_value']:.4f}")
            print(f"Fit quality: {'Good' if best_fit['good_fit'] else 'Poor'}")
        else:
            print("No suitable parametric distribution found.")

        print(f"Significance testing will use {'parametric distribution' if use_parametric else 'empirical distribution'}.")

        if empirical_quantiles:
            print("Empirical distribution quantiles:")
            print(f"1% Quantile: {empirical_quantiles['q01']:.4f}")
            print(f"5% Quantile: {empirical_quantiles['q05']:.4f}")
            print(f"95% Quantile: {empirical_quantiles['q95']:.4f}")
            print(f"99% Quantile: {empirical_quantiles['q99']:.4f}")

    def _generate_detection_summary(self, burst_results: Dict, matrix: pd.DataFrame) -> Dict:
        """Generates a statistical summary of the detection results."""
        total_bursts = sum(len(bursts) for bursts in burst_results.values())
        nodes_with_bursts = sum(1 for bursts in burst_results.values() if bursts)

        return {
            'total_nodes': len(matrix.index),
            'nodes_with_bursts': nodes_with_bursts,
            'total_bursts': total_bursts,
            'detection_rate': nodes_with_bursts / len(matrix.index) if len(matrix.index) > 0 else 0,
            'avg_bursts_per_node': total_bursts / nodes_with_bursts if nodes_with_bursts > 0 else 0,
            'detection_time': datetime.now()
        }

    def _print_detection_summary(self, summary: Dict):
        """Prints a summary of the detection results."""
        print("\n=== Burst Point Detection Results ===")
        print(f"Total Nodes: {summary['total_nodes']}")
        print(f"Nodes with Bursts Detected: {summary['nodes_with_bursts']}")
        print(f"Total Burst Points: {summary['total_bursts']}")
        print(f"Detection Rate: {summary['detection_rate']:.2%}")
        print(f"Average Bursts per Node: {summary['avg_bursts_per_node']:.2f}")
