"""
PyConcept 测试脚本
用于逐行测试和调试包的功能
"""

import sys
from pathlib import Path

# 获取当前工作目录
project_root = Path.cwd().parent  # 假设项目根目录是当前目录的父目录
sys.path.append(str(project_root))
print(f"项目根目录: {project_root}")

# 导入PyConcept模块
try:
    from pyConcept.basic.data_fetch import OpenAlexDataFetcher
    from pyConcept.basic.temporal_network import TemporalNetworkBuilder
    from pyConcept.basic.temporal_metrics import DynamicMetricsBuilder
    from pyConcept.basic.burst_detection import BurstConceptAnalyzer
    from pyConcept.basic.community_analysis import DynamicCommunityAnalyzer
    from pyConcept.basic.burst_prediction import BurstConceptPredictor
    from pyConcept.basic.granger_causality import GrangerCausalityAnalyzer
    from pyConcept.basic.visualization import ConceptVisualizer

    print("PyConcept模块导入成功!")
except ImportError as e:
    print(f"导入PyConcept模块失败: {e}")
    sys.exit(1)

# 配置参数
CONCEPT_ID = "https://openalex.org/C2776912625"  # SLE概念ID
START_DATE = "2005-01-01"
END_DATE = "2025-09-30"
MAX_RECORDS = 99999  # 测试时使用少量数据
OUTPUT_DIR = project_root / "test_results"
OUTPUT_DIR.mkdir(exist_ok=True)



fetcher = OpenAlexDataFetcher()
fetcher.update_concept_cache()
print("步骤1: 获取概念数据...")
data = fetcher.fetch_data(
    concept_id=CONCEPT_ID,
    from_publication_date=START_DATE,
    to_publication_date=END_DATE,
    max_records=MAX_RECORDS
)

print(f"获取到 {len(data)} 条记录")
print(f"数据示例:\n{data.head(2)}")

# 保存为Pickle
# data_file = OUTPUT_DIR / "test_data.pkl"
# data.to_pickle(data_file)
fetcher.save_data(data, OUTPUT_DIR)
# 读取Pickle
# data = pd.read_pickle(data_file)
data = fetcher.load_data(OUTPUT_DIR)
print(fetcher.describe_data(data))

##########
network_builder = TemporalNetworkBuilder()
networks = network_builder.build_temporal_networks(data, window_size=6)

network_builder.save_networks(networks, output_dir=OUTPUT_DIR)
networks = network_builder.load_networks(OUTPUT_DIR)
print(network_builder.describe_temporal_networks(networks, data, window_size=6))

##########
analyzer1 = DynamicMetricsBuilder()
metrics = analyzer1.build_dynamic_metrics(networks)

analyzer1.save_metrics(metrics['metrics'], metrics['additional_results'], output_dir=OUTPUT_DIR)
metrics = analyzer1.load_metrics(OUTPUT_DIR)
top_nodes = analyzer1.get_top_nodes_by_metric(
    metrics['metrics'],
    metric_name='node_weighted_degree',
    time_point='2015-09-30 00:00:00',
    n=10
)


# 初始化分析器
analyzer = BurstConceptAnalyzer(min_series_length=6)

# 1. 构建全局差分分布模型
global_model = analyzer.build_global_diff_model(
    metrics=metrics['metrics'],
    target_metric='node_weighted_degree',
    remove_extreme=True,
    extreme_threshold=0.001
)


# 2. 检测爆发点
burst_results = analyzer.detect_burst_points(
    metrics=metrics['metrics'],
    target_metric='node_weighted_degree',
    significance_level=0.1,
    platform_window=5,  # 根据您的图片，平台期通常有3-5个时间点
    min_platform_stability=0.3,  # 越大要求较高的平台稳定性
    min_final_value=200
)

# 3. 获取检测到爆发的节点列表
burst_nodes_dict = burst_results['burst_results']
meaningful_nodes = [(node, len(bursts)) for node, bursts in burst_nodes_dict.items() if bursts]
meaningful_nodes_sorted = sorted(meaningful_nodes, key=lambda x: x[1], reverse=True)

# 4. 选择目标节点进行详细分析
# 可以选择爆发点最多的节点，或者根据您的图片选择特定节点

target_node = meaningful_nodes_sorted[1][0]  # 选择爆发点最多的节点
print(f"\n选择节点 {target_node} 进行详细分析")

# 查看该节点的爆发点详情
node_bursts = burst_nodes_dict[target_node]
print(f"节点 {target_node} 的爆发点详情:")
for i, burst in enumerate(node_bursts):
    print(f"爆发点 {i + 1}:")
    print(f"  时间: {burst['burst_time']}")
    print(f"  相对增长: {burst['relative_increase']:.2%}")
    print(f"  平台稳定性: {burst['platform_stability']:.3f}")

# 5. 保存临时数据
analyzer.save_temp_data(output_dir=OUTPUT_DIR)

# 6. 导出爆发点结果
export_df = analyzer.export_burst_results(
    burst_results=burst_results,
    metrics=metrics['metrics'],
    output_dir=OUTPUT_DIR
)

# 7. 绘制爆发点分析图
analyzer.plot_burst_analysis(
    node=target_node,
    metrics_list=['node_weighted_degree', 'node_betweenness', 'participation_coefficient'],
    metrics=metrics['metrics'],
    burst_results=burst_results,
    output_dir=OUTPUT_DIR
)




##########
# 初始化预测器
predictor = BurstConceptPredictor()

# 准备训练数据（直接使用已有的爆发检测结果）
X, y = predictor.prepare_training_data(
    networks, metrics['metrics'], burst_results,
    min_history_length=8,
    short_window=3,
    long_window=8
)

# 训练模型
training_results = predictor.train_model(
    X, y,
    test_size=0.3,
    model_type='random_forest',
    n_folds=5
)
training_results
# 预测爆发概率
target_nodes = metrics['metrics']['node_weighted_degree'].index[3]
predictions = predictor.predict_burst_probability(
    networks, metrics['metrics'], burst_results,
    target_nodes=target_nodes,
    short_window=3,
    long_window=8,
    min_history_length=8
)

# 保存模型
predictor.save_model(OUTPUT_DIR)



##############
granger_analyzer = GrangerCausalityAnalyzer(max_lag=6, significance_level=0.01)
node_list = [node for node, count in meaningful_nodes]#metrics得到的东西都是元组，之前不是

# 分析爆发点之间的因果关系
causality_results = granger_analyzer.analyze_causality_network(
    metrics['metrics'],
    burst_nodes=node_list,
    metric='node_weighted_degree'
)

# 识别显著的因果关系
causal_relationships = granger_analyzer.identify_causal_relationships(causality_results)
full_table = granger_analyzer.export_causal_relationships_table(
    causal_relationships,
    output_dir=OUTPUT_DIR
)

# 指定关注的节点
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

# 提取相关结果
filtered_table = granger_analyzer.extract_causal_relationships_for_nodes(
    causal_relationships,
    node_list=burst_concepts_list,
    output_dir=OUTPUT_DIR
)

# 可视化因果网络
granger_analyzer.visualize_causal_network(
    causal_relationships,
    output_file="causal_network.html",
    title="爆发点格兰杰因果网络"
)

# 描述因果网络特征
description = granger_analyzer.describe_causal_relationships(causal_relationships)
print(description)


############


##########
analyzer2 = DynamicCommunityAnalyzer()
community_partitions = metrics['additional_results']['community_partitions']
node_list = [node[0] for node in burst_concepts_list]#metrics得到的东西都是元组，之前不是
evolution_network = analyzer2.build_community_evolution_network(community_partitions)
comm_metrics = analyzer2.analyze_communities(networks, community_partitions)
nodes_trajectory = analyzer2.get_trajectory_for_nodes(node_list , community_partitions)

node = node_list[0]
evolution_data = analyzer2.get_node_community_evolution(node)


df = analyzer2.generate_node_community_features_table(
    node_list=burst_concepts_list,
    community_features=comm_metrics,
    node_trajectories=nodes_trajectory,
    output_dir=OUTPUT_DIR
)

# 可视化节点的社区演化
analyzer2.visualize_node_community_evolution(
        evolution_data["evolution_subgraph"],
        output_file=f"community_evolution.html"
    )
