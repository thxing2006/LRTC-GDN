from _io import TextIOWrapper
import glob
from io import TextIOWrapper


def get_feature_map(dataset):
    feature_file: TextIOWrapper = open(f'./data/{dataset}/list.txt', 'r')
    feature_list = []
    for ft in feature_file:
        feature_list.append(ft.strip())

    return feature_list
# graph is 'fully-connect'
def get_fc_graph_struc(dataset):
    feature_file: TextIOWrapper = open(f'./data/{dataset}/list.txt', 'r')

    struc_map = {}
    feature_list = []
    for ft in feature_file:
        feature_list.append(ft.strip())

    for ft in feature_list:
        if ft not in struc_map:
            struc_map[ft] = []

        for other_ft in feature_list:
            if other_ft is not ft:
                struc_map[ft].append(other_ft)
    
    return struc_map


def get_topology_graph_struc(dataset):
    """Physical bus topology (node = Bus{k}_{V,Angle,P,Q}).

    Reads the offline cache written by tools/make_topology_edges.py. Raising here
    is intentional: a missing cache must not silently fall back to the fully
    connected graph, because that would make the "physical topology" row name a
    different object than it claims.
    """
    import json
    import os

    path = f'./data/{dataset}/topology_edges.json'
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f'{path} not found; run tools/make_topology_edges.py under the '
            f'pandapower environment first')

    with open(path, 'r', encoding='utf-8') as f:
        meta = json.load(f)

    feature_list = meta['feature_list']
    struc_map = {name: [] for name in feature_list}
    for i, j in meta['edges']:
        struc_map[feature_list[i]].append(feature_list[j])
    return struc_map

def get_prior_graph_struc(dataset):
    feature_file: TextIOWrapper = open(f'./data/{dataset}/features.txt', 'r')

    struc_map = {}
    feature_list = []
    for ft in feature_file:
        feature_list.append(ft.strip())

    for ft in feature_list:
        if ft not in struc_map:
            struc_map[ft] = []
        for other_ft in feature_list:
            if dataset == 'wadi' or dataset == 'wadi2':
                # same group, 1_xxx, 2A_xxx, 2_xxx
                if other_ft is not ft and other_ft[0] == ft[0]:
                    struc_map[ft].append(other_ft)
            elif dataset == 'swat':
                # FIT101, PV101
                if other_ft is not ft and other_ft[-3] == ft[-3]:
                    struc_map[ft].append(other_ft)

    
    return struc_map



 
def get_power_graph_struc(dataset):

    # IEEE9拓扑
    bus_topology: dict[int, list[int]] = {
        0: [3],
        1: [7],
        2: [5],
        3: [0,4,8],
        4: [3,5],
        5: [2,4,6],
        6: [5,7],
        7: [1,6,8],
        8: [3,7]
    }

    # 四个物理量
    attrs: list[str] = ["V","Angle","P","Q"]

    struc_map = {}

    # ====== 每个Bus ======
    for bus in range(9):

        # Bus内部四个特征
        self_features: list[str] = [
            f"Bus{bus}_{a}" for a in attrs
        ]

        for feature in self_features:

            struc_map[feature] = []

            # ① Bus内部全部连接
            for other in self_features:

                if other != feature:
                    struc_map[feature].append(other)

            # ② 相邻Bus
            for nb in bus_topology[bus]:

                for a in attrs:

                    struc_map[feature].append(
                        f"Bus{nb}_{a}"
                    )

    return struc_map




#try:
#    from graph_57 import struc_map
#except:
#    from util.graph_57 import struc_map

#def get_power_graph_struc(dataset):
    # 直接返回预生成的57节点拓扑映射，格式和原9节点完全一致
    return struc_map
