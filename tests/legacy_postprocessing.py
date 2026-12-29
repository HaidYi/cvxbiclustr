"""``create_tree`` of cvxclustr 0.3 (postprocessing.py at commit 4672fbb), kept verbatim
except for a removed debug print. Used to check that BiclusterPath reproduces the legacy
JSON trees and heatmaps."""

import numpy as np


def create_tree(key, data):
    gammas = [i for i in data.keys()]
    gamma0_mat = data[gammas[0]]['heatmap']
    nrow = len(gamma0_mat)
    ncol = len(gamma0_mat[0])
    sons_dict = {}
    for j in range(len(gammas)):
        gamma = gammas[j]
        m = data[gamma][key]
        new_tree = {}
        if j != 0:
            if key == "row_memship":
                ncol = len(data[gamma]['heatmap'][0])
            else:
                nrow = len(data[gamma]['heatmap'])
            new_heatmap = np.zeros((nrow, ncol))
        for i in range(len(m)):
            father = m[i]
            me = i
            faga = f'{father}_{gamma}'
            if (faga not in sons_dict) and (father not in new_tree.keys()):
                new_tree[father] = {"name": [f'{father}_{gamma}'], "children": []}
                sons_dict[f'{father}_{gamma}'] = []
            if j == 0:  # the first gamma index
                new_tree[father]["children"].append({"name": [me]})  # leaf nodes
                sons_dict[f'{father}_{gamma}'].append(me)
            else:
                last_gamma = gammas[j - 1]
                new_tree[father]["children"].append(tree[me])
                sons_dict[f'{father}_{gamma}'].extend(sons_dict[f'{me}_{last_gamma}'])
                sons_indices = list(set(sons_dict[f'{me}_{last_gamma}']))
                if key == "row_memship":
                    mylist = [data[gamma]['heatmap'][me, :] for ii in range(len(sons_indices))]
                    new_heatmap[sons_indices, ] = np.vstack(mylist)
                else:
                    mylist = [data[gamma]['heatmap'][:, me] for ii in range(len(sons_indices))]
                    new_heatmap[:, sons_indices] = np.column_stack(mylist)
        tree = new_tree.copy()
        if j != 0:
            data[gamma]['heatmap'] = new_heatmap
    tree = {"name": "root", "children": [tree[iii] for iii in tree.keys()]}
    return tree, data
