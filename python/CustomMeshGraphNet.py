# SPDX-FileCopyrightText: Copyright (c) 2023 - 2024 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Fichier modifié à partir du MeshGraphNet de PhysicsNeMo : encodeurs distincts pour les nœuds
# physiques et les ghost nodes, processeur réduit à l'alternance des blocs d'arêtes et de nœuds.
"""MeshGraphNet avec ghost nodes, construit avec les couches de PhysicsNeMo."""
import os

from torch import nn

# PhysicsNeMo prend la LayerNorm de Transformer Engine dès que CUDA est disponible.
# Celle de PyTorch garde les clés des poids entraînés avec Modulus.
os.environ["PHYSICSNEMO_FORCE_TE"] = "false"

from physicsnemo.models.gnn_layers.mesh_edge_block import MeshEdgeBlock  # noqa: E402
from physicsnemo.models.gnn_layers.mesh_graph_mlp import MeshGraphMLP  # noqa: E402
from physicsnemo.models.gnn_layers.mesh_node_block import MeshNodeBlock  # noqa: E402
from physicsnemo.models.meta import ModelMetaData  # noqa: E402
from physicsnemo.models.module import Module  # noqa: E402


class MeshGraphNetProcessor(nn.Module):
    """Passage de messages : chaque couche met à jour les arêtes, puis les nœuds."""

    def __init__(self, processor_size, hidden_dim, activation_fn, do_concat_trick):
        super().__init__()
        block = dict(
            input_dim_nodes=hidden_dim, input_dim_edges=hidden_dim, output_dim=hidden_dim, hidden_dim=hidden_dim,
            hidden_layers=2, activation_fn=activation_fn, norm_type="LayerNorm", recompute_activation=False,
        )
        # Tous les blocs d'arêtes sont créés avant les blocs de nœuds : cet ordre fixe le tirage des
        # poids initiaux pour une graine donnée.
        edge_blocks = [MeshEdgeBlock(do_concat_trick=do_concat_trick, **block) for _ in range(processor_size)]
        node_blocks = [MeshNodeBlock(aggregation="sum", **block) for _ in range(processor_size)]
        self.processor_layers = nn.ModuleList(
            layer for blocks in zip(edge_blocks, node_blocks) for layer in blocks
        )

    def forward(self, node_features, edge_features, graph):
        for layer in self.processor_layers:
            edge_features, node_features = layer(edge_features, node_features, graph)
        return node_features


class MeshGraphNetWithSourceNodes(Module):
    """MeshGraphNet dont les nœuds physiques et les ghost nodes ont chacun leur encodeur.

    Les deux encodeurs amènent leurs entrées dans le même espace latent. Le processeur échange ensuite
    les messages sur tout le graphe, et le décodeur prédit les incréments des seuls nœuds physiques.
    """

    def __init__(
        self, input_dim_nodes_phys, input_dim_nodes_src, input_dim_edges, output_dim,
        processor_size, hidden_dim, do_concat_trick,
    ):
        # Le nom fixe celui des fichiers de poids : MeshGraphNet.0.<époque>.mdlus.
        super().__init__(meta=ModelMetaData(name="MeshGraphNet"))
        activation_fn = nn.SELU()

        def mlp(input_dim, output_dim, norm_type="LayerNorm"):
            return MeshGraphMLP(
                input_dim, output_dim=output_dim, hidden_dim=hidden_dim, hidden_layers=2,
                activation_fn=activation_fn, norm_type=norm_type, recompute_activation=False,
            )

        self.edge_encoder = mlp(input_dim_edges, hidden_dim)
        self.physical_node_encoder = mlp(input_dim_nodes_phys, hidden_dim)
        self.source_node_encoder = mlp(input_dim_nodes_src, hidden_dim)
        self.node_decoder = mlp(hidden_dim, output_dim, norm_type=None)
        self.processor = MeshGraphNetProcessor(processor_size, hidden_dim, activation_fn, do_concat_trick)

    def forward(self, graph, x_phys, x_src, edge_features):
        latent_phys = self.physical_node_encoder(x_phys)
        node_latent = latent_phys.new_zeros(graph.num_nodes, latent_phys.shape[1])
        node_latent[~graph.is_source] = latent_phys
        node_latent[graph.is_source] = self.source_node_encoder(x_src)
        node_latent = self.processor(node_latent, self.edge_encoder(edge_features), graph)
        return self.node_decoder(node_latent[~graph.is_source])


def build_model(cfg):
    """Modèle décrit par un YAML de bin/conf."""
    return MeshGraphNetWithSourceNodes(
        input_dim_nodes_phys=cfg.num_input_features,
        input_dim_nodes_src=cfg.num_input_features_source,
        input_dim_edges=cfg.num_edge_features,
        output_dim=cfg.num_output_features,
        processor_size=cfg.mp_layers,
        hidden_dim=cfg.hidden_dim,
        do_concat_trick=cfg.do_concat_trick,
    )
