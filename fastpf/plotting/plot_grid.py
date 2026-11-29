import numpy as np


def plot_grid(grid, filename=None, S=None, ax=None, layout="force", node_labels=False):
    """Draw a grid dict as a graph with matplotlib and networkx.

    Slack nodes are green, nodes with load in `S` orange, all others gray.
    Node positions are taken from the node keys "x" and "y" if every node
    has them, otherwise from `layout` ("force" or "spring").

    With `filename` the figure is saved there instead of shown, which also
    works without a display. Pass `ax` to draw into an existing axes.
    Returns the matplotlib axes.
    """
    try:
        import matplotlib.pyplot as plt
        import networkx as nx
    except ImportError as error:
        raise ImportError(
            "plot_grid needs matplotlib and networkx: pip install fastpf[plot]"
        ) from error

    nodes = sorted(grid["nodes"], key=lambda node: node["id"])

    graph = nx.Graph()
    graph.add_nodes_from(node["id"] for node in nodes)
    graph.add_edges_from((line["from"], line["to"]) for line in grid["lines"])

    if all("x" in node and "y" in node for node in nodes):
        positions = {node["id"]: (node["x"], node["y"]) for node in nodes}
    elif layout == "spring":
        positions = nx.spring_layout(graph, seed=0)
    elif layout == "force":
        positions = nx.kamada_kawai_layout(graph)
    else:
        raise ValueError(f'layout must be "force" or "spring", not {layout!r}')

    if S is None:
        has_load = np.ones(len(nodes), dtype=bool)
    else:
        has_load = np.any(np.atleast_2d(S) != 0, axis=0)

    node_color = []
    node_size = []
    for node in nodes:
        if node.get("is_slack"):
            node_color.append("green")
            node_size.append(40)
        elif has_load[node["id"]]:
            node_color.append("orangered")
            node_size.append(18)
        else:
            node_color.append("dimgray")
            node_size.append(4)

    fig = None
    if ax is None:
        fig, ax = plt.subplots()
    ax.axis("off")

    nx.draw_networkx(
        graph,
        ax=ax,
        pos=positions,
        nodelist=[node["id"] for node in nodes],
        node_color=node_color,
        node_size=node_size,
        edge_color="gray",
        width=1.5,
        with_labels=node_labels,
    )

    if filename:
        ax.figure.savefig(filename, dpi=200, bbox_inches="tight")
    elif fig is not None:
        plt.show()

    return ax
