import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D


class MeshElement:
    def __init__(self, element_type, nodes):
        self.type = element_type
        self.nodes = nodes


def load_mesh_data(file_path):
    nodes = []
    elements = []
    with open(file_path, 'r') as file:
        content = file.readlines()

    # search nodes data
    node_start = next(i for i, line in enumerate(content) if line.strip() == '(') + 1
    node_end = next(i for i, line in enumerate(content[node_start:], start=node_start) if line.strip() == '))') - 1

    for line in content[node_start:node_end]:
        coords = list(map(float, line.strip().split()))
        if len(coords) == 3:
            nodes.append(coords)

    # search elements data
    elem_start = next(i for i, line in enumerate(content) if '(13 (' in line) + 1
    elem_end = next(i for i, line in enumerate(content[elem_start:], start=elem_start) if '))' in line) - 1

    max_node_index = len(nodes) - 1
    for line in content[elem_start:elem_end]:
        if line.strip() and not line.strip().startswith('('):
            elem_data = line.strip().split()
            if len(elem_data) >= 4:  # least 4 nodes
                try:
                    # 16-10
                    nodes_indices = [min(int(elem_data[i], 16) - 1, max_node_index) for i in range(4)]
                    elements.append(MeshElement(13, nodes_indices))
                except ValueError:
                    print(f"warning：无法解析的元素行: {line.strip()}")

    print(f"load {len(nodes)} nodes and {len(elements)} elements。")
    return np.array(nodes), elements


def visualize_mesh(nodes, elements, max_elements=1000):
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')

    for element in elements[:max_elements]:  # limite elements number
        if element.type == 13:  
            vertices = [nodes[node] for node in element.nodes]
            vertices.append(vertices[0])  
            xs, ys, zs = zip(*vertices)
            ax.plot(xs, ys, zs, 'r-', linewidth=0.5, alpha=0.5)

    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_title(f'Mesh Visualization (showing {min(max_elements, len(elements))} elements)')
    plt.show()


def calculate_element_quality(nodes, element):
    vertices = [nodes[node] for node in element.nodes]
    edges = [
        vertices[1] - vertices[0],
        vertices[2] - vertices[0],
        vertices[3] - vertices[0],
        vertices[2] - vertices[1],
        vertices[3] - vertices[1],
        vertices[3] - vertices[2]
    ]

    volume = np.abs(np.dot(edges[0], np.cross(edges[1], edges[2]))) / 6
    edge_lengths = [np.linalg.norm(edge) for edge in edges]

    if volume == 0 or any(length == 0 for length in edge_lengths):
        return 0

    # caiculate quality index
    shape_factor = volume / (max(edge_lengths) ** 3)
    ideal_volume = (np.mean(edge_lengths) ** 3) / (6 * np.sqrt(2))
    size_factor = min(volume / ideal_volume, ideal_volume / volume)

    quality = shape_factor * size_factor
    return quality


def analyze_mesh_quality(nodes, elements):
    qualities = [calculate_element_quality(nodes, element) for element in elements]
    return np.array(qualities)


def main():
    file_path = r'..\datasets\airfoil\thickness11-20\2517.msh'
    nodes, elements = load_mesh_data(file_path)

    print(f"node number: {len(nodes)}")
    print(f"element number: {len(elements)}")

    print("\nfirst 5 nodes:")
    for node in nodes[:5]:
        print(node)

    print("\nfirst 5 nodes:")
    for element in elements[:5]:
        print(f"type: {element.type}, node: {element.nodes}")

    # mesh quality
    qualities = analyze_mesh_quality(nodes, elements)
    print(f"\naverage element quality: {np.mean(qualities):.4f}")
    print(f"min: {np.min(qualities):.4f}")
    print(f"max: {np.max(qualities):.4f}")

    # keshihua
    visualize_mesh(nodes, elements)

    # figure
    plt.figure(figsize=(10, 6))
    plt.hist(qualities, bins=50, edgecolor='black')
    plt.title('Mesh Element Quality Distribution')
    plt.xlabel('Quality')
    plt.ylabel('Frequency')
    plt.show()


if __name__ == "__main__":
    main()
