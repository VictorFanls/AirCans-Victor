import matplotlib.pyplot as plt
import numpy as np
import os
import datetime
from data.obj_prepare import load_msh_file

def read_obj(filename):
    vertices = []
    faces = []

    with open(filename, 'r') as file:
        for line in file:
            parts = line.split()
            if not parts:
                continue
            if parts[0] == 'v':
                vertices.append([float(parts[1]), float(parts[2])])
            elif parts[0] == 'f':
                face = [int(index.split('/')[0]) - 1 for index in parts[1:]]
                faces.append(face)

    return np.array(vertices), faces


def plot_mesh(vertices, faces, img_path=None):
    plt.figure(figsize=(8, 6))
    for face in faces:
        polygon = np.array([vertices[i] for i in face] + [vertices[face[0]]])
        plt.plot(polygon[:, 0], polygon[:, 1], 'k-')
    plt.axis('equal')
    # plt.show()
    if img_path is not None:
        plt.savefig(img_path)
    else:
        plt.show()
    plt.close()


def plot_edges(vertices, edges):
    plt.figure(figsize=(8, 6))
    for edge in edges:
        point1 = vertices[edge[0]]
        point2 = vertices[edge[1]]
        plt.plot([point1[0], point2[0]], [point1[1], point2[1]], 'k-')
    plt.axis('equal')
    # plt.show()
    temp = datetime.datetime.now()
    temp = temp.strftime('%Y%m%d_%H%M%S')

    if not os.path.exists('log'):
        os.makedirs('log')

    plt.savefig(f'log/temp_{temp}_edges_{len(edges)}.png')
    plt.close()


def get_edges(paths):
    for path in paths:
        edges_list = []
        vertices, faces = load_msh_file(path)
        edge2key = dict()
        edges_count = 0
        for face_id, face in enumerate(faces):
            faces_edges = []
            for i in range(3):
                cur_edge = (face[i], face[(i + 1) % 3])
                faces_edges.append(cur_edge)
            for idx, edge in enumerate(faces_edges):
                edge = tuple(sorted(list(edge)))
                faces_edges[idx] = edge
                if edge not in edge2key:
                    edge2key[edge] = edges_count
                    edges_list.append(edge)
        print(f"path is {path}, len of vertices is {vertices.shape[0]} len of edges is {len(edge2key)}")
        plot_edges(vertices, edges_list)


def read_file_len(paths):
    max_f = 0
    for path in paths:
        f = open(path[0])
        sum_lines = sum(1 for _ in f)
        print(f"file {path[0]} has {sum_lines} lines")
        f.close()
        max_f = max(max_f, sum_lines)
    print(f"max_f is {max_f}")


def check_ifexist(paths):
    """
    ensure the directory of the file path exists

    Args:
        file_path (str)
    """
    directory = os.path.dirname(paths)

    if not os.path.exists(directory):
        os.makedirs(directory)
        print(f"{directory} created...")


def show_ori_pics(paths):
    obj_files = []
    for root, dirs, files in os.walk(paths):
        for file in files:
            if file.endswith('.obj'):
                obj_files.append(os.path.join(root, file))
    # print(obj_files)
    for obj_file in obj_files:
        vertices, faces = read_obj(obj_file)
        img_path = obj_file.replace('.obj', '.png')
        img_path = img_path.replace('datasets', 'oriPics')
        check_ifexist(img_path)
        plot_mesh(vertices, faces, img_path)


if __name__ == '__main__':
    show_ori_pics(r'../datasets/airfoil-simple')

    # filename = r'C:\Users\s356058\Documents\projects\meshcnn-lushun\error_dataset\coarse simple\fluent22007.obj'
    # vertices, faces = read_obj(filename)
    # plot_mesh(vertices, faces, img_path=r"C:\Users\s356058\Documents\projects\meshcnn-lushun\error_dataset\coarse simple\fluent22007.png")

    # vertices = np.array([
    #     [1, 0, 0],
    #     [-2, 0.8, 0],
    #     [-2, 0.6, 0],
    #     [0.02534759, 0.06445431, 0],
    #     [0.03171379, 0.06916014, 0],
    #     [0.00830877, 0.05076565, 0]
    # ])
    # edges = np.array([
    #     [0, 1],
    #     [1, 2],
    #     [2, 0],
    #     [3, 4],
    #     [4, 5],
    #     [5, 3]
    # ])
    # # plot_edges(vertices, edges)
    #
    # path1 = ['C:\\Users\\s356058\\Documents\\projects\\MeshCNN\\datasets\\airfoil-best\\thickness1-10\\1410.msh',
    #          'C:\\Users\\s356058\\Documents\\projects\\MeshCNN\\datasets\\airfoil-best\\thickness1-10\\2110.msh',
    #          'C:\\Users\\s356058\\Documents\\projects\\MeshCNN\\datasets\\airfoil-best\\thickness1-10\\2309.msh',
    #          'C:\\Users\\s356058\\Documents\\projects\\MeshCNN\\datasets\\airfoil-best\\thickness1-10\\2710.msh',
    #          'C:\\Users\\s356058\\Documents\\projects\\MeshCNN\\datasets\\airfoil-best\\thickness1-10\\3108.msh',
    #          'C:\\Users\\s356058\\Documents\\projects\\MeshCNN\\datasets\\airfoil-best\\thickness1-10\\5210.msh',
    #          'C:\\Users\\s356058\\Documents\\projects\\MeshCNN\\datasets\\airfoil-best\\thickness1-10\\6210.msh',
    #          'C:\\Users\\s356058\\Documents\\projects\\MeshCNN\\datasets\\airfoil-best\\thickness1-10\\6409.msh',
    #          'C:\\Users\\s356058\\Documents\\projects\\MeshCNN\\datasets\\airfoil-best\\thickness11-20\\0018.msh',
    #          'C:\\Users\\s356058\\Documents\\projects\\MeshCNN\\datasets\\airfoil-best\\thickness11-20\\2215.msh',
    #          'C:\\Users\\s356058\\Documents\\projects\\MeshCNN\\datasets\\airfoil-best\\thickness11-20\\2220.msh',
    #          'C:\\Users\\s356058\\Documents\\projects\\MeshCNN\\datasets\\airfoil-best\\thickness11-20\\2314.msh',
    #          'C:\\Users\\s356058\\Documents\\projects\\MeshCNN\\datasets\\airfoil-best\\thickness11-20\\2315.msh',
    #          'C:\\Users\\s356058\\Documents\\projects\\MeshCNN\\datasets\\airfoil-best\\thickness11-20\\2414.msh',
    #          'C:\\Users\\s356058\\Documents\\projects\\MeshCNN\\datasets\\airfoil-best\\thickness11-20\\2418.msh',
    #          'C:\\Users\\s356058\\Documents\\projects\\MeshCNN\\datasets\\airfoil-best\\thickness11-20\\2517.msh',
    #          'C:\\Users\\s356058\\Documents\\projects\\MeshCNN\\datasets\\airfoil-best\\thickness11-20\\2611.msh',
    #          'C:\\Users\\s356058\\Documents\\projects\\MeshCNN\\datasets\\airfoil-best\\thickness11-20\\2613.msh',
    #          'C:\\Users\\s356058\\Documents\\projects\\MeshCNN\\datasets\\airfoil-best\\thickness11-20\\2714.msh',
    #          'C:\\Users\\s356058\\Documents\\projects\\MeshCNN\\datasets\\airfoil-best\\thickness11-20\\2717.msh',
    #          'C:\\Users\\s356058\\Documents\\projects\\MeshCNN\\datasets\\airfoil-best\\thickness11-20\\3412.msh',
    #          'C:\\Users\\s356058\\Documents\\projects\\MeshCNN\\datasets\\airfoil-best\\thickness11-20\\3420.msh',
    #          'C:\\Users\\s356058\\Documents\\projects\\MeshCNN\\datasets\\airfoil-best\\thickness11-20\\3516.msh',
    #          'C:\\Users\\s356058\\Documents\\projects\\MeshCNN\\datasets\\airfoil-best\\thickness11-20\\3611.msh',
    #          'C:\\Users\\s356058\\Documents\\projects\\MeshCNN\\datasets\\airfoil-best\\thickness11-20\\4419.msh',
    #          'C:\\Users\\s356058\\Documents\\projects\\MeshCNN\\datasets\\airfoil-best\\thickness11-20\\4616.msh',
    #          'C:\\Users\\s356058\\Documents\\projects\\MeshCNN\\datasets\\airfoil-best\\thickness11-20\\4717.msh',
    #          'C:\\Users\\s356058\\Documents\\projects\\MeshCNN\\datasets\\airfoil-best\\thickness11-20\\5220.msh',
    #          'C:\\Users\\s356058\\Documents\\projects\\MeshCNN\\datasets\\airfoil-best\\thickness11-20\\5311.msh',
    #          'C:\\Users\\s356058\\Documents\\projects\\MeshCNN\\datasets\\airfoil-best\\thickness21-30\\0024.msh',
    #          'C:\\Users\\s356058\\Documents\\projects\\MeshCNN\\datasets\\airfoil-best\\thickness21-30\\2424.msh',
    #          'C:\\Users\\s356058\\Documents\\projects\\MeshCNN\\datasets\\airfoil-best\\thickness21-30\\2621.msh',
    #          'C:\\Users\\s356058\\Documents\\projects\\MeshCNN\\datasets\\airfoil-best\\thickness21-30\\3121.msh',
    #          'C:\\Users\\s356058\\Documents\\projects\\MeshCNN\\datasets\\airfoil-best\\thickness21-30\\3127.msh',
    #          'C:\\Users\\s356058\\Documents\\projects\\MeshCNN\\datasets\\airfoil-best\\thickness21-30\\3421.msh',
    #          'C:\\Users\\s356058\\Documents\\projects\\MeshCNN\\datasets\\airfoil-best\\thickness21-30\\4222.msh',
    #          'C:\\Users\\s356058\\Documents\\projects\\MeshCNN\\datasets\\airfoil-best\\thickness21-30\\4421.msh',
    #          'C:\\Users\\s356058\\Documents\\projects\\MeshCNN\\datasets\\airfoil-best\\thickness21-30\\5430.msh']
    #
    # path2 = [('C:\\Users\\s356058\\Documents\\projects\\MeshCNN\\datasets\\airfoil-best\\thickness1-10\\train\\1410.obj', 0),
    #          ('C:\\Users\\s356058\\Documents\\projects\\MeshCNN\\datasets\\airfoil-best\\thickness1-10\\train\\2110.obj', 0),
    #          ('C:\\Users\\s356058\\Documents\\projects\\MeshCNN\\datasets\\airfoil-best\\thickness1-10\\train\\2309.obj', 0),
    #          ('C:\\Users\\s356058\\Documents\\projects\\MeshCNN\\datasets\\airfoil-best\\thickness1-10\\train\\2710.obj', 0),
    #          ('C:\\Users\\s356058\\Documents\\projects\\MeshCNN\\datasets\\airfoil-best\\thickness1-10\\train\\3108.obj', 0),
    #          ('C:\\Users\\s356058\\Documents\\projects\\MeshCNN\\datasets\\airfoil-best\\thickness1-10\\train\\5210.obj', 0),
    #          ('C:\\Users\\s356058\\Documents\\projects\\MeshCNN\\datasets\\airfoil-best\\thickness1-10\\train\\6210.obj', 0),
    #          ('C:\\Users\\s356058\\Documents\\projects\\MeshCNN\\datasets\\airfoil-best\\thickness1-10\\train\\6409.obj', 0),
    #          ('C:\\Users\\s356058\\Documents\\projects\\MeshCNN\\datasets\\airfoil-best\\thickness11-20\\train\\0018.obj', 1),
    #          ('C:\\Users\\s356058\\Documents\\projects\\MeshCNN\\datasets\\airfoil-best\\thickness11-20\\train\\2215.obj', 1),
    #          ('C:\\Users\\s356058\\Documents\\projects\\MeshCNN\\datasets\\airfoil-best\\thickness11-20\\train\\2220.obj', 1),
    #          ('C:\\Users\\s356058\\Documents\\projects\\MeshCNN\\datasets\\airfoil-best\\thickness11-20\\train\\2314.obj', 1),
    #          ('C:\\Users\\s356058\\Documents\\projects\\MeshCNN\\datasets\\airfoil-best\\thickness11-20\\train\\2315.obj', 1),
    #          ('C:\\Users\\s356058\\Documents\\projects\\MeshCNN\\datasets\\airfoil-best\\thickness11-20\\train\\2414.obj', 1),
    #          ('C:\\Users\\s356058\\Documents\\projects\\MeshCNN\\datasets\\airfoil-best\\thickness11-20\\train\\2418.obj', 1),
    #          ('C:\\Users\\s356058\\Documents\\projects\\MeshCNN\\datasets\\airfoil-best\\thickness11-20\\train\\2517.obj', 1),
    #          ('C:\\Users\\s356058\\Documents\\projects\\MeshCNN\\datasets\\airfoil-best\\thickness11-20\\train\\2611.obj', 1),
    #          ('C:\\Users\\s356058\\Documents\\projects\\MeshCNN\\datasets\\airfoil-best\\thickness11-20\\train\\2613.obj', 1),
    #          ('C:\\Users\\s356058\\Documents\\projects\\MeshCNN\\datasets\\airfoil-best\\thickness11-20\\train\\2714.obj', 1),
    #          ('C:\\Users\\s356058\\Documents\\projects\\MeshCNN\\datasets\\airfoil-best\\thickness11-20\\train\\2717.obj', 1),
    #          ('C:\\Users\\s356058\\Documents\\projects\\MeshCNN\\datasets\\airfoil-best\\thickness11-20\\train\\3412.obj', 1),
    #          ('C:\\Users\\s356058\\Documents\\projects\\MeshCNN\\datasets\\airfoil-best\\thickness11-20\\train\\3420.obj', 1),
    #          ('C:\\Users\\s356058\\Documents\\projects\\MeshCNN\\datasets\\airfoil-best\\thickness11-20\\train\\3516.obj', 1),
    #          ('C:\\Users\\s356058\\Documents\\projects\\MeshCNN\\datasets\\airfoil-best\\thickness11-20\\train\\3611.obj', 1),
    #          ('C:\\Users\\s356058\\Documents\\projects\\MeshCNN\\datasets\\airfoil-best\\thickness11-20\\train\\4419.obj', 1),
    #          ('C:\\Users\\s356058\\Documents\\projects\\MeshCNN\\datasets\\airfoil-best\\thickness11-20\\train\\4616.obj', 1),
    #          ('C:\\Users\\s356058\\Documents\\projects\\MeshCNN\\datasets\\airfoil-best\\thickness11-20\\train\\4717.obj', 1),
    #          ('C:\\Users\\s356058\\Documents\\projects\\MeshCNN\\datasets\\airfoil-best\\thickness11-20\\train\\5220.obj', 1),
    #          ('C:\\Users\\s356058\\Documents\\projects\\MeshCNN\\datasets\\airfoil-best\\thickness11-20\\train\\5311.obj', 1),
    #          ('C:\\Users\\s356058\\Documents\\projects\\MeshCNN\\datasets\\airfoil-best\\thickness21-30\\train\\0024.obj', 2),
    #          ('C:\\Users\\s356058\\Documents\\projects\\MeshCNN\\datasets\\airfoil-best\\thickness21-30\\train\\2424.obj', 2),
    #          ('C:\\Users\\s356058\\Documents\\projects\\MeshCNN\\datasets\\airfoil-best\\thickness21-30\\train\\2621.obj', 2),
    #          ('C:\\Users\\s356058\\Documents\\projects\\MeshCNN\\datasets\\airfoil-best\\thickness21-30\\train\\3121.obj', 2),
    #          ('C:\\Users\\s356058\\Documents\\projects\\MeshCNN\\datasets\\airfoil-best\\thickness21-30\\train\\3127.obj', 2),
    #          ('C:\\Users\\s356058\\Documents\\projects\\MeshCNN\\datasets\\airfoil-best\\thickness21-30\\train\\3421.obj', 2),
    #          ('C:\\Users\\s356058\\Documents\\projects\\MeshCNN\\datasets\\airfoil-best\\thickness21-30\\train\\4222.obj', 2),
    #          ('C:\\Users\\s356058\\Documents\\projects\\MeshCNN\\datasets\\airfoil-best\\thickness21-30\\train\\4421.obj', 2),
    #          ('C:\\Users\\s356058\\Documents\\projects\\MeshCNN\\datasets\\airfoil-best\\thickness21-30\\train\\5430.obj', 2)]
    #
    # path3 = [('C:\\Users\\s356058\\Documents\\projects\\meshcnn-lushun\\datasets\\airfoil-best-simple\\thickness 11-20\\train\\fluent0018.obj', 0), ('C:\\Users\\s356058\\Documents\\projects\\meshcnn-lushun\\datasets\\airfoil-best-simple\\thickness 11-20\\train\\fluent2215.obj', 0), ('C:\\Users\\s356058\\Documents\\projects\\meshcnn-lushun\\datasets\\airfoil-best-simple\\thickness 11-20\\train\\fluent2220.obj', 0), ('C:\\Users\\s356058\\Documents\\projects\\meshcnn-lushun\\datasets\\airfoil-best-simple\\thickness 11-20\\train\\fluent2314.obj', 0), ('C:\\Users\\s356058\\Documents\\projects\\meshcnn-lushun\\datasets\\airfoil-best-simple\\thickness 11-20\\train\\fluent2315.obj', 0), ('C:\\Users\\s356058\\Documents\\projects\\meshcnn-lushun\\datasets\\airfoil-best-simple\\thickness 11-20\\train\\fluent2414.obj', 0), ('C:\\Users\\s356058\\Documents\\projects\\meshcnn-lushun\\datasets\\airfoil-best-simple\\thickness 11-20\\train\\fluent2418.obj', 0), ('C:\\Users\\s356058\\Documents\\projects\\meshcnn-lushun\\datasets\\airfoil-best-simple\\thickness 11-20\\train\\fluent2517.obj', 0), ('C:\\Users\\s356058\\Documents\\projects\\meshcnn-lushun\\datasets\\airfoil-best-simple\\thickness 11-20\\train\\fluent2611.obj', 0), ('C:\\Users\\s356058\\Documents\\projects\\meshcnn-lushun\\datasets\\airfoil-best-simple\\thickness 11-20\\train\\fluent2613.obj', 0), ('C:\\Users\\s356058\\Documents\\projects\\meshcnn-lushun\\datasets\\airfoil-best-simple\\thickness 11-20\\train\\fluent2714.obj', 0), ('C:\\Users\\s356058\\Documents\\projects\\meshcnn-lushun\\datasets\\airfoil-best-simple\\thickness 11-20\\train\\fluent2717.obj', 0), ('C:\\Users\\s356058\\Documents\\projects\\meshcnn-lushun\\datasets\\airfoil-best-simple\\thickness 11-20\\train\\fluent3412.obj', 0), ('C:\\Users\\s356058\\Documents\\projects\\meshcnn-lushun\\datasets\\airfoil-best-simple\\thickness 11-20\\train\\fluent3420.obj', 0), ('C:\\Users\\s356058\\Documents\\projects\\meshcnn-lushun\\datasets\\airfoil-best-simple\\thickness 11-20\\train\\fluent3516.obj', 0), ('C:\\Users\\s356058\\Documents\\projects\\meshcnn-lushun\\datasets\\airfoil-best-simple\\thickness 11-20\\train\\fluent3611.obj', 0), ('C:\\Users\\s356058\\Documents\\projects\\meshcnn-lushun\\datasets\\airfoil-best-simple\\thickness 11-20\\train\\fluent4419.obj', 0), ('C:\\Users\\s356058\\Documents\\projects\\meshcnn-lushun\\datasets\\airfoil-best-simple\\thickness 11-20\\train\\fluent4616.obj', 0), ('C:\\Users\\s356058\\Documents\\projects\\meshcnn-lushun\\datasets\\airfoil-best-simple\\thickness 11-20\\train\\fluent4717.obj', 0), ('C:\\Users\\s356058\\Documents\\projects\\meshcnn-lushun\\datasets\\airfoil-best-simple\\thickness 11-20\\train\\fluent5220.obj', 0), ('C:\\Users\\s356058\\Documents\\projects\\meshcnn-lushun\\datasets\\airfoil-best-simple\\thickness 11-20\\train\\fluent5311.obj', 0), ('C:\\Users\\s356058\\Documents\\projects\\meshcnn-lushun\\datasets\\airfoil-best-simple\\thickness1-10\\train\\fluent1410.obj', 1), ('C:\\Users\\s356058\\Documents\\projects\\meshcnn-lushun\\datasets\\airfoil-best-simple\\thickness1-10\\train\\fluent2110.obj', 1), ('C:\\Users\\s356058\\Documents\\projects\\meshcnn-lushun\\datasets\\airfoil-best-simple\\thickness1-10\\train\\fluent2309.obj', 1), ('C:\\Users\\s356058\\Documents\\projects\\meshcnn-lushun\\datasets\\airfoil-best-simple\\thickness1-10\\train\\fluent2710.obj', 1), ('C:\\Users\\s356058\\Documents\\projects\\meshcnn-lushun\\datasets\\airfoil-best-simple\\thickness1-10\\train\\fluent3108.obj', 1), ('C:\\Users\\s356058\\Documents\\projects\\meshcnn-lushun\\datasets\\airfoil-best-simple\\thickness1-10\\train\\fluent5210.obj', 1), ('C:\\Users\\s356058\\Documents\\projects\\meshcnn-lushun\\datasets\\airfoil-best-simple\\thickness1-10\\train\\fluent6210.obj', 1), ('C:\\Users\\s356058\\Documents\\projects\\meshcnn-lushun\\datasets\\airfoil-best-simple\\thickness1-10\\train\\fluent6409.obj', 1), ('C:\\Users\\s356058\\Documents\\projects\\meshcnn-lushun\\datasets\\airfoil-best-simple\\thickness21-30\\train\\fluent0024.obj', 2), ('C:\\Users\\s356058\\Documents\\projects\\meshcnn-lushun\\datasets\\airfoil-best-simple\\thickness21-30\\train\\fluent2424.obj', 2), ('C:\\Users\\s356058\\Documents\\projects\\meshcnn-lushun\\datasets\\airfoil-best-simple\\thickness21-30\\train\\fluent2621.obj', 2), ('C:\\Users\\s356058\\Documents\\projects\\meshcnn-lushun\\datasets\\airfoil-best-simple\\thickness21-30\\train\\fluent3121.obj', 2), ('C:\\Users\\s356058\\Documents\\projects\\meshcnn-lushun\\datasets\\airfoil-best-simple\\thickness21-30\\train\\fluent3127.obj', 2), ('C:\\Users\\s356058\\Documents\\projects\\meshcnn-lushun\\datasets\\airfoil-best-simple\\thickness21-30\\train\\fluent3421.obj', 2), ('C:\\Users\\s356058\\Documents\\projects\\meshcnn-lushun\\datasets\\airfoil-best-simple\\thickness21-30\\train\\fluent4222.obj', 2), ('C:\\Users\\s356058\\Documents\\projects\\meshcnn-lushun\\datasets\\airfoil-best-simple\\thickness21-30\\train\\fluent4421.obj', 2), ('C:\\Users\\s356058\\Documents\\projects\\meshcnn-lushun\\datasets\\airfoil-best-simple\\thickness21-30\\train\\fluent5430.obj', 2)]
    # path4 = [('C:\\Users\\s356058\\Documents\\projects\\meshcnn-lushun\\datasets\\coarse-simple\\coarse thickness 1-10\\train\\fluent21005.obj', 0), ('C:\\Users\\s356058\\Documents\\projects\\meshcnn-lushun\\datasets\\coarse-simple\\coarse thickness 1-10\\train\\fluent21009.obj', 0), ('C:\\Users\\s356058\\Documents\\projects\\meshcnn-lushun\\datasets\\coarse-simple\\coarse thickness 1-10\\train\\fluent21010.obj', 0), ('C:\\Users\\s356058\\Documents\\projects\\meshcnn-lushun\\datasets\\coarse-simple\\coarse thickness 1-10\\train\\fluent22006.obj', 0), ('C:\\Users\\s356058\\Documents\\projects\\meshcnn-lushun\\datasets\\coarse-simple\\coarse thickness 1-10\\train\\fluent22007.obj', 0), ('C:\\Users\\s356058\\Documents\\projects\\meshcnn-lushun\\datasets\\coarse-simple\\coarse thickness 1-10\\train\\fluent23008.obj', 0), ('C:\\Users\\s356058\\Documents\\projects\\meshcnn-lushun\\datasets\\coarse-simple\\coarse thickness 1-10\\train\\fluent24008.obj', 0), ('C:\\Users\\s356058\\Documents\\projects\\meshcnn-lushun\\datasets\\coarse-simple\\coarse thickness 1-10\\train\\fluent25004.obj', 0), ('C:\\Users\\s356058\\Documents\\projects\\meshcnn-lushun\\datasets\\coarse-simple\\coarse thickness 1-10\\train\\fluent25009.obj', 0), ('C:\\Users\\s356058\\Documents\\projects\\meshcnn-lushun\\datasets\\coarse-simple\\coarse thickness 11-20\\train\\fluent04018.obj', 1), ('C:\\Users\\s356058\\Documents\\projects\\meshcnn-lushun\\datasets\\coarse-simple\\coarse thickness 11-20\\train\\fluent14017.obj', 1), ('C:\\Users\\s356058\\Documents\\projects\\meshcnn-lushun\\datasets\\coarse-simple\\coarse thickness 11-20\\train\\fluent21014.obj', 1), ('C:\\Users\\s356058\\Documents\\projects\\meshcnn-lushun\\datasets\\coarse-simple\\coarse thickness 11-20\\train\\fluent21016.obj', 1), ('C:\\Users\\s356058\\Documents\\projects\\meshcnn-lushun\\datasets\\coarse-simple\\coarse thickness 11-20\\train\\fluent23012.obj', 1), ('C:\\Users\\s356058\\Documents\\projects\\meshcnn-lushun\\datasets\\coarse-simple\\coarse thickness 11-20\\train\\fluent24019.obj', 1), ('C:\\Users\\s356058\\Documents\\projects\\meshcnn-lushun\\datasets\\coarse-simple\\coarse thickness 11-20\\train\\fluent25011.obj', 1), ('C:\\Users\\s356058\\Documents\\projects\\meshcnn-lushun\\datasets\\coarse-simple\\coarse thickness 11-20\\train\\fluent34014.obj', 1), ('C:\\Users\\s356058\\Documents\\projects\\meshcnn-lushun\\datasets\\coarse-simple\\coarse thickness 21-30\\train\\fluent21021.obj', 2), ('C:\\Users\\s356058\\Documents\\projects\\meshcnn-lushun\\datasets\\coarse-simple\\coarse thickness 21-30\\train\\fluent21028.obj', 2), ('C:\\Users\\s356058\\Documents\\projects\\meshcnn-lushun\\datasets\\coarse-simple\\coarse thickness 21-30\\train\\fluent22021.obj', 2), ('C:\\Users\\s356058\\Documents\\projects\\meshcnn-lushun\\datasets\\coarse-simple\\coarse thickness 21-30\\train\\fluent23023.obj', 2), ('C:\\Users\\s356058\\Documents\\projects\\meshcnn-lushun\\datasets\\coarse-simple\\coarse thickness 21-30\\train\\fluent23024.obj', 2), ('C:\\Users\\s356058\\Documents\\projects\\meshcnn-lushun\\datasets\\coarse-simple\\coarse thickness 21-30\\train\\fluent24022.obj', 2), ('C:\\Users\\s356058\\Documents\\projects\\meshcnn-lushun\\datasets\\coarse-simple\\coarse thickness 21-30\\train\\fluent24024.obj', 2), ('C:\\Users\\s356058\\Documents\\projects\\meshcnn-lushun\\datasets\\coarse-simple\\coarse thickness 21-30\\train\\fluent25021.obj', 2), ('C:\\Users\\s356058\\Documents\\projects\\meshcnn-lushun\\datasets\\coarse-simple\\coarse thickness 21-30\\train\\fluent25026.obj', 2)]

    # read_file_len(path4)
    # get_edges(paths)
