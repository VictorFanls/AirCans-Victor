import sys

import meshio
import numpy as np
import os


def load_msh_file(file_path):
    """Load .msh file and return vertices, faces, and labels."""
    try:
        file_path = os.path.abspath(file_path)
    except FileNotFoundError:
        print(f"Error: Could not find file {file_path}")
    mesh = meshio.read(file_path)
    vertices = mesh.points

    # Check if the data is 2D, if so, extend to 3D
    if vertices.shape[1] == 2:
        vertices = np.hstack((vertices, np.zeros((vertices.shape[0], 1))))

    faces = []
    # Extract all types of cells
    for cell_block in mesh.cells:
        faces.extend(cell_block.data)

    return vertices, faces


def get_ninput(paths):
    max_v, max_f, max_e = 0, 0, 0
    min_e = 100000
    for path in paths:
        vertices, faces = load_msh_file(path)
        current_faces_len = len(faces)
        for face in faces:
            if len(face) > 3:
                current_faces_len += len(face) - 3
            else:
                assert len(face) < 3, 'faces should have at least 3 vertices'
                sys.exit(1)
        max_v, max_f, max_e = map(max, (max_v, max_f, max_e),
                                  (vertices.shape[0], current_faces_len, current_faces_len + vertices.shape[0]))
        min_e = min(min_e, current_faces_len + vertices.shape[0])

    max_e = ((max_e + 2) // 3) * 3
    min_e = ((min_e + 2) // 3) * 3

    return max_v, max_f, max_e, min_e


def save_obj(filename, vertices, faces):
    with open(filename, 'w') as file:
        for v in vertices:
            file.write(f"v {v[0]} {v[1]} {v[2]}\n")
        for f in faces:
            file.write(f"f {' '.join(str(i + 1) for i in f)}\n")


def update_obj(fileList):
    return sum(fill_obj(file) for file in fileList)


def fill_obj(file: str):
    load_path = get_new_filename(file)
    if not os.path.exists(load_path):
        vertices, faces = load_msh_file(file)
        new_faces = []
        for face in faces:
            new_faces.extend([face[0], face[i], face[i + 1]] for i in range(1, len(face) - 1)) if len(face) > 3 else new_faces.append(face)

        save_obj(load_path, vertices, new_faces)
        return 1
    return 0


def get_new_filename(file: str):
    filename, _ = os.path.splitext(file)
    dir_name = os.path.dirname(filename)
    prefix = os.path.basename(filename)
    load_dir = os.path.join(dir_name, 'train')
    load_file = os.path.join(load_dir, '%s.obj' % prefix)
    if not os.path.isdir(load_dir):
        os.makedirs(load_dir, exist_ok=True)
    return load_file

