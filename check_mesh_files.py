import meshio

file_path = 'datasets/airfoil/train/0018.msh'  # 替换为你实际的 .msh 文件路径
mesh = meshio.read(file_path)
print("Vertices shape:", mesh.points.shape)
