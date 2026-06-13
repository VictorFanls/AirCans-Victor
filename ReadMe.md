## AirCANS

Demo Code for AirCANS: CFD 2D Mesh Optimisation-based Airfoil Classification and Assessment using Neural Networks

<img src="overview.jpg">

This project is based on the [MeshCNN in PyTorch](https://github.com/ranahanocka/MeshCNN)

Getting Started
---
✨ Installation
- Clone the repository:
```bash
git clone https://github.com/tomhitu/AirCANS.git
cd AirCANS
```

✨ Download the datasets:
- Download our datasets [here](https://drive.google.com/file/d/1nws1miy2UAn1EMPVywq78_pEmm2kX_nf/view?usp=drive_link)

Pre-train
---

1. trans mesh to obj format. <br>
2. find the greatest common denominator of the numbers of files in different categories. <br>
3. add edges to ensure each pattern is triangle. <br>
4. delete edges to cater to the multiples of kernel core (now is 3). <br>
5. add breakpoints to show the mesh template. <br>
6. adopt the final mesh edge based the mesh nodes as the limitation of collapse is to ensure the boundary of the mesh is not changed. <br>

✨ Description of ignored folders

- 1. `checkpoints`
log the options params and the predict accuracy of the model. <br>

- 2. `data`
pre-process the mesh data to the obj format. <br>

- 3. `dataset`
each different category of mesh is stored in one unique folder. <br>
-- 1. train folder is to store the training data. <br>
-- 2. test folder is to store the testing data. <br>
-- 3. cache folder is to store the cache data which is created during the procession. <br>

- 4. `error_dataset`
store the mesh which may include unexpected format mesh data. <br>

- 5. `log`
store the log of the training process which described by the image to show the process of collapse. <br>

How to use
---
1. create a new sub-folder in the 'dataset' folder to store the mesh data. <br>
2. put the mesh data into the sub-folder. <br>
3. run the 'main.py' to pre-train the mesh data. <br>

Citation
---
If you find this code useful, please consider citing our paper and the original MeshCNN paper:
```
@misc{fan2025aircanscfd2dmesh,
      title={AirCANS: CFD 2D Mesh Optimisation-based Airfoil Classification and Assessment using Neural Networks}, 
      author={Lushun Fan and Yuqin Xia and Jun Li and Karl Jenkins},
      year={2025},
      eprint={2506.22662},
      archivePrefix={arXiv},
      primaryClass={physics.comp-ph},
      url={https://arxiv.org/abs/2506.22662}, 
}
```

```
@article{hanocka2019meshcnn,
  title={MeshCNN: A Network with an Edge},
  author={Hanocka, Rana and Hertz, Amir and Fish, Noa and Giryes, Raja and Fleishman, Shachar and Cohen-Or, Daniel},
  journal={ACM Transactions on Graphics (TOG)},
  volume={38},
  number={4},
  pages = {90:1--90:12},
  year={2019},
  publisher={ACM}
}
```

Question
---
If you have any questions or suggestions, please feel free to open an issue on GitHub or contact me directly.
