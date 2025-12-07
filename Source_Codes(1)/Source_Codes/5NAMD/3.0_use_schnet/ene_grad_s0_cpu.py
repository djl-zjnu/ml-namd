import torch
import torchmetrics
import schnetpack as spk
import schnetpack.transform as trn
import pytorch_lightning as pl
import os
import matplotlib.pyplot as plt
import numpy as np
from ase import Atoms
from schnetpack.data import ASEAtomsData
from schnetpack.data.datamodule import AtomsDataModule
from ase.io import read

# custom_data = spk.data.AtomsDataModule(
#     os.path.join('/home/djl-hgy/hopxyz/','new_dataset.db'),
#     batch_size=10,
#     num_train=20000,
#     num_val=1500,
#     transforms=[
#         trn.ASENeighborList(cutoff=5.),
#         trn.RemoveOffsets(property="energy", remove_mean=True, remove_atomrefs=False),
#         trn.CastTo32()
#     ],
#     property_units={'energy':'Hartree', 'forces':'Hartree/Ang'},
#     num_workers=11,
#     pin_memory=True, # set to false, when not using a GPU
# )
# custom_data.prepare_data()
# custom_data.setup()

#使用模型
# set device
# 加载模型到 CPU
device = torch.device("cpu")

# load model
model_path = os.path.join('/home/djl-hgy/data_CH2NH_DEEPMP/allxyz-reslut/data_check/code_check/2_schnet/sch17/', "best_inference_model_s0")
best_model = torch.load(model_path, map_location=device)

# set up converter
converter = spk.interfaces.AtomsConverter(
    neighbor_list=trn.ASENeighborList(cutoff=6.0), dtype=torch.float32, device=device
)

# # create atoms object from dataset
# structure = custom_data.test_dataset[0]
# atoms = Atoms(
#     numbers=structure[spk.properties.Z], positions=structure[spk.properties.R]
# )
atoms = read('GTSH.XYZ')

# convert atoms to SchNetPack inputs and perform prediction
inputs = converter(atoms)
results = best_model(inputs)

# print(results)

# 提取能量和力
energy = results['energy'].cpu().detach().numpy()
forces = results['forces'].cpu().detach().numpy()
forces = -forces

ene_ev = energy
EV_TO_HARTREE = 0.0367493
reference = -93.97516035
ene_hartree = ene_ev * EV_TO_HARTREE + reference

ANG_TO_BOHR = 1 / 0.52917721067
forces = forces * EV_TO_HARTREE * ANG_TO_BOHR

# # 加载保存的统计量进行反标准化
# stats = np.load('/home/djl-hgy/data_CH2NH_DEEPMP/allxyz-reslut/data_check/code_check/2_schnet/sch/train_stats_s0.npz')
# e_mean = stats['e_mean'].item()  # 转换为 Python float
# e_std = stats['e_std'].item()   # 转换为 Python float
# # 反标准化函数
# def inverse_transform(tensor, mean, std):
#     return tensor * std + mean

# # 反标准化能量和力
# energy_original = inverse_transform(energy, e_mean, e_std)
# forces_original = inverse_transform(forces, 0.0, e_std)  # 力的均值为 0

# 保存能量到文本文件
np.savetxt('ene_1.dat', ene_hartree, fmt='%.15f')

# 保存力到文本文件
np.savetxt('grad_1.dat', forces, fmt='%.6f')

# 获取真实值
# true_properties = structure
# print("True properties:", true_properties)

# # 打印特定属性的真实值
# # 例如，打印能量
# if spk.properties.energy in true_properties:
#     true_energy = true_properties[spk.properties.energy]
#     print("True energy:", true_energy)

# # 例如，打印力
# if spk.properties.forces in true_properties:
#     true_forces = true_properties[spk.properties.forces]
#     print("True forces:", true_forces)
