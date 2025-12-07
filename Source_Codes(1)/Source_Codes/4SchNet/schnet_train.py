import torch
import torchmetrics
import schnetpack as spk
import schnetpack.transform as trn
import pytorch_lightning as pl
import os
import matplotlib.pyplot as plt
import numpy as np
from ase import Atoms
from ase import io
from schnetpack.data import ASEAtomsData
from pytorch_lightning.callbacks import Callback
from schnetpack.data.datamodule import AtomsDataModule
from ase.db import connect
from pytorch_lightning import seed_everything
seed_everything(42)

#加载聚类后挑选出来的索引
idx = []
with open('/home/djl-hgy/data_CH2NH_DEEPMP/allxyz-reslut/data_check/code_check/1.1_cluster/soap622/index2/selected_indices.dat','r') as file:
    for line in file:
        index = int(line.strip())
        idx.append(index) 
        
# 转换为NumPy数组并排序
idx_array = np.array(idx)
idx_sorted = np.sort(idx_array)

# 使用布尔索引分割数组
idx_small = idx_sorted[idx_sorted < 130997]
idx_large = idx_sorted[idx_sorted >= 130997]

print(f"小于130997的索引数量: {len(idx_small)}")
print(f"大于等于130997的索引数量: {len(idx_large)}")

# 将 idx_large 中的值都减去 130997
idx_large_adjusted = idx_large - 130997

# #原始数据集在/home/djl-hgy/bpnn/newdata/checkdata2/alldata-nowronghop
# data_dir = '/home/djl-hgy/data_CH2NH_DEEPMP/allxyz-reslut/data_check/code_check/1.0_generate_des_der/'
# energies_s0 = np.load(data_dir+'energy_s0_eV.npy')
# grads_s0 = np.load(data_dir+'force_s0_eV_ang.npy')

# atoms_list = []
# property_list = []
# for i in idx_small:
#     energy = np.array([energies_s0[i]])
#     grad = grads_s0[i]
#     # positions = np.loadtxt('xyz/output'+str(i)+'_trans.xyz')#坐标的单位是ang
#     # positions = positions.reshape(-1,3)
#     ats = io.read(data_dir+'single-xyz/output'+str(i)+'.xyz')
#     properties = {'energy':energy,'forces':grad}
#     property_list.append(properties)
#     atoms_list.append(ats)
# # print('Properties:', property_list[0])

# if os.path.exists('./new_dataset_s0.db'):
#     os.remove('./new_dataset_s0.db')

# new_dataset = ASEAtomsData.create(
#     './new_dataset_s0.db',
#     distance_unit='Ang',
#     property_unit_dict={'energy':'eV', 'forces':'eV/Ang'}
# )
# new_dataset.add_systems(property_list, atoms_list)

# # 加载数据集
# dataset = ASEAtomsData('./new_dataset_s0.db')

# # 查看数据统计
# print("样本数:", len(dataset))
# print("可用属性:", dataset.available_properties)  # 应输出 ['energy', 'forces']

# # 准备新数据
# new_energies = np.load('/home/djl-hgy/data_CH2NH_DEEPMP/allxyz-reslut/data_check/code_check/TRAJECTORIES/outxyz2/result/collect/energy_s0_eV2.npy')
# new_forces = np.load('/home/djl-hgy/data_CH2NH_DEEPMP/allxyz-reslut/data_check/code_check/TRAJECTORIES/outxyz2/result/collect/force_s0_eV_ang2.npy')
# xyz_dir = '/home/djl-hgy/data_CH2NH_DEEPMP/allxyz-reslut/data_check/code_check/TRAJECTORIES/outxyz2/result/collect/xyz2/'

# # 2. 添加到数据库
# db = connect('./new_dataset_s0.db')   # 不会清空旧数据

# for i in idx_large_adjusted:
#     atoms = io.read(f'{xyz_dir}/output{i}.xyz')
#     db.write(atoms,
#              data={'energy': np.array([new_energies[i]]),
#                    'forces': new_forces[i]})
# print("总条数 :", len(db))

custom_data = spk.data.AtomsDataModule(
    os.path.join('./','new_dataset_s0.db'),
    batch_size=512,
    num_train=72000,
    num_val=9000,
    transforms=[
        trn.ASENeighborList(cutoff=5.),
        trn.RemoveOffsets(property="energy", remove_mean=True, remove_atomrefs=False),
        trn.CastTo32()
    ],
    property_units={'energy':'eV', 'forces':'eV/Ang'},
    num_workers=36, 
    pin_memory=True, # set to false, when not using a GPU
)
custom_data.prepare_data()
custom_data.setup()

cutoff = 6.0
n_atom_basis = 256

pairwise_distance = spk.atomistic.PairwiseDistances() # calculates pairwise distances between atoms
radial_basis = spk.nn.GaussianRBF(n_rbf=32, cutoff=cutoff)
schnet = spk.representation.SchNet(
    n_atom_basis=n_atom_basis, 
    n_interactions=8,
    radial_basis=radial_basis,
    n_filters=512,     # 增加滤波器数量
    cutoff_fn=spk.nn.CosineCutoff(cutoff)
)
pred_energy = spk.atomistic.Atomwise(n_in=n_atom_basis, output_key='energy')
pred_forces = spk.atomistic.Forces(energy_key='energy', force_key='forces')

nnpot = spk.model.NeuralNetworkPotential(
    representation=schnet,
    input_modules=[pairwise_distance],
    output_modules=[pred_energy, pred_forces],
    postprocessors=[
        trn.CastTo64(),
        trn.AddOffsets('energy', add_mean=True, add_atomrefs=False)
    ]
)
output_energy = spk.task.ModelOutput(
    name='energy',
    loss_fn=torch.nn.MSELoss(),
    loss_weight=0.7,
    metrics={
        "MAE": torchmetrics.MeanAbsoluteError(),
        "RMSE": torchmetrics.MeanSquaredError(squared=False)  # 添加 RMSE 指标
    }
)

output_forces = spk.task.ModelOutput(
    name='forces',
    loss_fn=torch.nn.MSELoss(),
    loss_weight=0.3,
    metrics={
        "MAE": torchmetrics.MeanAbsoluteError(),
        "RMSE": torchmetrics.MeanSquaredError(squared=False)  # 添加 RMSE 指标
    }
)
# task = spk.task.AtomisticTask(
#     model=nnpot,
#     outputs=[output_energy, output_forces],
#     optimizer_cls=torch.optim.AdamW,
#     optimizer_args={"lr": 1e-4}
# )
# 使用动态学习率
task = spk.task.AtomisticTask(
    model=nnpot,
    outputs=[output_energy, output_forces],
    optimizer_cls=torch.optim.AdamW,
    optimizer_args={
        "lr": 5e-4,
        "weight_decay": 1e-6
    },
    scheduler_cls=torch.optim.lr_scheduler.ReduceLROnPlateau,
    scheduler_args={
        "factor": 0.5,
        "patience": 10,
        "min_lr": 1e-6
    },
    scheduler_monitor="val_loss"
)
logger = pl.loggers.TensorBoardLogger(save_dir='./')

class MAECallback(Callback):
    def on_validation_end(self, trainer, pl_module):
        # # 获取验证集的预测值和真实值
        # val_outputs = trainer.callback_metrics
        # val_energy_mae = val_outputs['val_energy_MAE']
        # val_forces_mae = val_outputs['val_forces_MAE']
        
        # # 打印能量和力的 MAE
        # print(f"Validation Energy MAE: {val_energy_mae:.6f}")
        # print(f"Validation Forces MAE: {val_forces_mae:.6f}")
        
        metrics = trainer.callback_metrics
        epoch = trainer.current_epoch

        # 训练指标
        train_energy_mae = metrics.get('train_energy_MAE', torch.tensor(float('nan')))
        train_energy_rmse = metrics.get('train_energy_RMSE', torch.tensor(float('nan')))
        train_forces_mae = metrics.get('train_forces_MAE', torch.tensor(float('nan')))
        train_forces_rmse = metrics.get('train_forces_RMSE', torch.tensor(float('nan')))

        # 验证指标
        val_energy_mae = metrics.get('val_energy_MAE', torch.tensor(float('nan')))
        val_energy_rmse = metrics.get('val_energy_RMSE', torch.tensor(float('nan')))
        val_forces_mae = metrics.get('val_forces_MAE', torch.tensor(float('nan')))
        val_forces_rmse = metrics.get('val_forces_RMSE', torch.tensor(float('nan')))
        
        print(f"\nEpoch {epoch} 结果:")
        print(f"训练集: 能量 MAE={train_energy_mae:.6f} eV, RMSE={train_energy_rmse:.6f} eV")
        print(f"        力   MAE={train_forces_mae:.6f} eV/Ang, RMSE={train_forces_rmse:.6f} eV/Ang")
        print(f"验证集: 能量 MAE={val_energy_mae:.6f} eV, RMSE={val_energy_rmse:.6f} eV")
        print(f"        力   MAE={val_forces_mae:.6f} eV/Ang, RMSE={val_forces_rmse:.6f} eV/Ang")

callbacks = [
    spk.train.ModelCheckpoint(
        model_path=os.path.join('./', "best_inference_model_s0"),
        save_top_k=1,
        monitor="val_loss"
    ),
    MAECallback()
]

trainer = pl.Trainer(
    callbacks=callbacks,
    logger=logger,
    default_root_dir='./',
    max_epochs=300, # for testing, we restrict the number of epochs
    # check_val_every_n_epoch=10,  # 每10个epoch验证一次
)
trainer.fit(task, datamodule=custom_data)

# #使用模型
# # set device
# device = torch.device("cpu")

# # load model
# model_path = os.path.join('/home/djl-hgy/sch/', "best_inference_model")
# best_model = torch.load(model_path, map_location=device)

# # set up converter
# converter = spk.interfaces.AtomsConverter(
#     neighbor_list=trn.ASENeighborList(cutoff=5.0), dtype=torch.float32, device=device
# )

# # create atoms object from dataset
# structure = custom_data.test_dataset[0]
# atoms = Atoms(
#     numbers=structure[spk.properties.Z], positions=structure[spk.properties.R]
# )

# # convert atoms to SchNetPack inputs and perform prediction
# inputs = converter(atoms)
# results = best_model(inputs)

# # print(results)

# # 提取能量和力
# energy = results['energy'].cpu().detach().numpy()
# forces = results['forces'].cpu().detach().numpy()

# # 保存能量到文本文件
# np.savetxt('ene_1.dat', energy, fmt='%.15f')

# # 保存力到文本文件
# np.savetxt('grad_1.dat', forces, fmt='%.6f')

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